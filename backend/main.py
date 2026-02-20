"""
SnapTable API v7.0 — 100% Free, No API Keys Required
======================================================

How it works
------------
1. Upscale the image 3× + sharpen  →  Tesseract reads small text reliably
2. Tesseract word-level mode        →  returns every word with its pixel bbox
3. Hierarchical clustering (scipy)  →  groups word x-centres into columns,
                                       word y-centres into rows
4. Grid reconstruction              →  words assigned to (row, col) cells
5. Ghost-column pruning             →  removes columns that are entirely empty,
                                       merges split label columns

This approach is fundamentally better than projection or per-cell OCR because:
  • Tesseract reads WORDS, not cells — so it never merges adjacent cells
  • Clustering works on actual character positions, not pixel density
  • Handles blank cells naturally (no word detected = cell stays empty)
  • Completely free: Tesseract 5 + scipy + OpenCV

Dependencies
------------
  pip install fastapi uvicorn pytesseract opencv-python-headless numpy scipy
  apt install tesseract-ocr   (or brew install tesseract on macOS)
"""

import re
import time
import math
import logging
from typing import List, Dict, Tuple, Any, Optional

import numpy as np
import cv2
import pytesseract
from scipy.cluster.hierarchy import fclusterdata
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("snaptable")

# ─────────────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="SnapTable API", version="7.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (tune these if needed for different table densities)
# ─────────────────────────────────────────────────────────────────────────────

MAX_IMAGE_SIDE      = 3000   # downscale very large images
UPSCALE_FACTOR      = 3      # upscale before OCR — critical for small text
MIN_WORD_CONF       = 20     # Tesseract confidence threshold (0-100)
COL_CLUSTER_DIST    = 30     # px — max x-distance to be in the same column
ROW_CLUSTER_DIST    = 12     # px — max y-distance to be in the same row
MIN_COL_FILL_RATIO  = 0.10   # drop columns with fewer than this fraction of rows filled
DESKEW_ANGLE_LIMIT  = 15.0   # degrees

# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def try_numeric(value: str) -> Any:
    """Convert a string to int/float where unambiguous, else return as-is."""
    if not isinstance(value, str):
        return value
    s = value.strip()
    if not s:
        return s
    cleaned = re.sub(r"[$€£¥₹\s%]", "", s)
    # European locale (1.234,56 → 1234.56)
    if re.match(r"^-?\d{1,3}(\.\d{3})+(,\d+)?$", cleaned):
        cleaned = cleaned.replace(".", "").replace(",", ".")
    else:
        cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned) if "." in cleaned else int(cleaned)
    except ValueError:
        return value


def cap_image(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    if s > MAX_IMAGE_SIDE:
        f = MAX_IMAGE_SIDE / s
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return img

# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_for_ocr(img: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Prepare the image for Tesseract word detection:
      1. Deskew (correct document tilt)
      2. Upscale 3× — dramatically improves accuracy on small text
      3. Convert to grayscale + sharpen

    Returns (processed_gray, scale_factor) so word coords can be mapped back.
    """
    img = auto_deskew(img)
    h, w = img.shape[:2]

    # Upscale
    scale = UPSCALE_FACTOR
    big = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    # Grayscale + unsharp mask for crisper character edges
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    gray = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)

    return gray, float(scale)


def auto_deskew(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    lines = cv2.HoughLinesP(thresh, 1, np.pi / 180, 100,
                             minLineLength=img.shape[1] // 4, maxLineGap=20)
    if lines is None:
        return img
    angles = []
    for seg in lines:
        x1, y1, x2, y2 = seg[0]
        if x2 != x1:
            a = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(a) < DESKEW_ANGLE_LIMIT:
                angles.append(a)
    if not angles:
        return img
    angle = float(np.median(angles))
    if abs(angle) < 0.3:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)

# ─────────────────────────────────────────────────────────────────────────────
# WORD EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_words(gray: np.ndarray, scale: float) -> List[Dict]:
    """
    Run Tesseract in word-level mode and return word records with
    their centre positions mapped back to the original image coordinate space.
    """
    data = pytesseract.image_to_data(
        gray,
        config="--psm 6 --oem 3",
        output_type=pytesseract.Output.DICT,
    )

    words = []
    n = len(data["text"])
    for i in range(n):
        txt = data["text"][i].strip()
        conf = int(data["conf"][i])
        if not txt or conf < MIN_WORD_CONF:
            continue

        # Map scaled pixel coords back to original image space
        cx = (data["left"][i] + data["width"][i]  / 2.0) / scale
        cy = (data["top"][i]  + data["height"][i] / 2.0) / scale

        words.append({
            "text": txt,
            "conf": conf,
            "cx":   cx,
            "cy":   cy,
        })

    log.info("Tesseract detected %d words", len(words))
    return words

# ─────────────────────────────────────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def cluster_1d(values: np.ndarray, max_dist: float) -> np.ndarray:
    """
    Cluster 1-D positions using scipy agglomerative clustering with a
    distance threshold.  Returns cluster IDs sorted by ascending median position
    (so cluster 0 = leftmost column or topmost row).
    """
    if len(values) == 1:
        return np.array([0])

    raw_labels = fclusterdata(values.reshape(-1, 1), t=max_dist, criterion="distance")

    # Re-index clusters in ascending order of their median position
    unique = sorted(set(raw_labels), key=lambda l: np.median(values[raw_labels == l]))
    mapping = {old: new for new, old in enumerate(unique)}
    return np.array([mapping[l] for l in raw_labels])

# ─────────────────────────────────────────────────────────────────────────────
# GRID CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────

def build_grid(words: List[Dict]) -> List[List[str]]:
    """
    Assign each word to a (row, col) cell and reconstruct the 2-D table.
    Post-processing removes ghost columns and merges split label columns.
    """
    if not words:
        return []

    cx_arr = np.array([w["cx"] for w in words])
    cy_arr = np.array([w["cy"] for w in words])

    col_ids = cluster_1d(cx_arr, COL_CLUSTER_DIST)
    row_ids = cluster_1d(cy_arr, ROW_CLUSTER_DIST)

    n_cols = int(col_ids.max()) + 1
    n_rows = int(row_ids.max()) + 1

    log.info("Raw cluster grid: %d rows × %d cols", n_rows, n_cols)

    # Fill grid — if two words land in the same cell, join left-to-right
    grid: List[List[str]] = [[""] * n_cols for _ in range(n_rows)]
    for i, word in enumerate(words):
        r, c = int(row_ids[i]), int(col_ids[i])
        existing = grid[r][c]
        grid[r][c] = (existing + " " + word["text"]).strip() if existing else word["text"]

    # ── Post-processing ───────────────────────────────────────────────────

    # 1. Drop columns where fewer than MIN_COL_FILL_RATIO of rows have content
    min_fill = max(1, int(n_rows * MIN_COL_FILL_RATIO))
    keep_cols = [
        c for c in range(n_cols)
        if sum(1 for r in range(n_rows) if grid[r][c]) >= min_fill
    ]
    if len(keep_cols) < n_cols:
        grid = [[row[c] for c in keep_cols] for row in grid]
        n_cols = len(keep_cols)
        log.info("After column pruning: %d cols", n_cols)

    # 2. Merge adjacent columns that never co-occur in the same row
    #    (happens when a row label like "Total" is offset slightly left)
    merged = True
    while merged and n_cols > 1:
        merged = False
        for c in range(n_cols - 1):
            co_occur = any(grid[r][c] and grid[r][c + 1] for r in range(n_rows))
            if not co_occur:
                for r in range(n_rows):
                    grid[r][c] = (grid[r][c] + " " + grid[r][c + 1]).strip()
                grid = [[row[ci] for ci in range(n_cols) if ci != c + 1]
                        for row in grid]
                n_cols -= 1
                merged = True
                log.info("Merged cols %d+%d → %d cols total", c, c + 1, n_cols)
                break  # restart after each merge

    return grid


def postprocess(grid: List[List[str]]) -> List[List[str]]:
    """Remove near-empty rows (border artefacts) and leading title rows."""
    if not grid:
        return grid
    n_cols = max(len(r) for r in grid)
    # Pad ragged rows
    grid = [r + [""] * (n_cols - len(r)) for r in grid]
    # Drop rows with fewer than 20% cells populated
    min_pop = max(1, n_cols // 5)
    grid = [r for r in grid if sum(1 for c in r if c) >= min_pop]
    # Strip single-cell title rows at the top
    while grid and sum(1 for c in grid[0] if c) == 1 and n_cols > 1:
        grid = grid[1:]
    return grid

# ─────────────────────────────────────────────────────────────────────────────
# ROUTE
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/extract-table")
async def extract_table(file: UploadFile = File(...)):
    t0 = time.time()

    # Verify Tesseract is available
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        raise HTTPException(503, detail={
            "error": "tesseract_missing",
            "message": "Tesseract is not installed. Run: apt install tesseract-ocr",
        })

    # Read image
    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, detail={"error": "invalid_image"})

    img = cap_image(img)

    # Preprocess
    gray, scale = preprocess_for_ocr(img)

    # Word extraction
    words = extract_words(gray, scale)
    if len(words) < 2:
        raise HTTPException(422, detail={
            "error": "no_text_found",
            "message": "Could not detect any text in the image.",
        })

    # Build grid
    grid = build_grid(words)
    grid = postprocess(grid)

    if not grid:
        raise HTTPException(422, detail={
            "error": "empty_table",
            "message": "Text was found but no table structure could be reconstructed.",
        })

    # Split header / data
    headers = grid[0]
    data_rows = grid[1:]
    processed = [[try_numeric(c) for c in row] for row in data_rows]

    # Build per-cell confidence map keyed as "row,col" — matches frontend's
    # confidence_map: Record<string, number> expectation.
    # We assign each word's Tesseract confidence to its grid cell.
    # Cells that received no word get a default of 1.0 (not flagged as low).
    n_rows_data = len(processed)
    n_cols = len(headers)

    confidence_map: Dict[str, float] = {}
    # Initialise all data cells to 1.0
    for r in range(n_rows_data):
        for c in range(n_cols):
            confidence_map[f"{r},{c}"] = 1.0

    # Overwrite with actual word confidences where we have them.
    # words list still has original row/col assignments via the last
    # build_grid call's cluster IDs — re-derive from word cy/cx proximity
    # to the final grid's row/col order using a simple nearest-match.
    if words and n_rows_data > 0:
        # Collect header-row y-centre (row 0 of raw grid) and data-row centres
        # We know header is grid row 0, data rows are 1..n
        all_cy = sorted(set(round(w["cy"]) for w in words))
        # group y values into n_rows_data+1 bands (header + data rows)
        # Use the same cluster distance as before
        if len(all_cy) > 1:
            cy_arr = np.array([w["cy"] for w in words])
            row_labels_all = cluster_1d(cy_arr, ROW_CLUSTER_DIST)
            cx_arr = np.array([w["cx"] for w in words])
            col_labels_all = cluster_1d(cx_arr, COL_CLUSTER_DIST)
            n_col_clusters = int(col_labels_all.max()) + 1
            n_row_clusters = int(row_labels_all.max()) + 1

            # Map cluster col index → final grid col index
            # (account for any pruned/merged columns — approximate by clamping)
            for i, word in enumerate(words):
                raw_r = int(row_labels_all[i])
                raw_c = int(col_labels_all[i])
                # row 0 = header, rows 1+ = data
                data_r = raw_r - 1
                # col index — clamp to valid range after pruning/merging
                data_c = min(raw_c, n_cols - 1)
                if 0 <= data_r < n_rows_data and 0 <= data_c < n_cols:
                    key = f"{data_r},{data_c}"
                    existing = confidence_map.get(key, 1.0)
                    # Take the minimum confidence for the cell (most conservative)
                    confidence_map[key] = min(existing, round(word["conf"] / 100.0, 3))

    mean_conf_val = (
        round(sum(confidence_map.values()) / len(confidence_map), 3)
        if confidence_map else 1.0
    )

    log.info("Done: %d rows × %d cols in %.2fs",
             len(processed), len(headers), time.time() - t0)

    # Response shape matches the frontend TableData interface exactly:
    # headers, rows, confidence_map, meta.{row_count, col_count,
    #   fallback_used, ocr_backend, processing_time_s}
    return JSONResponse({
        "headers":        headers,
        "rows":           processed,
        "confidence_map": confidence_map,
        "meta": {
            "row_count":         len(processed),
            "col_count":         len(headers),
            "fallback_used":     False,
            "ocr_backend":       "tesseract-word-cluster",
            "processing_time_s": round(time.time() - t0, 3),
        },
    })


@app.get("/health")
async def health():
    try:
        ver = str(pytesseract.get_tesseract_version())
        return {"status": "ok", "tesseract": ver}
    except Exception:
        return {"status": "error", "tesseract": "not found"}