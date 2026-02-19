import os
import re
import sys
import json
import math
import time
import traceback
import io
from typing import Optional, List, Tuple

import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ──────────────────────────────────────────────────────────────
# OCR Backend — EasyOCR → Tesseract → error
# ──────────────────────────────────────────────────────────────
OCR_BACKEND = "none"
ocr_engine = None

try:
    import easyocr
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    ocr_engine = easyocr.Reader(["en"], gpu=False, verbose=False)
    OCR_BACKEND = "easyocr"
    print(f"[SnapTable] OCR backend: easyocr", flush=True)
except Exception as e:
    print(f"[SnapTable] EasyOCR not available: {e}", flush=True)
    try:
        import pytesseract
        from PIL import Image as PILImage
        pytesseract.get_tesseract_version()
        OCR_BACKEND = "tesseract"
        print(f"[SnapTable] OCR backend: tesseract", flush=True)
    except Exception as e2:
        print(f"[SnapTable] Tesseract not available: {e2}", flush=True)

# ──────────────────────────────────────────────────────────────
app = FastAPI(title="SnapTable API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text

def try_numeric(value: str):
    cleaned = re.sub(r"[,$€£¥%\s]", "", str(value))
    try:
        if "." in cleaned:
            return float(cleaned)
        return int(cleaned)
    except ValueError:
        return value

def merge_close_lines(lines: List[int], gap: int = 10) -> List[int]:
    if not lines:
        return []
    lines = sorted(lines)
    merged = [lines[0]]
    for ln in lines[1:]:
        if ln - merged[-1] < gap:
            merged[-1] = (merged[-1] + ln) // 2
        else:
            merged.append(ln)
    return merged

def detect_table_grid(gray: np.ndarray) -> Tuple[List[int], List[int], bool]:
    """Detect horizontal and vertical lines and return the best grid boundaries."""
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    h, w = gray.shape

    # Horizontal lines
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 40, 15), 1))
    horiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel, iterations=2)
    hlines_raw = cv2.HoughLinesP(horiz, 1, np.pi / 180, threshold=40,
                                 minLineLength=w // 8, maxLineGap=25)
    
    h_coords = set()
    if hlines_raw is not None:
        for seg in hlines_raw:
            x1, y1, x2, y2 = seg[0]
            if abs(y2 - y1) < 4:
                h_coords.add((y1 + y2) // 2)

    # Vertical lines
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 40, 15)))
    vert = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel, iterations=2)
    vlines_raw = cv2.HoughLinesP(vert, 1, np.pi / 180, threshold=40,
                                 minLineLength=h // 8, maxLineGap=25)
    v_coords = set()
    if vlines_raw is not None:
        for seg in vlines_raw:
            x1, y1, x2, y2 = seg[0]
            if abs(x2 - x1) < 4:
                v_coords.add((x1 + x2) // 2)

    h_list = merge_close_lines(list(h_coords), gap=6)
    v_list = merge_close_lines(list(v_coords), gap=6)

    # If we have a decent grid, don't force image edges
    # This prevents catching the title "Binary Data" at y=0 if the table starts at y=100
    if len(h_list) >= 2 and len(v_list) >= 2:
        return h_list, v_list, False

    # Fallback: Projection-based for borderless tables
    # Find the largest cluster of text
    row_proj = np.sum(thresh, axis=1)
    row_max = np.max(row_proj) if len(row_proj) > 0 else 0
    row_thresh = row_max * 0.05
    
    in_row = False
    row_starts, row_ends = [], []
    for i, val in enumerate(row_proj):
        if not in_row and val > row_thresh:
            in_row = True
            row_starts.append(i)
        elif in_row and val <= row_thresh:
            in_row = False
            row_ends.append(i)
    if in_row:
        row_ends.append(h)

    # Heuristic: Find the largest contiguous block of rows (likely the table)
    # and ignore floating text blocks like titles/footers
    if len(row_starts) > 1:
        # Check gaps between rows to group them
        row_blocks = []
        if len(row_starts) > 0:
            current_block = [(row_starts[0], row_ends[0])]
            for i in range(1, len(row_starts)):
                gap = row_starts[i] - current_block[-1][1]
                # If gap is small (e.g. within 2x row height), same block
                row_h = current_block[-1][1] - current_block[-1][0]
                if gap < row_h * 2.5:
                    current_block.append((row_starts[i], row_ends[i]))
                else:
                    row_blocks.append(current_block)
                    current_block = [(row_starts[i], row_ends[i])]
            row_blocks.append(current_block)
        
        # Pick the block with the most rows or largest area
        table_block = max(row_blocks, key=lambda b: len(b)) if row_blocks else []
        if table_block:
            h_coords_fallback = []
            for s, e in table_block:
                h_coords_fallback.append(s)
            h_coords_fallback.append(table_block[-1][1])
            
            # For columns in borderless, we use OCR to find field boundaries 
            # or simple column projection within the detected rows
            table_y_start = table_block[0][0]
            table_y_end = table_block[-1][1]
            crop_thresh = thresh[table_y_start:table_y_end, :]
            col_proj = np.sum(crop_thresh, axis=0)
            col_max = np.max(col_proj) if len(col_proj) > 0 else 0
            col_thresh = col_max * 0.02
            
            v_coords_fallback = [0, w] # default to full width if can't find clear columns
            # Better column detection:
            in_col = False
            col_starts = []
            for i, val in enumerate(col_proj):
                if not in_col and val > col_thresh:
                    in_col = True
                    col_starts.append(i)
                elif in_col and val <= col_thresh:
                    in_col = False
            
            if len(col_starts) > 1:
                v_coords_fallback = col_starts + [w]

            return sorted(h_coords_fallback), sorted(v_coords_fallback), True

    return [], [], False

def ocr_region(img_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    pad = 4
    cy1, cy2 = max(0, y1 - pad), min(img_bgr.shape[0], y2 + pad)
    cx1, cx2 = max(0, x1 - pad), min(img_bgr.shape[1], x2 + pad)
    crop = img_bgr[cy1:cy2, cx1:cx2]

    if crop.size == 0:
        return "", 0.0

    ch, cw = crop.shape[:2]
    if ch < 20 or cw < 20:
        scale = max(20 / max(ch, 1), 20 / max(cw, 1), 1.0)
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if OCR_BACKEND == "easyocr":
        try:
            results = ocr_engine.readtext(crop, detail=1, paragraph=False)
            if not results: return "", 0.0
            texts = [r[1] for r in results]; confs = [float(r[2]) for r in results]
            return clean_text(" ".join(texts)), round(sum(confs)/len(confs), 3)
        except: return "", 0.0
    elif OCR_BACKEND == "tesseract":
        try:
            import pytesseract
            from PIL import Image as PILImage
            pil_img = PILImage.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)
            texts, confs = [], []
            for i, conf in enumerate(data["conf"]):
                if int(conf) > 0 and data["text"][i].strip():
                    texts.append(data["text"][i]); confs.append(int(conf) / 100.0)
            return clean_text(" ".join(texts)), round(sum(confs)/len(confs) if confs else 0.0, 3)
        except: return "", 0.0
    return "", 0.0

def build_grid(img_bgr: np.ndarray, h_lines: List[int], v_lines: List[int]):
    rows = []
    confidence_map = {}
    for r in range(len(h_lines) - 1):
        row_data = []
        for c in range(len(v_lines) - 1):
            text, conf = ocr_region(img_bgr, v_lines[c], h_lines[r], v_lines[c+1], h_lines[r+1])
            row_data.append(text)
            confidence_map[f"{r},{c}"] = conf
        rows.append(row_data)
    return rows, confidence_map

def auto_detect_header(rows: list) -> tuple:
    if not rows: return [], []
    first, rest = rows[0], rows[1:]
    def is_numeric(v):
        try: float(re.sub(r"[,$€£¥%\s]", "", str(v))); return True
        except: return False
    if not rest: return first, []
    first_numeric = sum(1 for v in first if is_numeric(v))
    rest_numeric = sum(1 for row in rest for v in row if is_numeric(v))
    rest_total = sum(len(row) for row in rest) or 1
    if first_numeric == 0 or (rest_numeric / rest_total > 0.3 and first_numeric/len(first) < 0.4):
        return first, rest
    return [f"Col {i+1}" for i in range(len(first))], rows

# ──────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "ocr_backend": OCR_BACKEND}

@app.post("/extract-table")
async def extract_table(file: UploadFile = File(...)):
    t0 = time.time()
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported.")
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 20 MB).")

    if OCR_BACKEND == "none":
        raise HTTPException(status_code=503, detail="No OCR engine available.")

    try:
        nparr = np.frombuffer(raw, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None: raise ValueError()
    except:
        raise HTTPException(status_code=400, detail="Invalid image.")

    # ── Deskew ──
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    try:
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, 100, 10)
        if lines is not None:
            angles = [math.degrees(math.atan2(s[0][3]-s[0][1], s[0][2]-s[0][0])) for s in lines]
            angles = [a for a in angles if abs(a) < 45]
            if angles:
                med = float(np.median(angles))
                if abs(med) > 0.5:
                    h2, w2 = gray.shape
                    M = cv2.getRotationMatrix2D((w2//2, h2//2), med, 1.0)
                    img_bgr = cv2.warpAffine(img_bgr, M, (w2, h2), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    except: pass

    # ── Grid Detection ──
    h_lines, v_lines, is_fallback = detect_table_grid(gray)

    if len(h_lines) < 2 or len(v_lines) < 2:
        raise HTTPException(status_code=422, detail="No table structure detected.")

    # ── OCR ──
    rows_raw, confidence_map = build_grid(img_bgr, h_lines, v_lines)
    rows_raw = [r for r in rows_raw if any(c.strip() for c in r)]
    if not rows_raw: raise HTTPException(status_code=422, detail="Empty table.")

    max_cols = max(len(r) for r in rows_raw)
    rows_raw = [r + [""] * (max_cols - len(r)) for r in rows_raw]
    headers, data_rows = auto_detect_header(rows_raw)
    processed_rows = [[try_numeric(cell) for cell in row] for row in data_rows]

    return JSONResponse({
        "headers": headers,
        "rows": processed_rows,
        "confidence_map": confidence_map,
        "meta": {
            "row_count": len(data_rows), "col_count": max_cols,
            "fallback_used": is_fallback, "ocr_backend": OCR_BACKEND,
            "processing_time_s": round(time.time() - t0, 3),
        },
    })
