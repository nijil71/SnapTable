import os
import re
import time
import math
from typing import List, Tuple

import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ─────────────────────────────────────────────
# OCR BACKEND (EasyOCR → Tesseract)
# ─────────────────────────────────────────────
OCR_BACKEND = "none"
ocr_engine = None

try:
    import easyocr
    ocr_engine = easyocr.Reader(["en"], gpu=False, verbose=False)
    OCR_BACKEND = "easyocr"
except Exception:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        OCR_BACKEND = "tesseract"
    except Exception:
        pass

# ─────────────────────────────────────────────
app = FastAPI(title="SnapTable API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())

def try_numeric(value: str):
    cleaned = re.sub(r"[,$€£¥%\s]", "", value)
    try:
        return float(cleaned) if "." in cleaned else int(cleaned)
    except:
        return value

def merge_close_lines(lines: List[int], gap: int = 8):
    if not lines:
        return []
    lines = sorted(lines)
    merged = [lines[0]]
    for val in lines[1:]:
        if val - merged[-1] < gap:
            merged[-1] = (merged[-1] + val) // 2
        else:
            merged.append(val)
    return merged

# ─────────────────────────────────────────────
# TABLE REGION DETECTION
# ─────────────────────────────────────────────

def detect_table_region(gray: np.ndarray):
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15, 4
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = gray.shape
    min_area = (h * w) * 0.05

    best = None
    max_area = 0

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < min_area:
            continue
        aspect = cw / float(ch)
        if 0.5 < aspect < 6:
            if area > max_area:
                max_area = area
                best = (x, y, cw, ch)

    return best

# ─────────────────────────────────────────────
# GRID DETECTION
# ─────────────────────────────────────────────

def detect_table_grid(gray: np.ndarray) -> Tuple[List[int], List[int], bool]:

    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15, 4
    )

    h, w = gray.shape

    # Horizontal lines
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 30, 25), 1))
    horiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel)
    h_lines_raw = cv2.HoughLinesP(horiz, 1, np.pi/180, 60, minLineLength=w//3, maxLineGap=30)

    h_coords = []
    if h_lines_raw is not None:
        for seg in h_lines_raw:
            x1, y1, x2, y2 = seg[0]
            if abs(y2 - y1) < 5:
                h_coords.append((y1 + y2) // 2)

    # Vertical lines
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 30, 25)))
    vert = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel)
    v_lines_raw = cv2.HoughLinesP(vert, 1, np.pi/180, 60, minLineLength=h//3, maxLineGap=30)

    v_coords = []
    if v_lines_raw is not None:
        for seg in v_lines_raw:
            x1, y1, x2, y2 = seg[0]
            if abs(x2 - x1) < 5:
                v_coords.append((x1 + x2) // 2)

    h_list = merge_close_lines(h_coords)
    v_list = merge_close_lines(v_coords)

    if len(h_list) >= 2 and len(v_list) >= 2:
        return h_list, v_list, False

    # Fallback (borderless table)
    row_proj = np.sum(thresh, axis=1)
    row_thresh = np.max(row_proj) * 0.05

    row_starts, row_ends = [], []
    in_row = False

    for i, val in enumerate(row_proj):
        if not in_row and val > row_thresh:
            row_starts.append(i)
            in_row = True
        elif in_row and val <= row_thresh:
            row_ends.append(i)
            in_row = False

    if in_row:
        row_ends.append(h)

    if len(row_starts) < 2:
        return [], [], False

    h_list = row_starts + [row_ends[-1]]
    v_list = [0, w]

    return h_list, v_list, True

# ─────────────────────────────────────────────
# OCR
# ─────────────────────────────────────────────

def ocr_region(img_bgr, x1, y1, x2, y2):
    pad = 3
    crop = img_bgr[max(0,y1-pad):y2+pad, max(0,x1-pad):x2+pad]
    if crop.size == 0:
        return "", 0.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if OCR_BACKEND == "easyocr":
        results = ocr_engine.readtext(binary, detail=1)
        if not results:
            return "", 0.0
        texts = [r[1] for r in results]
        confs = [float(r[2]) for r in results]
        return clean_text(" ".join(texts)), round(sum(confs)/len(confs), 3)

    if OCR_BACKEND == "tesseract":
        import pytesseract
        data = pytesseract.image_to_data(binary, output_type=pytesseract.Output.DICT)
        texts, confs = [], []
        for i, conf in enumerate(data["conf"]):
            if int(conf) > 0 and data["text"][i].strip():
                texts.append(data["text"][i])
                confs.append(int(conf)/100.0)
        if not texts:
            return "", 0.0
        return clean_text(" ".join(texts)), round(sum(confs)/len(confs), 3)

    return "", 0.0

def build_grid(img_bgr, h_lines, v_lines):
    rows = []
    confidence_map = {}

    for r in range(len(h_lines)-1):
        row_data = []
        for c in range(len(v_lines)-1):
            text, conf = ocr_region(
                img_bgr,
                v_lines[c], h_lines[r],
                v_lines[c+1], h_lines[r+1]
            )
            row_data.append(text)
            confidence_map[f"{r},{c}"] = conf
        rows.append(row_data)

    return rows, confidence_map

# ─────────────────────────────────────────────
# ROUTE
# ─────────────────────────────────────────────

@app.post("/extract-table")
async def extract_table(file: UploadFile = File(...)):

    t0 = time.time()

    if OCR_BACKEND == "none":
        raise HTTPException(503, "No OCR engine available.")

    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1️⃣ Detect table region
    bbox = detect_table_region(gray)
    if bbox:
        x, y, w, h = bbox
        img = img[y:y+h, x:x+w]
        gray = gray[y:y+h, x:x+w]

    # 2️⃣ Detect grid
    h_lines, v_lines, fallback = detect_table_grid(gray)

    if len(h_lines) < 2 or len(v_lines) < 2:
        raise HTTPException(422, "No table structure detected.")

    # 3️⃣ Crop to exact grid
    top, bottom = min(h_lines), max(h_lines)
    left, right = min(v_lines), max(v_lines)

    img = img[top:bottom, left:right]
    h_lines = [y-top for y in h_lines]
    v_lines = [x-left for x in v_lines]

    # 4️⃣ OCR
    rows_raw, confidence_map = build_grid(img, h_lines, v_lines)

    # Remove empty rows
    rows_raw = [
        r for r in rows_raw
        if sum(1 for c in r if c.strip()) >= max(1, len(r)//3)
    ]

    if not rows_raw:
        raise HTTPException(422, "Empty table.")

    # Remove title row (single merged cell)
    if len([c for c in rows_raw[0] if c.strip()]) == 1:
        rows_raw = rows_raw[1:]

    max_cols = max(len(r) for r in rows_raw)
    rows_raw = [r + [""]*(max_cols-len(r)) for r in rows_raw]

    headers = rows_raw[0]
    data_rows = rows_raw[1:]

    processed = [[try_numeric(c) for c in row] for row in data_rows]

    return JSONResponse({
        "headers": headers,
        "rows": processed,
        "confidence_map": confidence_map,
        "meta": {
            "rows": len(processed),
            "cols": max_cols,
            "fallback_used": fallback,
            "ocr_backend": OCR_BACKEND,
            "processing_time_s": round(time.time()-t0, 3)
        }
    })
