# SnapTable

> Turn screenshot tables into structured, editable data — instantly.

SnapTable is a local-first, privacy-respecting utility that extracts tables from screenshots using computer vision and OCR, and lets you edit and export them as CSV, Excel, or JSON.

---

## Features

- 📷 **Drag-and-drop upload** — PNG, JPG, WEBP, BMP
- 🔍 **OpenCV grid detection** — Hough-transform line detection + projection fallback for borderless tables
- 📝 **PaddleOCR / Tesseract** — Multi-backend OCR with confidence scores
- ✏️ **Inline editing** — Click any cell to edit; add/delete rows and columns
- 🟡 **Low-confidence highlighting** — Yellow cells flag uncertain OCR results
- ↔️ **Column resizing** — Drag column edges to resize
- 📤 **Export** — CSV, Excel (.xlsx), JSON, clipboard TSV
- 🔒 **100% private** — Images processed in memory, never stored

---

## Architecture

```
SnapTable/
├── backend/          # Python FastAPI server
│   ├── main.py       # Core extraction logic
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/         # Next.js 15 + TailwindCSS
│   ├── app/
│   │   ├── page.tsx           # Main page
│   │   ├── layout.tsx
│   │   ├── globals.css
│   │   └── components/
│   │       ├── UploadZone.tsx
│   │       ├── ProcessingOverlay.tsx
│   │       └── EditableTable.tsx
│   └── .env.local
└── docker-compose.yml
```

---

## Setup

### Prerequisites

- **Node.js** ≥ 18
- **Python** ≥ 3.10
- Optional: **Docker** for containerised deployment

---

### Backend (FastAPI)

```bash
cd backend
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

> **Note:** First run downloads PaddleOCR models (~500 MB). Subsequent runs are fast.

If PaddleOCR fails to install, you can use Tesseract:

1. Install [Tesseract](https://github.com/tesseract-ocr/tesseract/wiki) for your OS
2. In `requirements.txt`, comment out `paddlepaddle` and `paddleocr`, and uncomment `pytesseract`
3. Restart the server

---

### Frontend (Next.js)

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000)

---

### Docker (both services)

```bash
docker-compose up --build
```

---

## API Reference

### `POST /extract-table`

Upload an image file, get back structured table data.

**Request:** `multipart/form-data` with a `file` field (image).

**Response:**

```json
{
  "headers": ["Name", "Age", "City"],
  "rows": [["Alice", 30, "New York"], ["Bob", 25, "London"]],
  "confidence_map": {
    "0,0": 0.97,
    "0,1": 0.81,
    "1,0": 0.43
  },
  "meta": {
    "row_count": 2,
    "col_count": 3,
    "fallback_used": false,
    "ocr_backend": "paddle",
    "processing_time_s": 1.23
  }
}
```

`confidence_map` keys are `"{row},{col}"`. Values < 0.6 are highlighted as low confidence in the UI.

### `GET /health`

Returns `{ "status": "ok", "ocr_backend": "paddle" }`.

---

## Processing Pipeline

1. **Deskew** — detect dominant line angle and auto-rotate if needed
2. **Adaptive threshold** — convert to binary for line detection
3. **Line detection** — Hough transform on morphologically extracted horizontal/vertical lines
4. **Fallback** — row/column projection for borderless tables
5. **Cell cropping** — extract each bounding box with padding
6. **OCR** — run PaddleOCR (or Tesseract) per cell
7. **Cleanup** — normalize whitespace, auto-detect header, parse numbers

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend URL used by the frontend |

---

## Privacy

Images are loaded into memory, processed, and immediately discarded. No database, no cloud storage, no logging of content.

---

## License

MIT
