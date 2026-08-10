# 🚦 TrafficGuard AI — Traffic Violation Detection System

> **YOLOv10 + Tesseract OCR** — Detects No-Helmet & 3-Seater violations with automatic license plate extraction.

---

## 📋 Features

| Feature | Details |
|---------|---------|
| 🤖 Detection Engine | YOLOv10 (Nano/Small/Medium/Custom) |
| 🚨 Violation Types | No Helmet · 3-Seater Overcrowding |
| 🔍 OCR Engine | Tesseract with multi-pass preprocessing |
| 🎬 Input | MP4, AVI, MOV, MKV, M4V, WMV |
| 📤 Output | Annotated video + CSV/JSON report |
| 🖥️ UI | Streamlit web interface |
| 📊 Analytics | Real-time stats + plotly charts |

---

## 🚀 Quick Start

### 1. Install System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install -y tesseract-ocr tesseract-ocr-eng
```

**macOS:**
```bash
brew install tesseract
```

**Windows:**
Download installer from: https://github.com/UB-Mannheim/tesseract/wiki

### 2. Install Python Packages
```bash
pip install -r requirements.txt
```

### 3. Run the App
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 🎯 How It Works

```
┌─────────────────────────────────────────────────────────────────┐
│                      VIDEO INPUT                                │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   FRAME EXTRACTION                              │
│              (configurable frame skip)                          │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   YOLOv10 INFERENCE                             │
│   Detects: person · motorcycle · helmet · no_helmet             │
└────────────┬───────────────────────────────┬────────────────────┘
             │                               │
             ▼                               ▼
┌────────────────────────┐   ┌──────────────────────────────────┐
│   NO HELMET CHECK      │   │      3-SEATER CHECK              │
│  Persons on bike with  │   │  Count persons per motorcycle    │
│  no helmet detected    │   │  Flag if count >= 3              │
└────────────┬───────────┘   └──────────────┬───────────────────┘
             └───────────────┬──────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│               LICENSE PLATE ROI ESTIMATION                      │
│         (bottom 20% of vehicle bounding box)                    │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   TESSERACT OCR PIPELINE                        │
│  Grayscale → Denoise → CLAHE → Threshold → Deskew → OCR        │
│  Multiple passes with PSM 7/8/13 → Best result selection       │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   VIOLATION REPORT                              │
│   Frame · Time · Type · Plate · Confidence · Annotated Video   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🤖 Model Options

### Option A: Pretrained COCO Model (Default)
Works out of the box. Uses heuristics for helmet detection based on person/motorcycle proximity.

```
yolov10n.pt   → Fastest (recommended for real-time)
yolov10s.pt   → Balanced
yolov10m.pt   → Most accurate
```

### Option B: Custom Fine-Tuned Model (Recommended for Production)
Train on a helmet dataset for best accuracy:

**Step 1 — Get Dataset:**
- [Helmet Detection on Roboflow](https://universe.roboflow.com/search?q=helmet+detection)
- Classes: `helmet`, `no_helmet`, `motorcycle`, `person`

**Step 2 — Prepare `helmet_dataset.yaml`:**
```yaml
path: /path/to/dataset
train: images/train
val: images/val

names:
  0: person
  1: motorcycle
  2: helmet
  3: no_helmet
```

**Step 3 — Fine-tune:**
```python
from ultralytics import YOLO

model = YOLO("yolov10n.pt")
model.train(
    data="helmet_dataset.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,       # GPU
    project="trafficguard",
    name="helmet_v1"
)
```

**Step 4 — Use in TrafficGuard:**
Select "Custom Model" in sidebar → paste path to `best.pt`

---

## 📊 Output Format

### Violation CSV
```
Frame,Time (s),Violation Type,Confidence,License Plate,Timestamp,BBox
142,4.73,No Helmet,87.3%,MH12AB1234,14:23:01,"(120, 85, 340, 290)"
387,12.9,3-Seater Violation,91.2%,KA01XY5678,14:23:09,"(200, 100, 450, 310)"
```

### Annotated Video
- 🟥 Red boxes: No Helmet violations
- 🟧 Orange boxes: 3-Seater violations  
- 🟪 Purple boxes: Both violations combined
- 🟡 Yellow boxes: License plate ROI

---

## ⚙️ Configuration Reference

| Setting | Default | Description |
|---------|---------|-------------|
| Confidence | 0.45 | Minimum detection confidence |
| IoU Threshold | 0.45 | NMS threshold |
| Frame Skip | 2 | Process every Nth frame |
| Output FPS | 15 | Annotated video FPS |
| Plate ROI Expand | 20px | Expand plate region for OCR |

---

## 🐛 Troubleshooting

**`TesseractNotFoundError`**  
→ Install tesseract system package (see Quick Start above)

**Model not loading**  
→ Ensure `ultralytics>=8.1.0` is installed: `pip install ultralytics --upgrade`

**Low OCR accuracy**  
→ Use higher resolution video · Increase Plate ROI Expand · Try different OCR language

**Slow processing**  
→ Increase Frame Skip · Use smaller model (yolov10n) · Enable GPU with CUDA

---

## 📁 File Structure

```
traffic_violation_system/
├── app.py           # Streamlit UI application
├── detector.py      # YOLOv10 violation detection logic
├── plate_ocr.py     # Tesseract OCR license plate extractor
├── requirements.txt # Python dependencies
└── README.md        # This file
```

---

## 📜 License
MIT License. Use responsibly for traffic safety and law enforcement purposes.
