# TrafficGuard AI 🚦
### AI-Based Traffic Violation Detection System

TrafficGuard AI is a Python application that analyzes uploaded traffic videos and creates annotated video output and downloadable violation reports. It uses **YOLO (Ultralytics)** for object detection, **OpenCV** for video processing, **Tesseract OCR** for license-plate text extraction, and **Streamlit** for the web interface.

> **Project note:** Detection results depend on video quality and the selected model. The default COCO model does not provide a dedicated helmet class; helmet checking with that model uses image-based heuristics and should be treated as an estimate, not a reliable legal determination. A custom-trained helmet model is recommended for better evaluation.

---

## Contents
- [Features](#features)
- [Technology Stack](#technology-stack)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation on Windows](#installation-on-windows)
- [Installation on Linux](#installation-on-linux)
- [Run the Application](#run-the-application)
- [Using the Application](#using-the-application)
- [Model Options](#model-options)
- [Output and Reports](#output-and-reports)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

---

## Features

- **Video upload:** Supports MP4, AVI, MOV, MKV, M4V and WMV files.
- **Two-wheeler detection:** Uses YOLO to detect people and motorcycles.
- **Violation checks:** Checks for possible no-helmet and three-person (3-seater) violations.
- **License-plate OCR:** Uses Tesseract to extract text from an estimated plate region.
- **Annotated video:** Displays detection boxes and violation labels on processed frames.
- **Violation reports:** Shows detection details and supports CSV and JSON exports.
- **Analytics:** Displays summary statistics and violation charts.
- **Configurable processing:** Adjust confidence, IoU, frame skipping, output FPS and OCR settings.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| Ultralytics YOLO | Object detection |
| OpenCV | Video reading, processing and annotation |
| Tesseract OCR | License-plate text recognition |
| Pytesseract | Python interface for Tesseract |
| NumPy | Image and numerical operations |
| Pandas | Violation report data |
| Plotly | Analytics charts |
| Pillow | Image handling |

## How It Works

1. Upload a traffic video through the Streamlit interface.
2. OpenCV reads the video and extracts frames.
3. YOLO detects objects such as people and motorcycles.
4. The application checks detected riders for configured violation conditions.
5. A region near the lower part of the motorcycle bounding box is estimated for plate OCR.
6. Tesseract attempts to read text from the estimated region.
7. The application displays annotated video and creates downloadable reports.

## Project Structure

```text
Traffic/
├── app.py           # Streamlit application and video-processing workflow
├── detector.py      # YOLO-based detection and violation logic
├── plate_ocr.py     # License-plate OCR processing
├── traffic.py       # Optional command-line YOLO video annotator
├── requirements.txt # Python package dependencies
├── yolov10n.pt      # YOLO model weights (if included in the repository)
├── .gitignore       # Files excluded from Git
└── README.md        # Project documentation
```

## Requirements

Before starting, install:

- Python 3.10–3.12 (recommended)
- pip
- Git (optional, for cloning the repository)
- Tesseract OCR
- A supported video file for testing

The YOLO weights may be downloaded by Ultralytics when the application first loads the selected model, depending on the model selection and local files.

## Installation on Windows

### 1. Download the project

Clone the repository:

```powershell
git clone https://github.com/kunal07-cmyk/Traffic.git
cd Traffic
```

If you have already downloaded the project, open PowerShell in the folder containing `app.py` and `requirements.txt`.

### 2. Create a virtual environment

```powershell
python -m venv venv
```

### 3. Activate the virtual environment

**PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt instead:

```cmd
venv\Scripts\activate.bat
```

### 4. Install Python dependencies

Run this command from the project folder (the folder containing `requirements.txt`):

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you see `Could not open requirements file`, check that your terminal is in the project folder and that `requirements.txt` is present. You can check the current folder with:

```powershell
Get-Location
Get-ChildItem
```

### 5. Install Tesseract OCR

Install Tesseract for Windows using the [UB Mannheim Tesseract installer](https://github.com/UB-Mannheim/tesseract/wiki).

After installation, open a new terminal and check:

```powershell
tesseract --version
```

If Windows says the command is not recognized, add the Tesseract installation directory to your Windows PATH, then reopen the terminal.

## Installation on Linux

Install Tesseract:

```bash
sudo apt update
sudo apt install -y tesseract-ocr
```

Clone the repository and install Python packages:

```bash
git clone https://github.com/kunal07-cmyk/Traffic.git
cd Traffic
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


### Streamlit Community Cloud deployment

This repository includes `packages.txt` to install the Tesseract system package on Streamlit Community Cloud. The Python dependency list uses `opencv-python-headless`, which is suitable for server hosting without a desktop display. Deploy the repository with branch `main` and main file `app.py` at [Streamlit Community Cloud](https://share.streamlit.io/).

The optional `traffic.py` script uses OpenCV desktop display functions and is intended for local desktop use; the hosted Streamlit app starts from `app.py`.

## Optional command-line video annotator

The Streamlit website starts from `app.py`. For a separate local YOLO object-detection demo that saves an annotated video, use `traffic.py`:

```bash
python traffic.py path/to/input_video.mp4 --output outputs/annotated.mp4
```

You can choose different model weights and a confidence threshold:

```bash
python traffic.py path/to/input_video.mp4 --model yolov10n.pt --confidence 0.45
```

This optional script performs general object detection. It does not independently classify helmet or overcrowding violations.

## Run the Application

From the project directory, with the virtual environment activated, run:

```bash
streamlit run app.py
```

### Open the live website

The deployed TrafficGuard AI application is available online:

**https://trafficguard7.streamlit.app**

Open this link from any browser to use the hosted website. You do not need to run a local server to access the deployed version.

### Run locally for development (optional)

If you are developing or testing the project on your own computer, run:

```bash
streamlit run app.py
```

The local development server normally opens at **http://localhost:8501**. This address works only on your own computer while the local Streamlit process is running.

To stop the local server, press `Ctrl + C` in the terminal.

## Using the Application

1. Start the application using the command above.
2. Select the YOLO model and configure detection options in the sidebar.
3. Upload a supported traffic video in the **Video Analysis** tab.
4. Review the video information and preview.
5. Select **Analyze Video**.
6. Wait for processing to finish.
7. Review the violation statistics and detection log.
8. Download the annotated video or export the report as CSV/JSON.
9. Open the **Violation Report** tab to filter and review the results.

## Model Options

The application provides options for the following model weights:

| Model | Description |
|---|---|
| `yolov10n.pt` | Nano model; designed for faster inference |
| `yolov10s.pt` | Small model; a larger alternative |
| `yolov10m.pt` | Medium model; a larger alternative |
| Custom model | Load a compatible custom `.pt` weights file |

### Important helmet-detection note

The standard COCO model detects general object classes and does not include dedicated `helmet` and `no_helmet` classes. In this project, the default-model helmet check uses image heuristics. For a more meaningful helmet-detection evaluation, train or obtain a compatible custom model with correctly labelled helmet classes and select it in the application.

Custom model performance depends on the dataset, class labels, training process and video conditions.

## Output and Reports

The application can provide:

- An annotated MP4 video.
- A violation table with frame number, video time, violation type, confidence, plate text, timestamp and bounding-box information.
- CSV export.
- JSON export.
- Summary statistics and charts in the report tab.

OCR output may be incorrect or show `UNDETECTED` when the plate is small, blurred, angled, obstructed or poorly lit. Always verify extracted text manually.

## Troubleshooting

| Problem | What to try |
|---|---|
| `requirements.txt` not found | Open the terminal in the repository folder and confirm the file exists with `Get-ChildItem`. |
| `streamlit` is not recognized | Activate the virtual environment and run `python -m pip install -r requirements.txt`. |
| `TesseractNotFoundError` | Install Tesseract OCR and add its installation folder to Windows PATH. |
| YOLO model cannot load | Check the model filename/path, internet access for first-time weight download, and the installed Ultralytics package. |
| Video cannot be opened | Try a supported video format and confirm the video file is not corrupted. |
| OCR text is inaccurate | Use a clearer, higher-resolution video and check the OCR language and plate region. |
| Processing is slow | Try a smaller model or increase the frame-skip setting. |
| PowerShell blocks virtual environment activation | Use Command Prompt activation or follow your organization's PowerShell policy guidance. |

## Limitations

- Results depend on camera angle, lighting, resolution, occlusion and model quality.
- The default helmet heuristic is not a substitute for a dedicated, validated helmet-detection model.
- License-plate OCR is an automated estimate and requires manual verification.
- A detected event should not be treated as proof of a traffic offence without appropriate human review.

## Responsible Use

Use this project for learning, experimentation and traffic-safety research. Follow applicable privacy and data-protection laws when handling video footage, identifiable people or vehicle registration details. Do not use automated predictions as the sole basis for enforcement decisions.
