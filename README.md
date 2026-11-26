# FireGuardAI 🔥

**AI-Powered Fire and Smoke Detection Platform**

FireGuardAI is an experimental computer vision platform for detecting fire and smoke using YOLO26n and ONNX Runtime.

## Features

- Fire and smoke detection.
- ONNX Runtime CPU inference.
- FastAPI REST API.
- React + TypeScript frontend.
- OpenCV image preprocessing.
- Bounding boxes and confidence scores.

## Technology Stack

| Component | Technology |
|---|---|
| Detection Model | YOLO26n |
| Model Format | ONNX |
| Inference | ONNX Runtime |
| Image Processing | OpenCV |
| Backend | FastAPI |
| Frontend | React, TypeScript, Vite |
| Runtime | CPU |

## Model Information

- Model: `models/fireguardai_yolo26n.onnx`
- Input: `1 x 3 x 640 x 640`
- Output: `1 x 300 x 6`

### Class Mapping

| Class ID | Class |
|---|---|
| 0 | Smoke |
| 1 | Fire |

### Inference Configuration

- Fire confidence: 0.30
- Smoke confidence: 0.25
- Fire NMS IoU: 0.45

## Project Structure

```text
FireGuardAI/
├── models/
│   └── fireguardai_yolo26n.onnx
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── schemas/
│   │   └── services/
│   └── requirements.txt
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.ts
├── tests/
├── inference.py
└── README.md
```

## Run Locally on Windows

### Backend

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Backend: `http://127.0.0.1:8000`

### Frontend

Open another PowerShell window:

```powershell
Set-Location ".\frontend"
npm ci
npm run dev
```

Frontend: `http://127.0.0.1:5173/`

## Current Limitations

Initial external evaluation identified a significant performance gap in smoke detection. Further model improvement is ongoing.

FireGuardAI is experimental and is not a certified life-safety system. It must not replace certified fire alarms or emergency systems.

## Author

**Mohammed Amin Jaafar**
