# CrackCheck Backend

This FastAPI backend runs the CrackCheck ResNet-18 model and returns:

- Normal, Minor Crack, or Major Crack classification
- Confidence and per-class probabilities
- Grad-CAM visualization
- Approximate pixel-based crack length, width, and area
- Annotated crack image when the measurement is considered reliable
- Maintenance recommendation

The pixel measurement is a supporting capstone feature. It is intended for
clear, close-up wall images and is not an engineering-grade millimeter or
centimeter measurement.

## Project files

```text
backend/
├── app.py
├── model_utils.py
├── crackcheck_final_model.pth
├── requirements.txt
├── README.md
├── run_server.bat
├── run_server.sh
└── .vscode/
    └── launch.json
```

The virtual environment is intentionally not included. Create a new one on
your computer to avoid platform-specific dependency problems.

## Windows setup

Open Command Prompt or PowerShell inside the `backend` folder:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

You may also run:

```powershell
run_server.bat
```

## macOS or Linux setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
chmod +x run_server.sh
./run_server.sh
```

## Test the backend

Open:

```text
http://127.0.0.1:8000/health
```

Expected model status:

```json
{
  "status": "ok",
  "device": "cpu",
  "classes": [
    "Normal",
    "Minor Crack",
    "Major Crack"
  ],
  "image_size": 224
}
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Use `POST /analyze`, select a JPEG, PNG, or WebP image in the `file` field,
then press **Execute**.

## Flutter connection

Android emulator:

```dart
const baseUrl = 'http://10.0.2.2:8000';
```

Physical phone on the same Wi-Fi:

```dart
const baseUrl = 'http://YOUR_COMPUTER_LOCAL_IP:8000';
```

Find the computer's IPv4 address with `ipconfig` on Windows.

## POST /analyze response

```json
{
  "prediction": "Major Crack",
  "confidence": 0.9871,
  "probabilities": {
    "Normal": 0.003,
    "Minor Crack": 0.0099,
    "Major Crack": 0.9871
  },
  "recommendation": "Immediate structural inspection is recommended...",
  "measurement_found": true,
  "measurement_reliable": true,
  "measurement_message": null,
  "measurement_limitation": "Approximate pixel-based measurement only...",
  "length_px": 184.0,
  "width_px": 7.2,
  "area_px": 1246.0,
  "gradcam_overlay_b64": "<base64 JPEG>",
  "annotated_crack_b64": "<base64 JPEG or null>"
}
```

For difficult images, classification can still succeed while the API returns:

```json
{
  "measurement_found": false,
  "measurement_reliable": false,
  "measurement_message": "The image was classified as a crack, but the pixel measurement could not be estimated reliably. Capture a closer and clearer image.",
  "length_px": null,
  "width_px": null,
  "area_px": null,
  "annotated_crack_b64": null
}
```

## Environment variable

The bundled model is loaded from:

```text
backend/crackcheck_final_model.pth
```

To use another path:

```powershell
set CRACKCHECK_MODEL_PATH=C:\path\to\model.pth
```

or on macOS/Linux:

```bash
export CRACKCHECK_MODEL_PATH=/path/to/model.pth
```
