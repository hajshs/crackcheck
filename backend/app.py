"""
CrackCheck FastAPI backend.

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /health
    POST /analyze
"""

from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from model_utils import CrackCheckModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("crackcheck")

BASE_DIR = Path(__file__).resolve().parent

configured_model_path = os.environ.get(
    "CRACKCHECK_MODEL_PATH",
    str(BASE_DIR / "crackcheck_final_model.pth"),
)

MODEL_PATH = Path(configured_model_path).expanduser()

if not MODEL_PATH.is_absolute():
    MODEL_PATH = (BASE_DIR / MODEL_PATH).resolve()

# Limit CPU thread oversubscription. This keeps Grad-CAM responsive on
# development laptops and small cloud servers.
CPU_THREAD_COUNT = max(
    1,
    min(
        4,
        os.cpu_count() or 1,
    ),
)

torch.set_num_threads(
    CPU_THREAD_COUNT
)

try:
    torch.set_num_interop_threads(
        1
    )
except RuntimeError:
    # PyTorch only allows this setting before parallel work has started.
    pass

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}

app = FastAPI(
    title="CrackCheck API",
    version="2.0.0",
    description=(
        "ResNet-18 wall-crack classification, Grad-CAM visualization, "
        "and approximate OpenCV pixel measurement."
    ),
)

# Development-friendly CORS configuration for Flutter mobile/web testing.
# Restrict this list before deploying a public production server.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: Optional[CrackCheckModel] = None
_startup_error: Optional[str] = None


@app.on_event("startup")
def startup_event() -> None:
    """Load the trained model once when the API starts."""
    global _engine, _startup_error

    _engine = None
    _startup_error = None

    if not MODEL_PATH.exists():
        _startup_error = (
            f"Model file was not found at: {MODEL_PATH}"
        )

        logger.error(_startup_error)
        return

    try:
        _engine = CrackCheckModel(
            bundle_path=MODEL_PATH,
            device=DEVICE,
        )

        logger.info(
            "Model loaded successfully. Classes=%s Device=%s",
            _engine.class_names,
            _engine.device,
        )

    except Exception as error:
        _startup_error = str(error)
        logger.exception("Could not load the CrackCheck model.")


def _require_engine() -> CrackCheckModel:
    if _engine is None:
        detail = (
            _startup_error
            or "The CrackCheck model has not been loaded."
        )

        raise HTTPException(
            status_code=503,
            detail=detail,
        )

    return _engine


def _encode_rgb_array_to_b64_jpg(
    rgb_array: np.ndarray,
) -> str:
    """Encode an RGB uint8 array as a base64 JPEG string."""
    array = np.asarray(rgb_array)

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            "Expected an RGB image array with shape H x W x 3."
        )

    if array.dtype != np.uint8:
        if float(array.max()) <= 1.0:
            array = array * 255.0

        array = np.clip(
            array,
            0,
            255,
        ).astype(np.uint8)

    bgr = cv2.cvtColor(
        array,
        cv2.COLOR_RGB2BGR,
    )

    success, buffer = cv2.imencode(
        ".jpg",
        bgr,
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )

    if not success:
        raise RuntimeError(
            "Failed to encode an image for the API response."
        )

    return base64.b64encode(
        buffer
    ).decode("utf-8")


def _validate_and_open_image(
    image_bytes: bytes,
    content_type: Optional[str],
) -> Image.Image:
    """Validate upload size/type and return an RGB PIL image."""
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="The image is too large. Maximum size is 10 MB.",
        )

    if (
        content_type
        and content_type.lower() not in ALLOWED_CONTENT_TYPES
    ):
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported file type. Upload a JPEG, PNG, "
                "or WebP image."
            ),
        )

    try:
        validation_image = Image.open(
            io.BytesIO(image_bytes)
        )

        validation_image.verify()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image.load()
        return image

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as error:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not read the uploaded image. "
                "Upload a valid JPEG, PNG, or WebP file."
            ),
        ) from error


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "name": "CrackCheck API",
        "version": "2.0.0",
        "health_endpoint": "/health",
        "analysis_endpoint": "/analyze",
        "documentation": "/docs",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Return the current API and model status."""
    return {
        "status": (
            "ok"
            if _engine is not None
            else "model_not_loaded"
        ),
        "device": str(DEVICE),
        "model_path": str(MODEL_PATH),
        "classes": (
            _engine.class_names
            if _engine is not None
            else None
        ),
        "image_size": (
            _engine.img_size
            if _engine is not None
            else None
        ),
        "error": _startup_error,
    }


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
) -> JSONResponse:
    """
    Analyze one wall image.

    Returns:
        - severity classification
        - confidence and class probabilities
        - Grad-CAM visualization
        - approximate crack measurements when reliable
        - annotated crack image when available
        - maintenance recommendation
    """
    engine = _require_engine()

    try:
        image_bytes = await file.read()

    finally:
        await file.close()

    pil_image = _validate_and_open_image(
        image_bytes=image_bytes,
        content_type=file.content_type,
    )

    try:
        (
            report,
            prediction_result,
            measurement,
            gradcam_result,
        ) = engine.analyze(
            image_input=pil_image,
            verbose=False,
        )

        # generate_severity_report only creates Grad-CAM automatically
        # for Minor Crack and Major Crack. Generate it here for Normal too.
        if (
            gradcam_result is None
            or "overlay" not in gradcam_result
        ):
            gradcam_result = engine.gradcam(
                image_input=pil_image
            )

    except Exception as error:
        logger.exception("Image analysis failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Image analysis failed: {error}",
        ) from error

    gradcam_overlay_b64 = None

    if (
        gradcam_result is not None
        and "overlay" in gradcam_result
    ):
        gradcam_overlay_b64 = (
            _encode_rgb_array_to_b64_jpg(
                gradcam_result["overlay"]
            )
        )

    annotated_crack_b64 = None

    if (
        measurement is not None
        and measurement.get("found")
        and measurement.get("annotated_image") is not None
    ):
        annotated_crack_b64 = (
            _encode_rgb_array_to_b64_jpg(
                measurement["annotated_image"]
            )
        )

    response = {
        "prediction": report["prediction"],
        "confidence": round(
            float(report["confidence"]),
            4,
        ),
        "probabilities": {
            class_name: round(
                float(probability),
                4,
            )
            for class_name, probability
            in prediction_result["probabilities"].items()
        },
        "recommendation": report["recommendation"],

        # Approximate pixel-measurement status.
        "measurement_found": report[
            "measurement_found"
        ],
        "measurement_reliable": report[
            "measurement_reliable"
        ],
        "measurement_message": report[
            "measurement_message"
        ],
        "measurement_limitation": report[
            "measurement_limitation"
        ],

        # Kept compatible with the existing Flutter response.
        "length_px": report["length_px"],
        "width_px": report["width_px"],
        "area_px": report["area_px"],

        "gradcam_overlay_b64": gradcam_overlay_b64,
        "annotated_crack_b64": annotated_crack_b64,
    }

    return JSONResponse(
        content=response
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
