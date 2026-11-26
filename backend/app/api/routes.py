import json
import logging
import re
from uuid import uuid4

import cv2
import numpy as np

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Request,
    UploadFile,
)

from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import (
    RESULTS_DIR,
    MAX_UPLOAD_BYTES,
    MAX_IMAGE_PIXELS,
    ALLOWED_CONTENT_TYPES,
    MODEL_NAME,
)

from backend.app.schemas.detection import (
    DetectionResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["FireGuardAI"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request):

    engine = getattr(
        request.app.state,
        "inference_engine",
        None
    )

    ready = engine is not None

    return HealthResponse(
        status="ready" if ready else "not_ready",
        model_ready=ready,
        model=MODEL_NAME,
        providers=engine.providers if ready else []
    )


@router.post(
    "/detect",
    response_model=DetectionResponse
)
async def detect_image(
    request: Request,
    file: UploadFile = File(...)
):

    engine = getattr(
        request.app.state,
        "inference_engine",
        None
    )

    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="AI model is not available."
        )

    content_type = (file.content_type or "").lower()

    if content_type not in ALLOWED_CONTENT_TYPES:
        await file.close()

        raise HTTPException(
            status_code=415,
            detail="Unsupported image format. Use JPEG, PNG or WEBP."
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB upload limit."
        )

    # Decode using OpenCV and verify actual image content.
    image_array = np.frombuffer(
        content,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    height, width = image.shape[:2]

    if width <= 0 or height <= 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid image dimensions."
        )

    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed the allowed limit."
        )

    # Execute synchronous ONNX inference outside the event loop.
    try:
        result = await run_in_threadpool(
            engine.predict,
            image
        )

    except Exception:
        logger.exception("FireGuardAI inference failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the image."
        )

    request_id = uuid4().hex

    result_dir = RESULTS_DIR / request_id

    try:
        result_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        image_path = result_dir / "annotated.jpg"

        success, encoded_image = cv2.imencode(
            ".jpg",
            result["annotated_image"],
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not success:
            raise RuntimeError(
                "Failed to encode annotated image."
            )

        image_path.write_bytes(
            encoded_image.tobytes()
        )

        metadata = {
            "request_id": request_id,
            "model": MODEL_NAME,
            "image": result["image"],
            "summary": result["summary"],
            "detections": result["detections"],
            "inference_time_ms": result["inference_time_ms"]
        }

        with (result_dir / "metadata.json").open(
            "w",
            encoding="utf-8"
        ) as output_file:

            json.dump(
                metadata,
                output_file,
                indent=4,
                ensure_ascii=False
            )

    except Exception:
        logger.exception("Failed to save detection result")

        raise HTTPException(
            status_code=500,
            detail="Failed to save detection results."
        )

    return DetectionResponse(
        request_id=request_id,
        model=MODEL_NAME,
        image=result["image"],
        summary=result["summary"],
        detections=result["detections"],
        inference_time_ms=result["inference_time_ms"],
        annotated_image_url=(
            f"/api/v1/results/{request_id}/image"
        )
    )


@router.get("/results/{request_id}/image")
def get_annotated_image(request_id: str):

    # Prevent path traversal.
    if not re.fullmatch(r"[0-9a-f]{32}", request_id):
        raise HTTPException(
            status_code=404,
            detail="Result not found."
        )

    image_path = (
        RESULTS_DIR / request_id / "annotated.jpg"
    )

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Result image not found."
        )

    return FileResponse(
        path=image_path,
        media_type="image/jpeg",
        filename=f"fireguard_{request_id}.jpg"
    )
