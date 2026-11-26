from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT / "models" / "fireguardai_yolo26n.onnx"
)

RESULTS_DIR = (
    PROJECT_ROOT / "backend" / "storage" / "results"
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}

CONFIDENCE_THRESHOLD = 0.25

# Fire-specific experimental post-processing
FIRE_CONFIDENCE_THRESHOLD = 0.30
FIRE_NMS_IOU_THRESHOLD = 0.45

IMAGE_SIZE = 640

MODEL_NAME = "FireGuardAI YOLO26n"
