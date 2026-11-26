from pathlib import Path
import json
import time

import cv2
import numpy as np
import onnxruntime as ort


# ==========================================
# FIREGUARDAI CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fireguardai_yolo26n.onnx"
IMAGE_PATH = BASE_DIR / "tests" / "fire_test.webp"
OUTPUT_DIR = BASE_DIR / "runs"

IMAGE_SIZE = 640
CONF_THRESHOLD = 0.25

CLASS_NAMES = {
    0: "smoke",
    1: "fire"
}

# OpenCV uses BGR color order
COLORS = {
    "fire": (40, 40, 255),
    "smoke": (0, 165, 255)
}


# ==========================================
# VALIDATE FILES
# ==========================================

def validate_files():

    for path in (MODEL_PATH, IMAGE_PATH):

        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# ULTRALYTICS-STYLE LETTERBOX
# ==========================================

def preprocess_image(image):

    original_height, original_width = image.shape[:2]

    scale = min(
        IMAGE_SIZE / original_height,
        IMAGE_SIZE / original_width
    )

    resized_width = round(original_width * scale)
    resized_height = round(original_height * scale)

    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR
    )

    pad_width = IMAGE_SIZE - resized_width
    pad_height = IMAGE_SIZE - resized_height

    half_width = pad_width / 2
    half_height = pad_height / 2

    left = round(half_width - 0.1)
    right = round(half_width + 0.1)

    top = round(half_height - 0.1)
    bottom = round(half_height + 0.1)

    letterboxed = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    # BGR -> RGB
    image_rgb = cv2.cvtColor(
        letterboxed,
        cv2.COLOR_BGR2RGB
    )

    # HWC -> CHW -> BCHW
    tensor = image_rgb.transpose(2, 0, 1)

    tensor = np.ascontiguousarray(
        tensor[np.newaxis].astype(np.float32) / 255.0
    )

    transform = {
        "scale": scale,
        "left": left,
        "top": top
    }

    return tensor, transform


# ==========================================
# RESTORE ORIGINAL COORDINATES
# ==========================================

def restore_coordinates(box, transform, width, height):

    box = np.asarray(
        box,
        dtype=np.float32
    ).copy()

    box[[0, 2]] -= transform["left"]
    box[[1, 3]] -= transform["top"]

    box /= transform["scale"]

    box[[0, 2]] = np.clip(
        box[[0, 2]], 0, width
    )

    box[[1, 3]] = np.clip(
        box[[1, 3]], 0, height
    )

    return [
        round(float(v), 2)
        for v in box
    ]


# ==========================================
# DRAW DETECTIONS
# ==========================================

def draw_detections(image, detections):

    annotated = image.copy()

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox_xyxy"]

        class_name = detection["class_name"]
        confidence = detection["confidence"]

        color = COLORS[class_name]

        p1 = (round(x1), round(y1))
        p2 = (round(x2), round(y2))

        cv2.rectangle(
            annotated,
            p1,
            p2,
            color,
            3
        )

        label = f"{class_name.upper()} {confidence:.4f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.65
        thickness = 2

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )
        )

        label_y = max(0, p1[1] - text_height - 10)

        cv2.rectangle(
            annotated,
            (p1[0], label_y),
            (p1[0] + text_width + 8,
             label_y + text_height + baseline + 6),
            color,
            -1
        )

        cv2.putText(
            annotated,
            label,
            (p1[0] + 4, label_y + text_height + 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    return annotated


# ==========================================
# MAIN INFERENCE
# ==========================================

def run_inference():

    validate_files()

    print("=" * 55)
    print("FIREGUARDAI WINDOWS - OPENCV INFERENCE")
    print("=" * 55)

    # Load ONNX model
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    print("ONNX Runtime:", ort.__version__)
    print("OpenCV:", cv2.__version__)
    print("Providers:", session.get_providers())

    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    # Verify model contract
    if input_meta.shape != [1, 3, 640, 640]:
        raise RuntimeError(
            f"Unexpected input: {input_meta.shape}"
        )

    if output_meta.shape != [1, 300, 6]:
        raise RuntimeError(
            f"Unexpected output: {output_meta.shape}"
        )

    # Read image using OpenCV
    image = cv2.imread(
        str(IMAGE_PATH),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("OpenCV could not read the image")

    height, width = image.shape[:2]

    print("Image Dimensions:", width, "x", height)

    # Preprocessing
    input_tensor, transform = preprocess_image(image)

    print("Tensor Shape:", input_tensor.shape)
    print("Letterbox Scale:", transform["scale"])
    print("Padding:", transform["left"], transform["top"])

    # Run inference
    start = time.perf_counter()

    output = session.run(
        [output_meta.name],
        {input_meta.name: input_tensor}
    )[0]

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    if output.shape != (1, 300, 6):
        raise RuntimeError(
            f"Unexpected predictions: {output.shape}"
        )

    # Extract detections
    detections = []

    for row in output[0]:

        if not np.isfinite(row).all():
            continue

        x1, y1, x2, y2, confidence, class_value = row

        confidence = float(confidence)

        if confidence < CONF_THRESHOLD:
            continue

        class_id = int(round(float(class_value)))

        if class_id not in CLASS_NAMES:
            continue

        bbox = restore_coordinates(
            [x1, y1, x2, y2],
            transform,
            width,
            height
        )

        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue

        detections.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": round(confidence, 6),
            "bbox_xyxy": bbox
        })

    detections.sort(
        key=lambda d: d["confidence"],
        reverse=True
    )

    # Summary
    fire_count = sum(
        d["class_name"] == "fire"
        for d in detections
    )

    smoke_count = sum(
        d["class_name"] == "smoke"
        for d in detections
    )

    print("\n========== DETECTION REPORT ==========")

    print("Total:", len(detections))
    print("Fire:", fire_count)
    print("Smoke:", smoke_count)

    for index, detection in enumerate(detections, 1):

        print(f"\nDetection #{index}")
        print("Class:", detection["class_name"])
        print("Confidence:", detection["confidence"])
        print("Bounding Box:", detection["bbox_xyxy"])

    print("\nInference Time:", round(elapsed_ms, 2), "ms")

    # Save annotated image
    annotated = draw_detections(
        image,
        detections
    )

    image_output = (
        OUTPUT_DIR / "fireguard_windows_result.jpg"
    )

    if not cv2.imwrite(str(image_output), annotated):
        raise RuntimeError("Failed to save annotated image")

    # Save JSON report
    report = {
        "model": "FireGuardAI YOLO26n ONNX",
        "provider": session.get_providers(),
        "preprocessing": "OpenCV Ultralytics-style LetterBox",
        "image": {
            "width": width,
            "height": height
        },
        "confidence_threshold": CONF_THRESHOLD,
        "inference_time_ms": round(elapsed_ms, 2),
        "summary": {
            "fire": fire_count,
            "smoke": smoke_count,
            "total": len(detections)
        },
        "detections": detections
    }

    json_output = (
        OUTPUT_DIR / "fireguard_windows_result.json"
    )

    with json_output.open("w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== OUTPUT FILES ==========")
    print("Image:", image_output)
    print("JSON:", json_output)

    print("\nFIREGUARDAI OPENCV INFERENCE COMPLETED!")


if __name__ == "__main__":
    run_inference()
