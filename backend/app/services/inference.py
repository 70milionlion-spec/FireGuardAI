import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from backend.app.core.config import (
    MODEL_PATH,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    FIRE_CONFIDENCE_THRESHOLD,
    FIRE_NMS_IOU_THRESHOLD,
    MODEL_NAME,
)

# Import the already tested preprocessing pipeline.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference import (
    CLASS_NAMES,
    preprocess_image,
    restore_coordinates,
    draw_detections,
)


class InferenceEngine:

    def __init__(self, model_path: Path = MODEL_PATH):

        if not model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {model_path}"
            )

        options = ort.SessionOptions()

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_meta = self.session.get_inputs()[0]
        self.output_meta = self.session.get_outputs()[0]

        expected_input = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
        expected_output = [1, 300, 6]

        if self.input_meta.shape != expected_input:
            raise RuntimeError(
                f"Unexpected ONNX input: {self.input_meta.shape}"
            )

        if self.output_meta.shape != expected_output:
            raise RuntimeError(
                f"Unexpected ONNX output: {self.output_meta.shape}"
            )

        self.input_name = self.input_meta.name
        self.output_name = self.output_meta.name

        self.providers = self.session.get_providers()

        print("[FireGuardAI] ONNX model loaded.")
        print("[FireGuardAI] Providers:", self.providers)
        print("[FireGuardAI] Classes:", CLASS_NAMES)

    @staticmethod
    def _apply_fire_nms(detections, iou_threshold):
        """Greedy NMS for Fire detections only."""
        fire_detections = [
            item for item in detections
            if item["class_name"] == "fire"
        ]

        other_detections = [
            item for item in detections
            if item["class_name"] != "fire"
        ]

        fire_detections.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )

        kept = []

        while fire_detections:
            best = fire_detections.pop(0)
            kept.append(best)

            ax1, ay1, ax2, ay2 = best["bbox_xyxy"]
            remaining = []

            for candidate in fire_detections:
                bx1, by1, bx2, by2 = candidate["bbox_xyxy"]

                ix1 = max(ax1, bx1)
                iy1 = max(ay1, by1)
                ix2 = min(ax2, bx2)
                iy2 = min(ay2, by2)

                intersection = (
                    max(0.0, ix2 - ix1) *
                    max(0.0, iy2 - iy1)
                )

                area_a = (
                    max(0.0, ax2 - ax1) *
                    max(0.0, ay2 - ay1)
                )

                area_b = (
                    max(0.0, bx2 - bx1) *
                    max(0.0, by2 - by1)
                )

                union = area_a + area_b - intersection
                overlap = intersection / union if union > 0 else 0.0

                if overlap <= iou_threshold:
                    remaining.append(candidate)

            fire_detections = remaining

        return other_detections + kept

    def predict(self, image_bgr: np.ndarray):

        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError("Invalid image array.")

        height, width = image_bgr.shape[:2]

        tensor, transform = preprocess_image(image_bgr)

        start = time.perf_counter()

        outputs = self.session.run(
            [self.output_name],
            {self.input_name: tensor}
        )

        inference_time_ms = (
            time.perf_counter() - start
        ) * 1000

        predictions = outputs[0]

        if predictions.shape != (1, 300, 6):
            raise RuntimeError(
                f"Unexpected prediction shape: {predictions.shape}"
            )

        detections = []

        for row in predictions[0]:

            if not np.isfinite(row).all():
                continue

            x1, y1, x2, y2, confidence, class_value = row

            confidence = float(confidence)
            class_id = int(round(float(class_value)))

            if class_id not in CLASS_NAMES:
                continue

            class_name = CLASS_NAMES[class_id]

            threshold = (
                FIRE_CONFIDENCE_THRESHOLD
                if class_name == "fire"
                else CONFIDENCE_THRESHOLD
            )

            if confidence < threshold:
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

        # Apply NMS only to Fire; Smoke behavior remains unchanged.
        detections = self._apply_fire_nms(
            detections,
            FIRE_NMS_IOU_THRESHOLD
        )

        detections.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )

        fire_count = sum(
            item["class_name"] == "fire"
            for item in detections
        )

        smoke_count = sum(
            item["class_name"] == "smoke"
            for item in detections
        )

        annotated_image = draw_detections(
            image_bgr,
            detections
        )

        return {
            "detections": detections,
            "annotated_image": annotated_image,
            "inference_time_ms": round(inference_time_ms, 2),
            "summary": {
                "fire": fire_count,
                "smoke": smoke_count,
                "total": len(detections)
            },
            "image": {
                "width": width,
                "height": height
            }
        }
