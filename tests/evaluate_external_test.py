import sys
import csv
import json
import time
import math
import cv2
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.core.config import (
    MODEL_NAME,
    CONFIDENCE_THRESHOLD,
    FIRE_CONFIDENCE_THRESHOLD,
    FIRE_NMS_IOU_THRESHOLD,
    MODEL_PATH,
)

from backend.app.services.inference import InferenceEngine

DATASET = ROOT / "tests" / "external_test_100"
IMAGES_DIR = DATASET / "images"
XML_DIR = DATASET / "annotations"

IOU_THRESHOLD = 0.50
CLASSES = ["fire", "smoke"]


def calculate_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0.0, x2 - x1) *
        max(0.0, y2 - y1)
    )

    area_a = (
        max(0.0, a[2] - a[0]) *
        max(0.0, a[3] - a[1])
    )

    area_b = (
        max(0.0, b[2] - b[0]) *
        max(0.0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_ground_truth(image_path, xml_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path.name}")

    height, width = image.shape[:2]
    root = ET.parse(xml_path).getroot()

    size = root.find("size")

    if size is None:
        raise ValueError(f"Missing size in {xml_path.name}")

    xml_width = int(size.findtext("width", "0"))
    xml_height = int(size.findtext("height", "0"))

    if (width, height) != (xml_width, xml_height):
        raise ValueError(
            f"Dimension mismatch: {image_path.name}"
        )

    result = {name: [] for name in CLASSES}

    for obj in root.findall("object"):
        label = (
            obj.findtext("name") or ""
        ).strip().lower()

        if label not in CLASSES:
            raise ValueError(
                f"Unknown class {label!r} in {xml_path.name}"
            )

        node = obj.find("bndbox")

        if node is None:
            raise ValueError(
                f"Missing bounding box in {xml_path.name}"
            )

        box = [
            float(node.findtext("xmin")),
            float(node.findtext("ymin")),
            float(node.findtext("xmax")),
            float(node.findtext("ymax"))
        ]

        if not all(math.isfinite(v) for v in box):
            raise ValueError(
                f"Non-finite coordinates in {xml_path.name}"
            )

        x1, y1, x2, y2 = box

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            raise ValueError(
                f"Invalid box in {xml_path.name}: {box}"
            )

        result[label].append(box)

    return image, result


def calculate_class_metrics(
    class_name,
    predictions,
    ground_truth
):
    ordered = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched = {
        name: set()
        for name in ground_truth
    }

    outcomes = []

    tp = 0
    fp = 0

    recall_values = []
    precision_values = []

    for prediction in ordered:
        image_name = prediction["image"]
        boxes = ground_truth[image_name][class_name]

        best_iou = 0.0
        best_index = None

        for index, gt_box in enumerate(boxes):
            if index in matched[image_name]:
                continue

            score = calculate_iou(
                prediction["bbox_xyxy"],
                gt_box
            )

            if score > best_iou:
                best_iou = score
                best_index = index

        if best_index is not None and best_iou >= IOU_THRESHOLD:
            matched[image_name].add(best_index)
            prediction["outcome"] = "TP"
            tp += 1
        else:
            prediction["outcome"] = "FP"
            fp += 1

        prediction["best_iou_same_class"] = round(
            best_iou, 6
        )

        outcomes.append(prediction)

        total_gt = sum(
            len(boxes[class_name])
            for boxes in ground_truth.values()
        )

        recall_values.append(
            tp / total_gt if total_gt else 0.0
        )

        precision_values.append(
            tp / (tp + fp) if tp + fp else 0.0
        )

    total_gt = sum(
        len(boxes[class_name])
        for boxes in ground_truth.values()
    )

    fn = total_gt - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_gt if total_gt else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    # 101-point observed AP at IoU=0.50.
    # Predictions below the active backend confidence thresholds
    # are unavailable, so this is not full standard AP.
    ap_values = []

    for point in range(101):
        target_recall = point / 100

        eligible = [
            p for r, p in zip(
                recall_values,
                precision_values
            )
            if r >= target_recall
        ]

        ap_values.append(
            max(eligible) if eligible else 0.0
        )

    ap50_observed = sum(ap_values) / 101

    return {
        "class": class_name,
        "ground_truth": total_gt,
        "predictions": len(ordered),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "AP50_observed": ap50_observed
    }, outcomes


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Model not found: {MODEL_PATH}")

    images = sorted(
        p for p in IMAGES_DIR.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp"
        }
    )

    xml_lookup = {
        p.stem: p
        for p in XML_DIR.glob("*.xml")
    }

    if len(images) != 100 or len(xml_lookup) != 100:
        raise SystemExit(
            f"Expected 100 images and XML files; "
            f"found {len(images)} and {len(xml_lookup)}"
        )

    if len(xml_lookup) != len(list(XML_DIR.glob("*.xml"))):
        raise SystemExit("Duplicate XML filename stems.")

    print("===== EXTERNAL TEST EVALUATION =====")
    print("Model:", MODEL_NAME)
    print("Images:", len(images))
    print("IoU matching threshold:", IOU_THRESHOLD)
    print("Fire confidence:", FIRE_CONFIDENCE_THRESHOLD)
    print("Fire NMS IoU:", FIRE_NMS_IOU_THRESHOLD)
    print("Smoke confidence:", CONFIDENCE_THRESHOLD)
    print("Smoke NMS: unchanged")
    print("\nLoading ONNX inference engine...")

    engine = InferenceEngine()

    ground_truth = {}
    predictions = []
    image_rows = []
    inference_times = []

    class_counts = Counter()

    # Validate Ground Truth before inference.
    for image_path in images:
        xml_path = xml_lookup.get(image_path.stem)

        if xml_path is None:
            raise SystemExit(
                f"Missing annotation for {image_path.name}"
            )

        image, labels = load_ground_truth(
            image_path,
            xml_path
        )

        ground_truth[image_path.name] = labels

        for class_name in CLASSES:
            class_counts[class_name] += len(labels[class_name])

    if class_counts["fire"] != 69:
        raise SystemExit(
            f"Expected 69 Fire boxes, found {class_counts['fire']}"
        )

    if class_counts["smoke"] != 67:
        raise SystemExit(
            f"Expected 67 Smoke boxes, found {class_counts['smoke']}"
        )

    print("\nGround Truth verification: PASS")
    print("Fire:", class_counts["fire"])
    print("Smoke:", class_counts["smoke"])
    print("\nRunning inference on 100 images...")

    start = time.perf_counter()

    for index, image_path in enumerate(images, start=1):
        image = cv2.imread(str(image_path))

        response = engine.predict(image)

        detections = response["detections"]
        inference_ms = response["inference_time_ms"]

        inference_times.append(inference_ms)

        counts = Counter()

        for detection in detections:
            name = detection["class_name"].strip().lower()

            if name not in CLASSES:
                raise ValueError(
                    f"Unexpected model class: {name}"
                )

            item = {
                "image": image_path.name,
                "class_name": name,
                "confidence": float(detection["confidence"]),
                "bbox_xyxy": [
                    float(v)
                    for v in detection["bbox_xyxy"]
                ]
            }

            predictions.append(item)
            counts[name] += 1

        image_rows.append({
            "image": image_path.name,
            "gt_fire": len(ground_truth[image_path.name]["fire"]),
            "gt_smoke": len(ground_truth[image_path.name]["smoke"]),
            "pred_fire": counts["fire"],
            "pred_smoke": counts["smoke"],
            "inference_time_ms": inference_ms
        })

        if index % 10 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)}")

    wall_time = time.perf_counter() - start

    all_outcomes = []
    class_metrics = {}

    for class_name in CLASSES:
        class_predictions = [
            p.copy()
            for p in predictions
            if p["class_name"] == class_name
        ]

        metrics, outcomes = calculate_class_metrics(
            class_name,
            class_predictions,
            ground_truth
        )

        class_metrics[class_name] = metrics
        all_outcomes.extend(outcomes)

    # Combined micro metrics across Fire and Smoke.
    total_tp = sum(m["TP"] for m in class_metrics.values())
    total_fp = sum(m["FP"] for m in class_metrics.values())
    total_fn = sum(m["FN"] for m in class_metrics.values())
    total_gt = sum(m["ground_truth"] for m in class_metrics.values())

    micro_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )

    micro_recall = total_tp / total_gt if total_gt else 0.0

    micro_f1 = (
        2 * micro_precision * micro_recall /
        (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )

    macro_ap50_observed = sum(
        class_metrics[name]["AP50_observed"]
        for name in CLASSES
    ) / len(CLASSES)

    summary = {
        "model": MODEL_NAME,
        "provider": "CPUExecutionProvider",
        "dataset": "External Test Only - 100 Images",
        "image_count": len(images),
        "ground_truth": dict(class_counts),
        "class_metrics": class_metrics,
        "combined_micro": {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "precision": micro_precision,
            "recall": micro_recall,
            "f1_score": micro_f1,
            "macro_AP50_observed": macro_ap50_observed
        },
        "settings": {
            "matching_iou": IOU_THRESHOLD,
            "fire_confidence": FIRE_CONFIDENCE_THRESHOLD,
            "fire_nms_iou": FIRE_NMS_IOU_THRESHOLD,
            "smoke_confidence": CONFIDENCE_THRESHOLD,
            "smoke_nms": "unchanged"
        },
        "performance": {
            "mean_inference_time_ms": (
                sum(inference_times) / len(inference_times)
                if inference_times else 0
            ),
            "total_wall_time_seconds": wall_time
        },
        "ap_note": (
            "AP50_observed uses only predictions returned after "
            "the current per-class confidence filters. It is not "
            "full standard AP/mAP over unfiltered raw candidates."
        )
    }

    output_dir = ROOT / "runs" / (
        "external_test_eval_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    with (output_dir / "metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    with (output_dir / "per_image.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(image_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(image_rows)

    prediction_fields = [
        "image",
        "class_name",
        "confidence",
        "bbox_xyxy",
        "best_iou_same_class",
        "outcome"
    ]

    with (output_dir / "predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=prediction_fields
        )
        writer.writeheader()

        for item in all_outcomes:
            row = dict(item)
            row["bbox_xyxy"] = json.dumps(row["bbox_xyxy"])

            writer.writerow({
                key: row.get(key, "")
                for key in prediction_fields
            })

    print("\n===== EXTERNAL TEST RESULTS =====")

    for class_name in CLASSES:
        m = class_metrics[class_name]

        print(f"\n--- {class_name.upper()} ---")

        for key in [
            "ground_truth",
            "predictions",
            "TP",
            "FP",
            "FN",
            "precision",
            "recall",
            "f1_score",
            "AP50_observed"
        ]:
            print(f"{key}: {m[key]}")

    print("\n--- COMBINED MICRO ---")

    for key, value in summary["combined_micro"].items():
        print(f"{key}: {value}")

    print("\nMean inference time (ms):", summary["performance"]["mean_inference_time_ms"])
    print("Total evaluation time (s):", wall_time)

    print("\nResults saved to:")
    print(output_dir.resolve())

    print(
        "\nNOTE: This is an external test sample. "
        "It does not by itself prove that these images were absent "
        "from every possible training source."
    )


if __name__ == "__main__":
    main()
