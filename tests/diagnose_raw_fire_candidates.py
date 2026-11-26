import csv
import json
import math
import sys
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference import (
    CLASS_NAMES,
    preprocess_image,
    restore_coordinates
)

MODEL = ROOT / "models/fireguardai_yolo26n.onnx"
IMAGE_DIR = ROOT / "tests/validation/images"
XML_DIR = ROOT / "tests/validation/annotations"

RAW_FLOOR = 0.05
NMS_IOU = 0.45
MATCH_IOU = 0.50

THRESHOLDS = [
    0.05, 0.075, 0.10, 0.125,
    0.15, 0.175, 0.20, 0.225,
    0.25, 0.275, 0.30, 0.35
]


def calculate_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def load_ground_truth():
    result = {}

    for xml_path in XML_DIR.glob("*.xml"):
        root = ET.parse(xml_path).getroot()

        filename = root.findtext("filename")
        if not filename:
            raise ValueError(f"Missing filename: {xml_path}")

        filename = Path(filename.replace("\\", "/")).name
        boxes = []

        for obj in root.findall("object"):
            label = (obj.findtext("name") or "").strip().lower()

            if label != "fire":
                continue

            node = obj.find("bndbox")
            boxes.append([
                float(node.findtext("xmin")),
                float(node.findtext("ymin")),
                float(node.findtext("xmax")),
                float(node.findtext("ymax"))
            ])

        result[filename] = boxes

    return result


def apply_nms(items):
    ordered = sorted(
        items,
        key=lambda p: p["confidence"],
        reverse=True
    )

    kept = []

    while ordered:
        best = ordered.pop(0)
        kept.append(best)

        ordered = [
            candidate for candidate in ordered
            if calculate_iou(
                best["bbox"],
                candidate["bbox"]
            ) <= NMS_IOU
        ]

    return kept


def evaluate(predictions, ground_truth):
    grouped = defaultdict(list)

    for p in predictions:
        grouped[p["image"]].append(p)

    filtered = []

    for image_name, image_predictions in grouped.items():
        filtered.extend(apply_nms(image_predictions))

    filtered.sort(
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched = {name: set() for name in ground_truth}

    tp = 0
    fp = 0

    for p in filtered:
        name = p["image"]
        boxes = ground_truth[name]

        scores = [
            calculate_iou(p["bbox"], gt)
            if index not in matched[name] else -1
            for index, gt in enumerate(boxes)
        ]

        if not scores:
            fp += 1
            continue

        best_index = max(
            range(len(scores)),
            key=lambda i: scores[i]
        )

        if scores[best_index] >= MATCH_IOU:
            matched[name].add(best_index)
            tp += 1
        else:
            fp += 1

    total_gt = sum(len(boxes) for boxes in ground_truth.values())
    fn = total_gt - tp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / total_gt if total_gt else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "predictions": len(filtered),
        "precision": precision,
        "recall": recall,
        "F1": f1
    }


def main():
    if not MODEL.is_file():
        raise SystemExit(f"ONNX model not found: {MODEL}")

    images = sorted(IMAGE_DIR.glob("*.jpg"))
    ground_truth = load_ground_truth()

    if len(images) != 100 or len(ground_truth) != 100:
        raise SystemExit("Expected 100 images and 100 XML annotations.")

    total_gt = sum(len(v) for v in ground_truth.values())

    if total_gt != 122:
        raise SystemExit(f"Expected 122 GT boxes, found {total_gt}")

    print("Loading ONNX Runtime...")
    session = ort.InferenceSession(
        str(MODEL),
        providers=["CPUExecutionProvider"]
    )

    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    if output_meta.shape != [1, 300, 6]:
        raise SystemExit(f"Unexpected model output: {output_meta.shape}")

    print("Classes:", CLASS_NAMES)
    print("Provider:", session.get_providers())
    print("Reading raw Fire candidates...")

    raw_candidates = []
    rejected_geometry = 0

    for index, image_path in enumerate(images, start=1):
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read {image_path}")

        height, width = image.shape[:2]

        tensor, transform = preprocess_image(image)

        output = session.run(
            [output_meta.name],
            {input_meta.name: tensor}
        )[0]

        if output.shape != (1, 300, 6):
            raise RuntimeError(f"Unexpected output: {output.shape}")

        for row in output[0]:
            if not np.isfinite(row).all():
                continue

            x1, y1, x2, y2, confidence, class_value = row

            class_id = int(round(float(class_value)))

            if CLASS_NAMES.get(class_id) != "fire":
                continue

            confidence = float(confidence)

            if confidence < RAW_FLOOR:
                continue

            bbox = restore_coordinates(
                [x1, y1, x2, y2],
                transform,
                width,
                height
            )

            if (
                bbox[2] <= bbox[0]
                or bbox[3] <= bbox[1]
            ):
                rejected_geometry += 1
                continue

            raw_candidates.append({
                "image": image_path.name,
                "confidence": confidence,
                "bbox": [float(v) for v in bbox]
            })

        if index % 10 == 0:
            print(f"Processed {index}/100")

    print("\nRaw Fire candidates:", len(raw_candidates))
    print("Rejected geometry:", rejected_geometry)

    results = []

    for threshold in THRESHOLDS:
        selected = [
            p for p in raw_candidates
            if p["confidence"] >= threshold
        ]

        metrics = evaluate(selected, ground_truth)

        results.append({
            "confidence": threshold,
            "nms_iou": NMS_IOU,
            **metrics
        })

    out_dir = ROOT / "runs" / (
        "raw_fire_diagnostic_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=False)

    with (out_dir / "raw_candidates.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "confidence", "bbox"]
        )
        writer.writeheader()

        for p in raw_candidates:
            writer.writerow({
                "image": p["image"],
                "confidence": p["confidence"],
                "bbox": json.dumps(p["bbox"])
            })

    with (out_dir / "threshold_sweep.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n===== RAW FIRE CONFIDENCE SWEEP =====")
    print("Ground Truth:", total_gt)
    print("NMS IoU:", NMS_IOU)
    print()

    print(
        f'{"Conf":<8} {"Pred":<7} {"TP":<6} '
        f'{"FP":<6} {"FN":<6} '
        f'{"Precision":<12} {"Recall":<10} {"F1":<9}'
    )

    for r in results:
        print(
            f'{r["confidence"]:<8.3f} '
            f'{r["predictions"]:<7} '
            f'{r["TP"]:<6} {r["FP"]:<6} {r["FN"]:<6} '
            f'{r["precision"]:<12.4f} '
            f'{r["recall"]:<10.4f} '
            f'{r["F1"]:<9.4f}'
        )

    current = next(
        r for r in results
        if abs(r["confidence"] - 0.30) < 1e-9
    )

    print("\nParity check against current Backend:")
    print("Expected: TP=70, FP=21, FN=52")
    print(
        f'Actual: TP={current["TP"]}, '
        f'FP={current["FP"]}, FN={current["FN"]}'
    )

    if (
        current["TP"], current["FP"], current["FN"]
    ) == (70, 21, 52):
        print("PIPELINE PARITY: PASS")
    else:
        print("PIPELINE PARITY: REVIEW REQUIRED")

    print("\nResults folder:", out_dir.resolve())


if __name__ == "__main__":
    main()
