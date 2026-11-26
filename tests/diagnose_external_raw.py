import sys
import csv
import json
import math
import cv2
import numpy as np
import onnxruntime as ort
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference import (
    CLASS_NAMES,
    preprocess_image,
    restore_coordinates
)

DATASET = ROOT / "tests" / "external_test_100"
IMAGE_DIR = DATASET / "images"
XML_DIR = DATASET / "annotations"

RAW_FLOOR = 0.01
MATCH_IOU = 0.50
NMS_IOU = 0.45

THRESHOLDS = [
    0.025, 0.05, 0.075, 0.10,
    0.15, 0.20, 0.25, 0.30, 0.35
]

CLASSES = ["fire", "smoke"]


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0.0, x2-x1) *
        max(0.0, y2-y1)
    )

    area_a = (
        max(0.0, a[2]-a[0]) *
        max(0.0, a[3]-a[1])
    )

    area_b = (
        max(0.0, b[2]-b[0]) *
        max(0.0, b[3]-b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_gt(xml_path):
    root = ET.parse(xml_path).getroot()
    result = {name: [] for name in CLASSES}

    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().lower()

        if label not in result:
            raise ValueError(f"Unknown class {label}: {xml_path.name}")

        node = obj.find("bndbox")

        box = [
            float(node.findtext("xmin")),
            float(node.findtext("ymin")),
            float(node.findtext("xmax")),
            float(node.findtext("ymax"))
        ]

        result[label].append(box)

    return result


def nms_by_image(predictions, threshold=NMS_IOU):
    groups = defaultdict(list)

    for p in predictions:
        groups[p["image"]].append(p)

    output = []

    for name, items in groups.items():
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
                p for p in ordered
                if iou(best["bbox"], p["bbox"]) <= threshold
            ]

        output.extend(kept)

    return output


def evaluate_class(class_name, predictions, gt):
    ordered = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched = {
        name: set()
        for name in gt
    }

    tp = 0
    fp = 0

    for p in ordered:
        boxes = gt[p["image"]][class_name]

        available = [
            (iou(p["bbox"], box), index)
            for index, box in enumerate(boxes)
            if index not in matched[p["image"]]
        ]

        if available:
            best_score, best_index = max(available)
        else:
            best_score, best_index = 0.0, None

        if best_index is not None and best_score >= MATCH_IOU:
            matched[p["image"]].add(best_index)
            tp += 1
        else:
            fp += 1

    total_gt = sum(
        len(boxes[class_name])
        for boxes in gt.values()
    )

    fn = total_gt - tp

    precision = tp / (tp+fp) if tp+fp else 0
    recall = tp / total_gt if total_gt else 0

    f1 = (
        2*precision*recall/(precision+recall)
        if precision+recall else 0
    )

    return {
        "class": class_name,
        "ground_truth": total_gt,
        "predictions": len(ordered),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "F1": f1
    }


def main():
    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    gt = {
        path.name: load_gt(XML_DIR / f"{path.stem}.xml")
        for path in images
    }

    if len(images) != 100:
        raise SystemExit(f"Expected 100 images, found {len(images)}")

    session = ort.InferenceSession(
        str(ROOT / "models" / "fireguardai_yolo26n.onnx"),
        providers=["CPUExecutionProvider"]
    )

    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]

    raw = []

    print("Model classes:", CLASS_NAMES)
    print("Provider:", session.get_providers())
    print("Collecting raw candidates at confidence >= 0.01")

    for index, path in enumerate(images, start=1):
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Unreadable image: {path.name}")

        height, width = image.shape[:2]
        tensor, transform = preprocess_image(image)

        output = session.run(
            [out.name],
            {inp.name: tensor}
        )[0]

        for row in output[0]:
            if not np.isfinite(row).all():
                continue

            x1, y1, x2, y2, confidence, class_value = row
            class_id = int(round(float(class_value)))
            class_name = CLASS_NAMES.get(class_id)

            if class_name not in CLASSES:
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

            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue

            raw.append({
                "image": path.name,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [float(v) for v in bbox]
            })

        if index % 10 == 0:
            print(f"Processed {index}/100")

    print("\nRaw candidates:", len(raw))

    # Threshold sweep with diagnostic per-class NMS.
    sweep = []

    for class_name in CLASSES:
        class_raw = [
            p for p in raw
            if p["class_name"] == class_name
        ]

        for threshold in THRESHOLDS:
            selected = [
                p.copy() for p in class_raw
                if p["confidence"] >= threshold
            ]

            filtered = nms_by_image(selected)
            metrics = evaluate_class(class_name, filtered, gt)

            sweep.append({
                "class": class_name,
                "confidence": threshold,
                "nms_iou": NMS_IOU,
                **metrics
            })

    # Reproduce actual production settings separately.
    production = {}

    for class_name, threshold in [
        ("fire", 0.30),
        ("smoke", 0.25)
    ]:
        selected = [
            p.copy() for p in raw
            if p["class_name"] == class_name
            and p["confidence"] >= threshold
        ]

        # Production applies Fire NMS only.
        if class_name == "fire":
            selected = nms_by_image(selected)

        production[class_name] = evaluate_class(
            class_name,
            selected,
            gt
        )

    # Cross-class overlap audit for every Ground Truth box.
    confusion = []

    candidates_by_image = defaultdict(
        lambda: defaultdict(list)
    )

    for p in raw:
        candidates_by_image[p["image"]][p["class_name"]].append(p)

    for image_name, class_boxes in gt.items():
        raw_classes = candidates_by_image[image_name]

        for expected_class in CLASSES:
            opposite_class = (
                "smoke" if expected_class == "fire" else "fire"
            )

            for gt_index, gt_box in enumerate(
                class_boxes[expected_class],
                start=1
            ):
                def best(candidates):
                    if not candidates:
                        return 0.0, None

                    item = max(
                        candidates,
                        key=lambda p: iou(p["bbox"], gt_box)
                    )

                    return (
                        iou(item["bbox"], gt_box),
                        item["confidence"]
                    )

                correct_iou, correct_conf = best(
                    raw_classes[expected_class]
                )

                wrong_iou, wrong_conf = best(
                    raw_classes[opposite_class]
                )

                if correct_iou >= MATCH_IOU and wrong_iou >= MATCH_IOU:
                    category = "both_classes_overlap"
                elif correct_iou >= MATCH_IOU:
                    category = "correct_class_overlap"
                elif wrong_iou >= MATCH_IOU:
                    category = "opposite_class_overlap"
                elif max(correct_iou, wrong_iou) > 0:
                    category = "partial_localization"
                else:
                    category = "no_overlap"

                confusion.append({
                    "image": image_name,
                    "ground_truth_class": expected_class,
                    "gt_index": gt_index,
                    "best_correct_iou": round(correct_iou, 6),
                    "best_correct_confidence": correct_conf,
                    "best_opposite_iou": round(wrong_iou, 6),
                    "best_opposite_confidence": wrong_conf,
                    "category": category
                })

    output_dir = ROOT / "runs" / (
        "external_raw_diagnostic_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    with (output_dir / "threshold_sweep.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep[0].keys()))
        writer.writeheader()
        writer.writerows(sweep)

    with (output_dir / "class_confusion.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(confusion[0].keys())
        )
        writer.writeheader()
        writer.writerows(confusion)

    with (output_dir / "raw_candidates.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "class_name", "confidence", "bbox"]
        )
        writer.writeheader()

        for p in raw:
            writer.writerow({
                **p,
                "bbox": json.dumps(p["bbox"])
            })

    print("\n===== PRODUCTION PARITY =====")

    for class_name, metrics in production.items():
        print(
            f'{class_name}: '
            f'TP={metrics["TP"]}, FP={metrics["FP"]}, '
            f'FN={metrics["FN"]}, '
            f'Precision={metrics["precision"]:.4f}, '
            f'Recall={metrics["recall"]:.4f}, '
            f'F1={metrics["F1"]:.4f}'
        )

    print("\n===== RAW THRESHOLD SWEEP =====")

    for class_name in CLASSES:
        print(f"\n--- {class_name.upper()} ---")

        print(
            f'{"Conf":<8} {"TP":<5} {"FP":<5} '
            f'{"FN":<5} {"Precision":<11} '
            f'{"Recall":<10} {"F1":<9}'
        )

        for r in sweep:
            if r["class"] != class_name:
                continue

            print(
                f'{r["confidence"]:<8.3f} '
                f'{r["TP"]:<5} {r["FP"]:<5} {r["FN"]:<5} '
                f'{r["precision"]:<11.4f} '
                f'{r["recall"]:<10.4f} {r["F1"]:<9.4f}'
            )

    print("\n===== CLASS CONFUSION AUDIT =====")

    totals = defaultdict(Counter)

    for row in confusion:
        totals[row["ground_truth_class"]][row["category"]] += 1

    for class_name in CLASSES:
        print(f"\nGround Truth {class_name.upper()}:")

        for category, count in totals[class_name].items():
            print(f"{category}: {count}")

    print("\nResults saved to:")
    print(output_dir.resolve())


if __name__ == "__main__":
    main()
