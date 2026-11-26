import csv
import json
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

RUN_DIR = ROOT / "runs" / "external_raw_diagnostic_20261126_064117"
RAW_FILE = RUN_DIR / "raw_candidates.csv"

IMAGE_DIR = ROOT / "tests" / "external_test_100" / "images"
XML_DIR = ROOT / "tests" / "external_test_100" / "annotations"

CLASSES = ["fire", "smoke"]
THRESHOLDS = [
    0.025, 0.05, 0.075, 0.10,
    0.15, 0.20, 0.25, 0.30, 0.35
]
NMS_IOU = 0.45


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0]) *
        max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0]) *
        max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_ground_truth():
    gt = {}

    for image in IMAGE_DIR.iterdir():
        if image.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".webp"
        }:
            continue

        xml_path = XML_DIR / f"{image.stem}.xml"
        root = ET.parse(xml_path).getroot()

        gt[image.name] = {
            "fire": [],
            "smoke": []
        }

        for obj in root.findall("object"):
            label = (obj.findtext("name") or "").strip().lower()

            if label not in CLASSES:
                raise ValueError(f"Unknown label: {label}")

            box = obj.find("bndbox")

            gt[image.name][label].append([
                float(box.findtext("xmin")),
                float(box.findtext("ymin")),
                float(box.findtext("xmax")),
                float(box.findtext("ymax"))
            ])

    return gt


def load_predictions():
    predictions = []

    with RAW_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        for row in csv.DictReader(f):
            predictions.append({
                "image": row["image"],
                "class_name": row["class_name"],
                "confidence": float(row["confidence"]),
                "bbox": json.loads(row["bbox"])
            })

    return predictions


def apply_nms(predictions):
    groups = defaultdict(list)

    for p in predictions:
        groups[p["image"]].append(p)

    output = []

    for items in groups.values():
        items = sorted(
            items,
            key=lambda p: p["confidence"],
            reverse=True
        )

        kept = []

        while items:
            best = items.pop(0)
            kept.append(best)

            items = [
                p for p in items
                if iou(best["bbox"], p["bbox"]) <= NMS_IOU
            ]

        output.extend(kept)

    return output


def evaluate(class_name, predictions, gt):
    predictions = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched = {
        image: set()
        for image in gt
    }

    tp = 0
    fp = 0

    for p in predictions:
        boxes = gt[p["image"]][class_name]

        available = [
            (iou(p["bbox"], box), idx)
            for idx, box in enumerate(boxes)
            if idx not in matched[p["image"]]
        ]

        if available:
            score, index = max(available)
        else:
            score, index = 0.0, None

        if index is not None and score >= 0.5:
            matched[p["image"]].add(index)
            tp += 1
        else:
            fp += 1

    total_gt = sum(
        len(item[class_name])
        for item in gt.values()
    )

    fn = total_gt - tp

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / total_gt if total_gt else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "class": class_name,
        "predictions": len(predictions),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "F1": round(f1, 6)
    }


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(RAW_FILE)

    gt = load_ground_truth()
    raw = load_predictions()

    results = []

    for class_name in CLASSES:
        class_raw = [
            p for p in raw
            if p["class_name"] == class_name
        ]

        for mode in ["No_NMS", "NMS_045"]:
            for threshold in THRESHOLDS:
                selected = [
                    p.copy() for p in class_raw
                    if p["confidence"] >= threshold
                ]

                if mode == "NMS_045":
                    selected = apply_nms(selected)

                metrics = evaluate(
                    class_name,
                    selected,
                    gt
                )

                results.append({
                    **metrics,
                    "threshold": threshold,
                    "postprocessing": mode
                })

    output_dir = ROOT / "runs" / (
        "postprocessing_comparison_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    output_file = output_dir / "comparison.csv"

    with output_file.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    for class_name in CLASSES:
        print(f"\n===== {class_name.upper()} =====")

        for mode in ["No_NMS", "NMS_045"]:
            subset = [
                r for r in results
                if r["class"] == class_name
                and r["postprocessing"] == mode
            ]

            best = max(subset, key=lambda r: r["F1"])

            print(f"\n{mode}:")
            print(
                f'Best threshold: {best["threshold"]:.3f} | '
                f'TP={best["TP"]} FP={best["FP"]} '
                f'FN={best["FN"]} | '
                f'Precision={best["precision"]:.4f} '
                f'Recall={best["recall"]:.4f} '
                f'F1={best["F1"]:.4f}'
            )

            print(
                f'{"Threshold":<12} {"TP":<5} {"FP":<5} '
                f'{"FN":<5} {"Precision":<11} '
                f'{"Recall":<10} {"F1":<9}'
            )

            for r in subset:
                print(
                    f'{r["threshold"]:<12.3f} '
                    f'{r["TP"]:<5} {r["FP"]:<5} '
                    f'{r["FN"]:<5} '
                    f'{r["precision"]:<11.4f} '
                    f'{r["recall"]:<10.4f} '
                    f'{r["F1"]:<9.4f}'
                )

    print("\nComparison saved to:")
    print(output_file.resolve())


if __name__ == "__main__":
    main()
