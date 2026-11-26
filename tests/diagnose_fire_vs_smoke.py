import sys
import csv
import json
import cv2
import numpy as np
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))

from inference import (
    CLASS_NAMES,
    preprocess_image,
    restore_coordinates
)

MODEL = ROOT / "models/fireguardai_yolo26n.onnx"
IMAGE_DIR = ROOT / "tests/validation/images"
XML_DIR = ROOT / "tests/validation/annotations"

CURRENT_RUN = ROOT / "runs/validation_fire_eval_20261126_045148"

RAW_FLOOR = 0.05
IOU_THRESHOLD = 0.50


def iou(a, b):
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


# Load current Fire predictions to identify the exact 52 missed GTs.
with (CURRENT_RUN / "predictions.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    current_rows = list(csv.DictReader(f))

current_by_image = defaultdict(list)

for row in current_rows:
    current_by_image[row["image"]].append({
        "confidence": float(row["confidence"]),
        "bbox": json.loads(row["bbox_xyxy"])
    })

ground_truth = load_ground_truth()
missed = []

for image_name, gt_boxes in ground_truth.items():
    matched = set()

    ordered = sorted(
        current_by_image[image_name],
        key=lambda p: p["confidence"],
        reverse=True
    )

    for pred in ordered:
        candidates = [
            (iou(pred["bbox"], gt), index)
            for index, gt in enumerate(gt_boxes)
            if index not in matched
        ]

        if not candidates:
            continue

        best_score, best_index = max(candidates)

        if best_score >= IOU_THRESHOLD:
            matched.add(best_index)

    for index, box in enumerate(gt_boxes):
        if index not in matched:
            missed.append({
                "image": image_name,
                "gt_index": index + 1,
                "bbox": box
            })


# Load the original ONNX model.
import onnxruntime as ort

session = ort.InferenceSession(
    str(MODEL),
    providers=["CPUExecutionProvider"]
)

input_meta = session.get_inputs()[0]
output_meta = session.get_outputs()[0]

if output_meta.shape != [1, 300, 6]:
    raise RuntimeError(f"Unexpected model output: {output_meta.shape}")

raw_by_image = defaultdict(lambda: defaultdict(list))

print("Model classes:", CLASS_NAMES)
print("Providers:", session.get_providers())
print("Missed GT objects:", len(missed))
print("\nCollecting raw candidates for BOTH classes...")

images = sorted(IMAGE_DIR.glob("*.jpg"))

for index, image_path in enumerate(images, start=1):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read: {image_path}")

    height, width = image.shape[:2]

    tensor, transform = preprocess_image(image)

    output = session.run(
        [output_meta.name],
        {input_meta.name: tensor}
    )[0]

    for row in output[0]:
        if not np.isfinite(row).all():
            continue

        x1, y1, x2, y2, confidence, class_value = row

        class_id = int(round(float(class_value)))
        class_name = CLASS_NAMES.get(class_id)

        if class_name not in ("fire", "smoke"):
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

        raw_by_image[image_path.name][class_name].append({
            "confidence": confidence,
            "bbox": [float(v) for v in bbox]
        })

    if index % 10 == 0:
        print(f"Processed {index}/{len(images)}")


records = []

for item in missed:
    name = item["image"]
    gt_box = item["bbox"]

    fire_candidates = raw_by_image[name]["fire"]
    smoke_candidates = raw_by_image[name]["smoke"]

    def best_candidate(candidates):
        if not candidates:
            return 0.0, None

        best = max(
            candidates,
            key=lambda p: iou(p["bbox"], gt_box)
        )

        return iou(best["bbox"], gt_box), best["confidence"]

    fire_iou, fire_conf = best_candidate(fire_candidates)
    smoke_iou, smoke_conf = best_candidate(smoke_candidates)

    fire_match = fire_iou >= IOU_THRESHOLD
    smoke_match = smoke_iou >= IOU_THRESHOLD

    if fire_match and smoke_match:
        category = "both_classes_overlap"
    elif fire_match:
        category = "fire_candidate_overlap"
    elif smoke_match:
        category = "smoke_candidate_overlap"
    else:
        category = "neither_class_overlaps"

    records.append({
        "image": name,
        "gt_index": item["gt_index"],
        "best_fire_iou": round(fire_iou, 5),
        "best_fire_confidence": (
            round(fire_conf, 5) if fire_conf is not None else None
        ),
        "best_smoke_iou": round(smoke_iou, 5),
        "best_smoke_confidence": (
            round(smoke_conf, 5) if smoke_conf is not None else None
        ),
        "category": category
    })


counts = Counter(r["category"] for r in records)

print("\n===== FIRE VS SMOKE CONFUSION AUDIT =====")
print("Missed Fire GT:", len(records))
print("Raw candidate floor:", RAW_FLOOR)
print("Matching IoU:", IOU_THRESHOLD)

for category in [
    "fire_candidate_overlap",
    "smoke_candidate_overlap",
    "both_classes_overlap",
    "neither_class_overlaps"
]:
    print(f"{category}: {counts[category]}")

print("\n===== SMOKE-OVERLAP CASES =====")

for r in records:
    if r["best_smoke_iou"] >= IOU_THRESHOLD:
        print(
            f'{r["image"]} | GT#{r["gt_index"]} | '
            f'Smoke IoU={r["best_smoke_iou"]:.3f} | '
            f'Smoke Confidence={r["best_smoke_confidence"]}'
        )

output = CURRENT_RUN / "fire_vs_smoke_confusion_audit.csv"

with output.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(records[0].keys())
    )
    writer.writeheader()
    writer.writerows(records)

print("\nSaved:", output.resolve())
