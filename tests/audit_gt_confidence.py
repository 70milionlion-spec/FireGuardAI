import csv
import json
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]

RUN_DIR = ROOT / "runs" / "external_raw_diagnostic_20261126_064117"
RAW_FILE = RUN_DIR / "raw_candidates.csv"

IMAGE_DIR = ROOT / "tests" / "external_test_100" / "images"
XML_DIR = ROOT / "tests" / "external_test_100" / "annotations"

THRESHOLDS = {
    "fire": 0.30,
    "smoke": 0.25
}

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def load_gt():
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
            name = (obj.findtext("name") or "").strip().lower()

            if name not in ("fire", "smoke"):
                raise ValueError(f"Unknown class: {name}")

            box = obj.find("bndbox")

            gt[image.name][name].append([
                float(box.findtext("xmin")),
                float(box.findtext("ymin")),
                float(box.findtext("xmax")),
                float(box.findtext("ymax"))
            ])

    return gt


def load_raw():
    data = defaultdict(lambda: defaultdict(list))

    with RAW_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        for row in csv.DictReader(f):
            data[row["image"]][row["class_name"]].append({
                "bbox": json.loads(row["bbox"]),
                "confidence": float(row["confidence"])
            })

    return data


def analyze(image_name, class_name, gt_box, raw):
    candidates = raw[image_name][class_name]

    opposite = (
        "smoke" if class_name == "fire" else "fire"
    )

    wrong_candidates = raw[image_name][opposite]

    scored = [
        (iou(p["bbox"], gt_box), p["confidence"])
        for p in candidates
    ]

    wrong_scored = [
        (iou(p["bbox"], gt_box), p["confidence"])
        for p in wrong_candidates
    ]

    best_any_iou = max(
        (x[0] for x in scored),
        default=0.0
    )

    overlapping = [
        confidence
        for score, confidence in scored
        if score >= 0.50
    ]

    best_overlap_conf = max(overlapping, default=None)

    eligible = [
        score
        for score, confidence in scored
        if confidence >= THRESHOLDS[class_name]
    ]

    best_eligible_iou = max(eligible, default=0.0)

    best_wrong_iou = max(
        (x[0] for x in wrong_scored),
        default=0.0
    )

    if best_eligible_iou >= 0.50:
        category = "localized_at_production_threshold"
    elif best_any_iou >= 0.50:
        category = "localized_below_threshold"
    elif best_any_iou > 0:
        category = "partial_localization"
    else:
        category = "no_overlap"

    return {
        "image": image_name,
        "class": class_name,
        "best_raw_iou": round(best_any_iou, 6),
        "best_confidence_at_iou_050": (
            round(best_overlap_conf, 6)
            if best_overlap_conf is not None else None
        ),
        "best_iou_at_production_threshold": round(
            best_eligible_iou, 6
        ),
        "best_opposite_class_iou": round(
            best_wrong_iou, 6
        ),
        "category": category
    }


def main():
    gt = load_gt()
    raw = load_raw()

    rows = []

    for image_name, classes in gt.items():
        for class_name, boxes in classes.items():
            for index, box in enumerate(boxes, start=1):
                row = analyze(
                    image_name,
                    class_name,
                    box,
                    raw
                )
                row["gt_index"] = index
                rows.append(row)

    output_file = RUN_DIR / "gt_confidence_audit.csv"

    with output_file.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    for class_name in ("fire", "smoke"):
        subset = [
            r for r in rows
            if r["class"] == class_name
        ]

        counts = Counter(r["category"] for r in subset)

        print(f"\n===== {class_name.upper()} =====")
        print(f"Ground Truth: {len(subset)}")
        print(f"Production confidence: {THRESHOLDS[class_name]}")

        for category in (
            "localized_at_production_threshold",
            "localized_below_threshold",
            "partial_localization",
            "no_overlap"
        ):
            print(f"{category}: {counts[category]}")

        opposite = sum(
            r["best_opposite_class_iou"] >= 0.50
            for r in subset
        )

        print(f"Opposite-class overlap: {opposite}")

        print("\nExamples of localized objects below threshold:")

        missed = [
            r for r in subset
            if r["category"] == "localized_below_threshold"
        ]

        for r in sorted(
            missed,
            key=lambda x: x["best_confidence_at_iou_050"] or 0,
            reverse=True
        )[:10]:
            print(
                f'{r["image"]} | GT#{r["gt_index"]} | '
                f'IoU={r["best_raw_iou"]:.3f} | '
                f'Confidence={r["best_confidence_at_iou_050"]}'
            )

    print("\nAudit saved:")
    print(output_file.resolve())


if __name__ == "__main__":
    main()
