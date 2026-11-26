import csv
import json
import cv2

from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

RUN_DIR = ROOT / "runs" / "external_raw_diagnostic_20261126_064117"

AUDIT_FILE = RUN_DIR / "gt_confidence_audit.csv"
RAW_FILE = RUN_DIR / "raw_candidates.csv"

IMAGE_DIR = ROOT / "tests" / "external_test_100" / "images"
XML_DIR = ROOT / "tests" / "external_test_100" / "annotations"

CATEGORIES = [
    "localized_below_threshold",
    "partial_localization",
    "no_overlap"
]

OUTPUT = RUN_DIR / "visual_error_review"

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


def read_csv(path):
    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def draw_box(image, box, color, label, thickness=2):
    h, w = image.shape[:2]

    x1 = max(0, min(w-1, round(box[0])))
    y1 = max(0, min(h-1, round(box[1])))
    x2 = max(0, min(w-1, round(box[2])))
    y2 = max(0, min(h-1, round(box[3])))

    cv2.rectangle(
        image, (x1, y1), (x2, y2), color, thickness
    )

    cv2.putText(
        image,
        label,
        (x1, max(20, y1-7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


def main():
    audit = read_csv(AUDIT_FILE)
    raw_rows = read_csv(RAW_FILE)

    raw = defaultdict(lambda: defaultdict(list))

    for row in raw_rows:
        raw[row["image"]][row["class_name"]].append({
            "bbox": json.loads(row["bbox"]),
            "confidence": float(row["confidence"])
        })

    selected = []

    for class_name in ("fire", "smoke"):
        for category in CATEGORIES:
            candidates = [
                r for r in audit
                if r["class"] == class_name
                and r["category"] == category
            ]

            if category == "localized_below_threshold":
                candidates.sort(
                    key=lambda r: float(
                        r["best_confidence_at_iou_050"] or 0
                    ),
                    reverse=True
                )

            elif category == "partial_localization":
                candidates.sort(
                    key=lambda r: float(r["best_raw_iou"]),
                    reverse=True
                )

            else:
                candidates.sort(key=lambda r: r["image"])

            selected.extend(candidates[:2])

    OUTPUT.mkdir(parents=True, exist_ok=True)

    manifest = []

    for number, row in enumerate(selected, start=1):
        image_name = row["image"]
        class_name = row["class"]

        image_path = IMAGE_DIR / image_name
        image = cv2.imread(str(image_path))

        if image is None:
            print("WARNING: Cannot read:", image_name)
            continue

        target_index = int(row["gt_index"]) - 1

        # Load all Ground Truth boxes for this image.
        import xml.etree.ElementTree as ET

        xml_path = XML_DIR / f"{Path(image_name).stem}.xml"
        xml_root = ET.parse(xml_path).getroot()

        target_box = None

        for obj in xml_root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            b = obj.find("bndbox")

            box = [
                float(b.findtext("xmin")),
                float(b.findtext("ymin")),
                float(b.findtext("xmax")),
                float(b.findtext("ymax"))
            ]

            if name == class_name:
                if target_index == 0:
                    target_box = box
                target_index -= 1

            # Draw other Ground Truth boxes lightly.
            if box != target_box:
                draw_box(
                    image, box, (180, 180, 180),
                    f"GT {name}", 1
                )

        if target_box is None:
            print("WARNING: Target box missing:", image_name)
            continue

        same = raw[image_name][class_name]
        opposite_class = (
            "smoke" if class_name == "fire" else "fire"
        )
        opposite = raw[image_name][opposite_class]

        best_same = max(
            same,
            key=lambda p: iou(p["bbox"], target_box),
            default=None
        )

        best_opposite = max(
            opposite,
            key=lambda p: iou(p["bbox"], target_box),
            default=None
        )

        draw_box(
            image,
            target_box,
            (0, 255, 0),
            f"GT {class_name.upper()}",
            3
        )

        same_iou = 0.0

        if best_same:
            same_iou = iou(best_same["bbox"], target_box)

            draw_box(
                image,
                best_same["bbox"],
                (0, 0, 255),
                f"MODEL {class_name} {best_same['confidence']:.3f}",
                2
            )

        opposite_iou = 0.0

        if best_opposite:
            opposite_iou = iou(
                best_opposite["bbox"], target_box
            )

            draw_box(
                image,
                best_opposite["bbox"],
                (255, 0, 0),
                f"MODEL {opposite_class} "
                f"{best_opposite['confidence']:.3f}",
                2
            )

        heading = (
            f"{class_name.upper()} | {row['category']} | "
            f"GT IoU={same_iou:.3f}"
        )

        cv2.putText(
            image,
            heading,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        filename = f"{number:02d}_{class_name}_{row['category']}.jpg"

        destination = OUTPUT / filename

        cv2.imwrite(
            str(destination),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        manifest.append({
            "review_image": filename,
            "source_image": image_name,
            "class": class_name,
            "category": row["category"],
            "ground_truth_iou": same_iou,
            "opposite_class_iou": opposite_iou,
            "best_same_confidence": (
                best_same["confidence"] if best_same else None
            )
        })

        print("Created:", filename)

    with (OUTPUT / "manifest.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(manifest[0].keys())
        )
        writer.writeheader()
        writer.writerows(manifest)

    print("\nVisual review completed.")
    print("Images:", len(manifest))
    print("Folder:", OUTPUT.resolve())


if __name__ == "__main__":
    main()
