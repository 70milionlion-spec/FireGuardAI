import sys
import csv
import math
import cv2
import numpy as np
import onnxruntime as ort
import xml.etree.ElementTree as ET

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))

from inference import CLASS_NAMES, preprocess_image, restore_coordinates

MODEL = ROOT / "models/fireguardai_yolo26n.onnx"
IMAGE_DIR = ROOT / "tests/validation/images"
XML_DIR = ROOT / "tests/validation/annotations"
RUN = ROOT / "runs/validation_fire_eval_20261126_045148"

AUDIT = RUN / "fire_vs_smoke_confusion_audit.csv"
FLOOR = 0.05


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


with AUDIT.open(encoding="utf-8-sig", newline="") as f:
    audit_rows = list(csv.DictReader(f))

targets = [
    row for row in audit_rows
    if float(row["best_smoke_iou"]) >= 0.50
]

if len(targets) != 15:
    raise SystemExit(f"Expected 15 Smoke-overlap cases, found {len(targets)}")

session = ort.InferenceSession(
    str(MODEL),
    providers=["CPUExecutionProvider"]
)

input_meta = session.get_inputs()[0]
output_meta = session.get_outputs()[0]

panels = []

for index, item in enumerate(targets, start=1):
    name = item["image"]
    gt_index = int(item["gt_index"])

    image_path = IMAGE_DIR / name
    xml_path = XML_DIR / (Path(name).stem + ".xml")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    root = ET.parse(xml_path).getroot()

    gt_objects = [
        obj for obj in root.findall("object")
        if (obj.findtext("name") or "").strip().lower() == "fire"
    ]

    if gt_index > len(gt_objects):
        raise ValueError(f"Invalid GT index: {name}")

    node = gt_objects[gt_index - 1].find("bndbox")

    target_gt = [
        float(node.findtext("xmin")),
        float(node.findtext("ymin")),
        float(node.findtext("xmax")),
        float(node.findtext("ymax"))
    ]

    height, width = image.shape[:2]
    tensor, transform = preprocess_image(image)

    output = session.run(
        [output_meta.name],
        {input_meta.name: tensor}
    )[0]

    candidates = {"fire": [], "smoke": []}

    for row in output[0]:
        if not np.isfinite(row).all():
            continue

        x1, y1, x2, y2, confidence, class_value = row
        class_id = int(round(float(class_value)))
        class_name = CLASS_NAMES.get(class_id)

        if class_name not in candidates:
            continue

        confidence = float(confidence)

        if confidence < FLOOR:
            continue

        bbox = restore_coordinates(
            [x1, y1, x2, y2],
            transform,
            width,
            height
        )

        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue

        candidates[class_name].append({
            "bbox": [float(v) for v in bbox],
            "confidence": confidence,
            "iou": iou(bbox, target_gt)
        })

    # Draw all Ground Truth boxes in green.
    for obj_index, obj in enumerate(gt_objects, start=1):
        box_node = obj.find("bndbox")
        box = [
            float(box_node.findtext("xmin")),
            float(box_node.findtext("ymin")),
            float(box_node.findtext("xmax")),
            float(box_node.findtext("ymax"))
        ]

        x1, y1, x2, y2 = map(round, box)
        color = (0, 255, 0) if obj_index == gt_index else (0, 150, 0)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

        if obj_index == gt_index:
            cv2.putText(
                image, f"TARGET FIRE GT#{gt_index}",
                (max(2, x1), max(20, y1-8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                color, 2, cv2.LINE_AA
            )

    descriptions = []

    for class_name, color in [
        ("fire", (0, 165, 255)),
        ("smoke", (255, 80, 0))
    ]:
        best = max(
            candidates[class_name],
            key=lambda p: p["iou"],
            default=None
        )

        if best is not None:
            x1, y1, x2, y2 = map(round, best["bbox"])

            cv2.rectangle(
                image, (x1, y1), (x2, y2), color, 3
            )

            label = (
                f'{class_name.upper()} '
                f'C={best["confidence"]:.2f} '
                f'IoU={best["iou"]:.2f}'
            )

            cv2.putText(
                image, label,
                (max(2, x1), min(height-8, y1+22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                color, 2, cv2.LINE_AA
            )

            descriptions.append(
                f'{class_name.upper()} '
                f'IoU={best["iou"]:.2f} '
                f'C={best["confidence"]:.2f}'
            )
        else:
            descriptions.append(f"{class_name.upper()} NONE")

    panel = np.full((390, 520, 3), 245, dtype=np.uint8)

    title = f"{index:02d} | {name} | GT#{gt_index}"

    cv2.putText(
        panel, title[:65], (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43,
        (20, 20, 20), 1, cv2.LINE_AA
    )

    subtitle = " | ".join(descriptions)

    cv2.putText(
        panel, subtitle, (8, 43),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44,
        (20, 20, 20), 1, cv2.LINE_AA
    )

    scale = min(504 / width, 335 / height)
    nw = max(1, int(width * scale))
    nh = max(1, int(height * scale))

    resized = cv2.resize(
        image, (nw, nh),
        interpolation=cv2.INTER_AREA
    )

    ox = (520 - nw) // 2
    oy = 50 + (335 - nh) // 2

    panel[oy:oy+nh, ox:ox+nw] = resized
    panels.append(panel)

columns = 3
rows = math.ceil(len(panels) / columns)

sheet = np.full(
    (rows*390, columns*520, 3),
    230,
    dtype=np.uint8
)

for i, panel in enumerate(panels):
    r, c = divmod(i, columns)
    sheet[
        r*390:(r+1)*390,
        c*520:(c+1)*520
    ] = panel

output = RUN / "fire_smoke_overlap_review.jpg"

if not cv2.imwrite(str(output), sheet):
    raise SystemExit("Failed to save review image.")

print("SMOKE OVERLAP REVIEW CREATED")
print("Cases:", len(panels))
print("Output:", output.resolve())
