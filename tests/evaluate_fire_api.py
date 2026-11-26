import csv
import json
import math
import uuid
import time
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[1]

IMAGES_DIR = ROOT / "tests" / "validation" / "images"
ANNOTATIONS_DIR = ROOT / "tests" / "validation" / "annotations"

API_URL = "http://127.0.0.1:8000/api/v1/detect"
HEALTH_URL = "http://127.0.0.1:8000/api/v1/health"

IOU_THRESHOLD = 0.50
CONFIDENCE_THRESHOLD = 0.25


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_ground_truth(xml_path):
    root = ET.parse(xml_path).getroot()
    boxes = []

    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().lower()

        if label != "fire":
            continue

        node = obj.find("bndbox")
        if node is None:
            raise ValueError(f"Missing bounding box: {xml_path}")

        box = [
            float(node.findtext("xmin")),
            float(node.findtext("ymin")),
            float(node.findtext("xmax")),
            float(node.findtext("ymax")),
        ]

        if not all(math.isfinite(v) for v in box):
            raise ValueError(f"Invalid coordinates: {xml_path}")

        boxes.append(box)

    return boxes


def send_image(image_path):
    boundary = "----FireGuardAI" + uuid.uuid4().hex

    image_bytes = image_path.read_bytes()

    parts = [
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; '
            f'filename="{image_path.name}"\r\n'
        ).encode(),
        b"Content-Type: image/jpeg\r\n\r\n",
        image_bytes,
        f"\r\n--{boundary}--\r\n".encode(),
    ]

    request_body = b"".join(parts)

    request = urllib.request.Request(
        API_URL,
        data=request_body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(request_body)),
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")

        return json.loads(response.read().decode("utf-8"))


def calculate_metrics(predictions, ground_truth):
    ordered = sorted(
        predictions,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    matched = {
        image: set()
        for image in ground_truth
    }

    outcomes = []
    tp = 0
    fp = 0

    for prediction in ordered:
        image_name = prediction["image"]
        gt_boxes = ground_truth[image_name]

        best_iou = 0.0
        best_index = None

        for index, gt_box in enumerate(gt_boxes):
            if index in matched[image_name]:
                continue

            score = calculate_iou(
                prediction["bbox_xyxy"],
                gt_box,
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

        prediction["best_iou"] = round(best_iou, 6)
        outcomes.append(prediction)

    total_gt = sum(len(boxes) for boxes in ground_truth.values())
    fn = total_gt - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_gt if total_gt else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    # 101-point interpolated AP over predictions returned by this API.
    cumulative_tp = 0
    cumulative_fp = 0
    recall_values = []
    precision_values = []

    for item in outcomes:
        if item["outcome"] == "TP":
            cumulative_tp += 1
        else:
            cumulative_fp += 1

        recall_values.append(cumulative_tp / total_gt if total_gt else 0)
        precision_values.append(
            cumulative_tp / (cumulative_tp + cumulative_fp)
        )

    ap50_observed = 0.0

    if total_gt:
        interpolated_precisions = []

        for step in range(101):
            recall_point = step / 100

            eligible = [
                p for r, p in zip(recall_values, precision_values)
                if r >= recall_point
            ]

            interpolated_precisions.append(
                max(eligible) if eligible else 0.0
            )

        ap50_observed = sum(interpolated_precisions) / 101

    return {
        "ground_truth_boxes": total_gt,
        "predictions": len(predictions),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "AP50_observed": ap50_observed,
        "iou_threshold": IOU_THRESHOLD,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    }, outcomes


def main():
    images = sorted(IMAGES_DIR.glob("*.jpg"))
    xml_files = sorted(ANNOTATIONS_DIR.glob("*.xml"))

    if len(images) != 100 or len(xml_files) != 100:
        raise SystemExit(
            f"Expected 100 images and XML files; "
            f"found {len(images)} images and {len(xml_files)} XML files."
        )

    xml_lookup = {path.stem: path for path in xml_files}

    if len(xml_lookup) != len(xml_files):
        raise SystemExit("Duplicate XML filenames detected.")

    print("Checking Backend health...")

    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=10) as response:
            health = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise SystemExit(
            f"Backend is unavailable. Start the API first. Details: {exc}"
        )

    if health.get("status") != "ready" or not health.get("model_ready"):
        raise SystemExit(f"Model is not ready: {health}")

    print("Backend READY")
    print("Model:", health.get("model"))
    print("Providers:", health.get("providers"))

    ground_truth = {}
    for image in images:
        xml_path = xml_lookup.get(image.stem)

        if xml_path is None:
            raise SystemExit(f"Missing annotation: {image.name}")

        ground_truth[image.name] = load_ground_truth(xml_path)

    total_gt = sum(len(boxes) for boxes in ground_truth.values())

    if total_gt != 122:
        raise SystemExit(
            f"Expected 122 Fire annotations; found {total_gt}"
        )

    predictions = []
    image_rows = []
    inference_times = []
    negative_image_predictions = 0
    smoke_predictions = 0

    print("\nStarting inference on 100 images...")

    start_time = time.perf_counter()

    for index, image_path in enumerate(images, start=1):
        response = send_image(image_path)

        detections = response.get("detections", [])
        fire_count = 0
        smoke_count = 0

        for detection in detections:
            class_name = str(
                detection.get("class_name", "")
            ).strip().lower()

            if class_name == "smoke":
                smoke_count += 1
                smoke_predictions += 1
                continue

            if class_name != "fire":
                continue

            bbox = detection.get("bbox_xyxy")
            confidence = float(detection.get("confidence", 0))

            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or not all(math.isfinite(float(v)) for v in bbox)
                or not math.isfinite(confidence)
            ):
                raise ValueError(
                    f"Invalid detection returned for {image_path.name}"
                )

            predictions.append({
                "image": image_path.name,
                "confidence": confidence,
                "bbox_xyxy": [float(v) for v in bbox],
            })

            fire_count += 1

        if not ground_truth[image_path.name] and fire_count:
            negative_image_predictions += fire_count

        inference_ms = float(response["inference_time_ms"])
        inference_times.append(inference_ms)

        image_rows.append({
            "image": image_path.name,
            "ground_truth_fire": len(ground_truth[image_path.name]),
            "predicted_fire": fire_count,
            "predicted_smoke": smoke_count,
            "inference_time_ms": inference_ms,
            "request_id": response.get("request_id", ""),
        })

        if index % 10 == 0 or index == len(images):
            print(f"Processed {index}/100 images")

    elapsed = time.perf_counter() - start_time

    metrics, evaluated_predictions = calculate_metrics(
        predictions,
        ground_truth,
    )

    negative_images = sum(
        1 for boxes in ground_truth.values() if not boxes
    )

    metrics.update({
        "dataset_images": len(images),
        "images_with_fire": len(images) - negative_images,
        "negative_images": negative_images,
        "negative_image_fire_predictions": negative_image_predictions,
        "smoke_predictions_ignored": smoke_predictions,
        "mean_inference_time_ms": (
            sum(inference_times) / len(inference_times)
            if inference_times else 0
        ),
        "total_evaluation_wall_time_seconds": elapsed,
        "evaluation_scope": "fire_only",
        "ap_note": (
            "AP50_observed is calculated only from predictions returned "
            "by the API at its current confidence filtering. "
            "It is not full standard mAP50."
        ),
    })

    output_dir = (
        ROOT / "runs" /
        f"validation_fire_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    with (output_dir / "metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    with (output_dir / "per_image.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(image_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(image_rows)

    prediction_fields = [
        "image",
        "confidence",
        "bbox_xyxy",
        "best_iou",
        "outcome",
    ]

    with (output_dir / "predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=prediction_fields,
        )
        writer.writeheader()

        for item in evaluated_predictions:
            row = dict(item)
            row["bbox_xyxy"] = json.dumps(row["bbox_xyxy"])
            writer.writerow({
                field: row.get(field, "")
                for field in prediction_fields
            })

    print("\n===== FIREGUARDAI EVALUATION =====")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nResults saved to:")
    print(output_dir)


if __name__ == "__main__":
    main()
