"""

Example:
    python -m cv_module.test_image --image test.jpg --show
"""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from cv_module.config import CONFIDENCE_THRESHOLD, MODEL_PATH
from cv_module.event_generator import create_image_event
from cv_module.violation_logic import is_violation


def find_person_id(violation_box, persons):
    """Assign a PPE box to the person that contains its centre."""
    vx1, vy1, vx2, vy2 = violation_box
    center_x, center_y = (vx1 + vx2) / 2, (vy1 + vy2) / 2

    for person_id, person in enumerate(persons, start=1):
        px1, py1, px2, py2 = person["box"]
        if px1 <= center_x <= px2 and py1 <= center_y <= py2:
            return person_id

    if not persons:
        return None

    return min(
        range(1, len(persons) + 1),
        key=lambda person_id: (
            ((persons[person_id - 1]["box"][0] + persons[person_id - 1]["box"][2]) / 2 - center_x) ** 2
            + ((persons[person_id - 1]["box"][1] + persons[person_id - 1]["box"][3]) / 2 - center_y) ** 2
        ),
    )


def save_events(events, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(events, indent=2), encoding="utf-8")


def process_image(image_path, output_path="alerts/events.json", confidence=CONFIDENCE_THRESHOLD, show=False):
    """Return and save one alert per violating person in an image."""
    model = YOLO(MODEL_PATH)
    result = model(image_path, conf=confidence, verbose=False)[0]
    persons = []
    detected_violations = []

    for box in result.boxes:
        label = model.names[int(box.cls[0])]
        score = float(box.conf[0])
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0])
        print(f"{label}: {score:.2f}")

        if label == "Person":
            persons.append({"box": (x1, y1, x2, y2)})
        elif is_violation(label):
            detected_violations.append(
                {"type": label, "confidence": round(score, 2), "box": (x1, y1, x2, y2)}
            )

    # Static-image IDs are ordered left-to-right; video/webcam uses tracker IDs.
    persons.sort(key=lambda person: (person["box"][0] + person["box"][2]) / 2)
    by_person = {person_id: [] for person_id in range(1, len(persons) + 1)}
    for violation in detected_violations:
        person_id = find_person_id(violation["box"], persons)
        if person_id is not None:
            by_person[person_id].append(
                {"type": violation["type"], "confidence": violation["confidence"]}
            )

    events = []
    for person_id, violations in by_person.items():
        if not violations:
            continue
        event = create_image_event(
            event_type="PPE violation",
            confidence=max(item["confidence"] for item in violations),
            image_name=Path(image_path).name,
        )
        event["person_id"] = person_id
        event["source_type"] = "image"
        event["violations"] = violations
        events.append(event)

    save_events(events, output_path)
    print(f"\nSaved {len(events)} alert(s) to {output_path}")

    if show:
        cv2.imshow("PPE Detection", result.plot())
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return events


def main():
    parser = argparse.ArgumentParser(description="Generate PPE alerts from an image.")
    parser.add_argument("--image", default="test.jpg", help="Image path")
    parser.add_argument("--output", default="alerts/events.json", help="Alert JSON output path")
    parser.add_argument("--show", action="store_true", help="Display the annotated image")
    args = parser.parse_args()
    process_image(args.image, args.output, show=args.show)


if __name__ == "__main__":
    main()
