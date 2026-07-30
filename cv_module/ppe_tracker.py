"""Create PPE alert JSON from a video file or webcam stream.

Examples:
    python -m cv_module.ppe_tracker --source video.mp4 --show
    python -m cv_module.ppe_tracker --source 0 --show
    python -m cv_module.ppe_tracker --source "rtsp://stream.strba.sk:1935/strba/VYHLAD_JAZERO.stream" --show
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

from cv_module.config import CONFIDENCE_THRESHOLD, MODEL_PATH
from cv_module.event_generator import create_event
from cv_module.violation_logic import (
    check_violation,
    clear_missing_violations,
    is_violation,
    reset_violations,
    set_violation_time,
)


def parse_source(source):
    """Treat numeric sources as webcam IDs; all other values are file paths."""
    return int(source) if source.isdigit() else source


def person_for_violation(violation_box, persons):
    """Return the tracked person ID whose box contains/nearest the PPE box."""
    vx1, vy1, vx2, vy2 = violation_box
    center_x, center_y = (vx1 + vx2) / 2, (vy1 + vy2) / 2

    for person_id, person_box in persons.items():
        px1, py1, px2, py2 = person_box
        if px1 <= center_x <= px2 and py1 <= center_y <= py2:
            return person_id

    if not persons:
        return None

    return min(
        persons,
        key=lambda person_id: (
            ((persons[person_id][0] + persons[person_id][2]) / 2 - center_x) ** 2
            + ((persons[person_id][1] + persons[person_id][3]) / 2 - center_y) ** 2
        ),
    )


def save_events(events, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(events, indent=2), encoding="utf-8")


def process_source(source, output_path, min_duration=0, show=False):
    """Track people in a video/webcam source and write alerts to JSON."""
    model = YOLO(MODEL_PATH)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    camera = "Webcam" if isinstance(source, int) else Path(source).name
    events = []
    set_violation_time(min_duration)
    reset_violations()
    save_events(events, output_path)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            result = model.track(
                frame,
                persist=True,
                conf=CONFIDENCE_THRESHOLD,
                verbose=False,
            )[0]

            persons = {}
            violations = []
            if result.boxes is not None and result.boxes.id is not None:
                for box, class_id, confidence, tracker_id in zip(
                    result.boxes.xyxy.cpu().tolist(),
                    result.boxes.cls.cpu().tolist(),
                    result.boxes.conf.cpu().tolist(),
                    result.boxes.id.int().cpu().tolist(),
                ):
                    label = model.names[int(class_id)]
                    if label == "Person":
                        persons[int(tracker_id)] = tuple(box)
                    elif is_violation(label):
                        violations.append((label, float(confidence), tuple(box)))

            active_keys = set()
            for label, confidence, violation_box in violations:
                person_id = person_for_violation(violation_box, persons)
                if person_id is None:
                    continue

                active_keys.add((person_id, label))
                should_alert, duration = check_violation(person_id, label)
                if should_alert:
                    event = create_event(
                        event_type=label,
                        person_id=person_id,
                        confidence=confidence,
                        duration=duration,
                        camera=camera,
                    )
                    event["source_type"] = "webcam" if isinstance(source, int) else "video"
                    events.append(event)
                    save_events(events, output_path)
                    print("\nALERT GENERATED")
                    print(event)

            clear_missing_violations(active_keys)

            if show:
                cv2.imshow("SentryScope PPE Tracker", result.plot())
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()

    return events


def main():
    parser = argparse.ArgumentParser(description="Generate PPE alerts from video or webcam.")
    parser.add_argument("--source", required=True, help="Video path or webcam ID, e.g. 0")
    parser.add_argument("--output", default="alerts/events.json", help="Alert JSON output path")
    parser.add_argument("--min-duration", type=float, default=0, help="Seconds before an alert is created")
    parser.add_argument("--show", action="store_true", help="Show annotated frames; press q to quit")
    args = parser.parse_args()

    events = process_source(
        parse_source(args.source), args.output, args.min_duration, args.show
    )
    print(f"\nSaved {len(events)} alert(s) to {args.output}")


if __name__ == "__main__":
    main()
