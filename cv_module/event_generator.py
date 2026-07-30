from datetime import datetime


def create_event(
        event_type,
        person_id,
        confidence,
        duration,
        camera="Lab1"
):

    return {

        "event": event_type,

        "person_id": int(person_id),

        "confidence": float(round(confidence, 2)),

        "duration": float(round(duration, 2)),

        "camera": camera,

        "timestamp": datetime.now().isoformat()

    }


def create_image_event(
        event_type,
        confidence,
        image_name,
        camera="Image Upload"
):

    return {

        "event": event_type,

        "image": image_name,

        "confidence": float(round(confidence, 2)),

        "camera": camera,

        "timestamp": datetime.now().isoformat()

    }