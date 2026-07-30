import time


VIOLATION_CLASSES = {
    "NO-Hardhat",
    "NO-Gloves",
    "NO-Goggles",
    "NO-Mask",
    "NO-Safety Vest",
}

_violations = {}
_violation_time = 10.0


def is_violation(label):
    """Return whether a model label represents missing PPE."""
    return label in VIOLATION_CLASSES


def set_violation_time(seconds):
    """Set the continuous detection time required for video/webcam alerts."""
    global _violation_time
    _violation_time = float(seconds)


def check_violation(person_id, violation_type):
    """Return one alert when a person's violation lasts long enough.

    The result is ``(should_alert, duration)``. Normal PPE labels never create
    state or alerts, and a continuous violation is emitted only once.
    """
    if not is_violation(violation_type):
        return False, 0.0

    key = (int(person_id), violation_type)
    current_time = time.time()
    state = _violations.setdefault(key, {"started_at": current_time, "alerted": False})
    duration = current_time - state["started_at"]

    if duration >= _violation_time and not state["alerted"]:
        state["alerted"] = True
        return True, duration

    return False, duration


def clear_missing_violations(active_keys):
    """Reset a violation once it is no longer visible in the current frame."""
    active_keys = set(active_keys)
    for key in list(_violations):
        if key not in active_keys:
            del _violations[key]


def reset_violations():
    """Clear in-memory tracking state before processing a new source."""
    _violations.clear()
