"""
Supervisor Agent

Receives an event from the CV module and
decides whether it should be processed.
"""

from agents.event_schema import SafetyEvent


def supervisor(event: SafetyEvent):

    print("\n========== SUPERVISOR ==========\n")

    print(f"Event      : {event.event_type}")
    print(f"Confidence : {event.confidence}")
    print(f"Location   : {event.location}")
    print(f"Camera     : {event.camera_id}")

    # Ignore low-confidence detections
    if event.confidence < 0.70:

        print("\nDecision : Ignore Event")

        return False

    print("\nDecision : Process Event")

    return True