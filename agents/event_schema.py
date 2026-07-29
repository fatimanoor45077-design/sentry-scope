"""
Event Schema

Defines the structure of a safety event
received from the Computer Vision module.
"""

from dataclasses import dataclass


@dataclass
class SafetyEvent:

    event_type: str

    confidence: float

    location: str

    timestamp: str

    camera_id: str