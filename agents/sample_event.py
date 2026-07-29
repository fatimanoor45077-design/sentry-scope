from event_schema import SafetyEvent
from supervisor import supervisor


event = SafetyEvent(

    event_type="Fire",

    confidence=0.94,

    location="Electronics Lab",

    timestamp="2026-07-29 11:20",

    camera_id="CAM-01"

)

supervisor(event)