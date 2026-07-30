from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
CONFIDENCE_THRESHOLD = 0.5

CAMERA_ID = 0
