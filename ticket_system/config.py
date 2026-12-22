"""Central settings for NEXUS Desk (paths, ML params, and routing)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# Helper to build artifact paths cleanly
_art = lambda name: ARTIFACT_DIR / name

PATHS = {
    "sub_model": _art("sub_model.pth"),
    "reason_model": _art("reason_model.pth"),
    "vectorizer": _art("vectorizer.pkl"),
    "sub_encoder": _art("sub_encoder.pkl"),
    "reason_encoder": _art("reason_encoder.pkl"),
    "topic_map": _art("topic_map.pkl"),
    "priority_map": _art("priority_map.pkl"),
}

# Keep direct names so existing imports keep working
SUB_MODEL_PATH = PATHS["sub_model"]
REASON_MODEL_PATH = PATHS["reason_model"]
VECTORIZER_PATH = PATHS["vectorizer"]
SUB_ENCODER_PATH = PATHS["sub_encoder"]
REASON_ENCODER_PATH = PATHS["reason_encoder"]
TOPIC_MAP_PATH = PATHS["topic_map"]
PRIORITY_MAP_PATH = PATHS["priority_map"]

DB_PATH = Path(os.getenv("SQLITE_DB_PATH", BASE_DIR / "support.db"))
DEFAULT_CSV = Path(os.getenv("TICKETS_CSV_PATH", BASE_DIR / "all_tickets_ml_balanced_52837-v2.csv"))

# Dataset columns
TEXT_COL = "Document"
TOPIC_COL = "Topic_group"
SUBCAT_COL = "Subcategory"
PRIORITY_COL = "Priority"
REASON_COL = "Priority_Reason"
TARGET_COLS = [TOPIC_COL, SUBCAT_COL, PRIORITY_COL, REASON_COL]

# Training & model settings
SEED = 42
HIDDEN_SIZE = 128
DROPOUT = 0.3
MAX_FEATURES = 7000
LEARNING_RATE = 0.001
BATCH_SIZE = 64
SUB_EPOCHS = 7
REASON_EPOCHS = 10

# Routing (0-100 scale to match category_confidence in predictor.py)
CONFIDENCE_THRESHOLD = float(os.getenv("AI_CONFIDENCE_THRESHOLD", "60.0"))

DEPARTMENT_MAP = {
    "Hardware": "IT Hardware Support",
    "Access": "IT Access & Identity",
    "Administrative rights": "IT Admin Team",
    "HR Support": "Human Resources",
    "Storage": "IT Storage & Cloud",
    "Purchase": "Procurement Department",
    "Internal Project": "Project Operations",
    "Miscellaneous": "General Helpdesk",
}