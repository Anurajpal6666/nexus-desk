"""Simple central settings for NEXUS Desk."""
import os
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

# Saved model & encoder files (created by `python main.py train`)
TOPIC_MODEL_PATH = ARTIFACT_DIR / "topic_model.pth"
PRIORITY_MODEL_PATH = ARTIFACT_DIR / "priority_model.pth"
REASON_MODEL_PATH = ARTIFACT_DIR / "reason_model.pth"
VECTORIZER_PATH = ARTIFACT_DIR / "tfidf_vectorizer.pkl"
TOPIC_ENCODER_PATH = ARTIFACT_DIR / "topic_encoder.pkl"
PRIORITY_ENCODER_PATH = ARTIFACT_DIR / "priority_encoder.pkl"
REASON_ENCODER_PATH = ARTIFACT_DIR / "reason_encoder.pkl"
MODEL_CONFIG_PATH = ARTIFACT_DIR / "model_config.pkl"
WEIGHTS_NP_PATH = ARTIFACT_DIR / "weights_np.npz"
MODEL_META_PATH = ARTIFACT_DIR / "model_meta.json"

# Database and dataset paths (use writable /tmp on Vercel serverless)
_default_db = Path("/tmp/support.db") if os.getenv("VERCEL") else BASE_DIR / "support.db"
DB_PATH = Path(os.getenv("SQLITE_DB_PATH", _default_db))
DEFAULT_CSV = Path(os.getenv("TICKETS_CSV_PATH", BASE_DIR / "all_tickets_ml_balanced_52837.csv"))

# CSV column names
TEXT_COL = "Document"
TOPIC_COL = "Topic_group"
PRIORITY_COL = "Priority"
REASON_COL = "Priority_Reason"
TARGET_COLS = [TOPIC_COL, PRIORITY_COL, REASON_COL]

# Model & training settings
SEED = 42
MAX_FEATURES = 6000
HIDDEN_1 = 512
HIDDEN_2 = 128
DROPOUT_1 = 0.3
DROPOUT_2 = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 256
EPOCHS = 10

# Routing settings (0-100 confidence scale)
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
