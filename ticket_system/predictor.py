"""Inference using saved two-model artifacts."""
import joblib
import torch

from . import config
from .model import TicketClassifier
from .preprocessing import clean_text


def route_ticket(topic_group, category_confidence_pct):
    """Return (department, status) based on confidence threshold (0-100)."""
    threshold_pct = getattr(config, "CONFIDENCE_THRESHOLD", 0.60) * 100
    if category_confidence_pct < threshold_pct:
        return "Manual Review", "Pending Review"

    dept_map = getattr(config, "DEPARTMENT_MAP", {})
    return dept_map.get(topic_group, "General Helpdesk"), "Open"


def _load_model(weights_path, num_classes, input_size):
    """Load a PyTorch classifier in eval mode."""
    model = TicketClassifier(input_size, num_classes)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


class Predictor:
    """Loads saved artifacts once and classifies ticket text."""

    def __init__(self):
        required = {
            "vectorizer": config.VECTORIZER_PATH,
            "sub_encoder": config.SUB_ENCODER_PATH,
            "reason_encoder": config.REASON_ENCODER_PATH,
            "topic_map": config.TOPIC_MAP_PATH,
            "priority_map": config.PRIORITY_MAP_PATH,
            "sub_model": config.SUB_MODEL_PATH,
            "reason_model": config.REASON_MODEL_PATH,
        }

        missing = [name for name, path in required.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing artifacts in {config.ARTIFACT_DIR}: {', '.join(missing)}. "
                "Run: python main.py train"
            )

        # Explicit attributes fix the VS Code/Pylance red underline
        self.vectorizer = joblib.load(config.VECTORIZER_PATH)
        self.sub_encoder = joblib.load(config.SUB_ENCODER_PATH)
        self.reason_encoder = joblib.load(config.REASON_ENCODER_PATH)
        self.topic_map = joblib.load(config.TOPIC_MAP_PATH)
        self.priority_map = joblib.load(config.PRIORITY_MAP_PATH)

        input_size = len(self.vectorizer.get_feature_names_out())
        self.sub_model = _load_model(
            config.SUB_MODEL_PATH, len(self.sub_encoder.classes_), input_size
        )
        self.reason_model = _load_model(
            config.REASON_MODEL_PATH, len(self.reason_encoder.classes_), input_size
        )

    def _classify(self, model, encoder, tensor):
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]

        idx = int(probs.argmax().item())
        label = str(encoder.inverse_transform([idx])[0])
        conf_pct = round(float(probs[idx].item()) * 100, 2)
        return label, conf_pct

    def predict(self, raw_text):
        """Return classification + routing dict for a single ticket."""
        cleaned = clean_text(raw_text)
        vec = self.vectorizer.transform([cleaned]).toarray()
        tensor = torch.from_numpy(vec).float()

        subcategory, cat_conf = self._classify(self.sub_model, self.sub_encoder, tensor)
        priority_reason, prio_conf = self._classify(self.reason_model, self.reason_encoder, tensor)

        topic_group = self.topic_map.get(subcategory, "Miscellaneous")
        priority = self.priority_map.get(priority_reason, "Medium")
        department, status = route_ticket(topic_group, cat_conf)

        return {
            "ticket": raw_text,
            "topic_group": topic_group,
            "subcategory": subcategory,
            "category_confidence": cat_conf,
            "priority": priority,
            "priority_reason": priority_reason,
            "priority_confidence": prio_conf,
            "department": department,
            "status": status,
        }