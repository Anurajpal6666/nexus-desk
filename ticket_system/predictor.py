"""Inference using saved three-model artifacts (Topic, Priority, Reason)."""
import joblib
import torch

from . import config
from .model import TicketClassifier
from .preprocessing import clean_text


def route_ticket(topic_group, category_confidence_pct):
    """Return (department, status) based on confidence threshold (0-100)."""
    threshold = float(config.CONFIDENCE_THRESHOLD)
    if category_confidence_pct < threshold:
        return "Manual Review", "Pending Review"
    return config.DEPARTMENT_MAP.get(topic_group, "General Helpdesk"), "Open"


def _load_model(weights_path, num_classes, input_dim):
    """Load a trained PyTorch TicketClassifier in evaluation mode."""
    model = TicketClassifier(input_dim, num_classes)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


class Predictor:
    """Loads saved 3-model artifacts once and classifies ticket text."""

    def __init__(self):
        required = {
            "model_config": config.MODEL_CONFIG_PATH,
            "vectorizer": config.VECTORIZER_PATH,
            "topic_encoder": config.TOPIC_ENCODER_PATH,
            "priority_encoder": config.PRIORITY_ENCODER_PATH,
            "reason_encoder": config.REASON_ENCODER_PATH,
            "topic_model": config.TOPIC_MODEL_PATH,
            "priority_model": config.PRIORITY_MODEL_PATH,
            "reason_model": config.REASON_MODEL_PATH,
        }
        missing = [name for name, path in required.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing artifacts in {config.ARTIFACT_DIR}: {', '.join(missing)}. "
                "Run: python main.py train"
            )

        self.model_config = joblib.load(config.MODEL_CONFIG_PATH)
        self.vectorizer = joblib.load(config.VECTORIZER_PATH)
        self.topic_encoder = joblib.load(config.TOPIC_ENCODER_PATH)
        self.priority_encoder = joblib.load(config.PRIORITY_ENCODER_PATH)
        self.reason_encoder = joblib.load(config.REASON_ENCODER_PATH)

        input_dim = int(self.model_config["input_dim"])
        self.topic_model = _load_model(
            config.TOPIC_MODEL_PATH, len(self.topic_encoder.classes_), input_dim
        )
        self.priority_model = _load_model(
            config.PRIORITY_MODEL_PATH, len(self.priority_encoder.classes_), input_dim
        )
        self.reason_model = _load_model(
            config.REASON_MODEL_PATH, len(self.reason_encoder.classes_), input_dim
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

        topic_group, topic_conf = self._classify(self.topic_model, self.topic_encoder, tensor)
        priority, prio_conf = self._classify(self.priority_model, self.priority_encoder, tensor)
        priority_reason, reason_conf = self._classify(self.reason_model, self.reason_encoder, tensor)
        department, status = route_ticket(topic_group, topic_conf)

        return {
            "ticket": raw_text,
            "topic_group": topic_group,
            "category_confidence": topic_conf,
            "priority": priority,
            "priority_confidence": prio_conf,
            "priority_reason": priority_reason,
            "reason_confidence": reason_conf,
            "department": department,
            "status": status,
        }
