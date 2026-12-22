"""Inference using saved three-model artifacts (PyTorch locally, NumPy on Vercel)."""
import joblib
import numpy as np

from . import config
from .preprocessing import clean_text

try:
    import torch
    from .model import TicketClassifier
    HAS_TORCH = True
except ImportError:
    torch = None
    TicketClassifier = None
    HAS_TORCH = False


def route_ticket(topic_group, category_confidence_pct):
    """Return (department, status) based on confidence threshold (0-100)."""
    threshold = float(config.CONFIDENCE_THRESHOLD)
    if category_confidence_pct < threshold:
        return "Manual Review", "Pending Review"
    return config.DEPARTMENT_MAP.get(topic_group, "General Helpdesk"), "Open"


def _softmax_np(logits):
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class _NumpyMLP:
    """Exact 3-layer MLP forward pass in NumPy (zero PyTorch dependency at runtime)."""

    def __init__(self, npz_data, prefix):
        self.w0 = npz_data[f"{prefix}_network.0.weight"].astype(np.float32)
        self.b0 = npz_data[f"{prefix}_network.0.bias"].astype(np.float32)
        self.w3 = npz_data[f"{prefix}_network.3.weight"].astype(np.float32)
        self.b3 = npz_data[f"{prefix}_network.3.bias"].astype(np.float32)
        self.w6 = npz_data[f"{prefix}_network.6.weight"].astype(np.float32)
        self.b6 = npz_data[f"{prefix}_network.6.bias"].astype(np.float32)

    def predict_probs(self, vec_1d):
        h1 = np.maximum(0.0, vec_1d @ self.w0.T + self.b0)
        h2 = np.maximum(0.0, h1 @ self.w3.T + self.b3)
        logits = h2 @ self.w6.T + self.b6
        return _softmax_np(logits)


def _load_torch_model(weights_path, num_classes, input_dim):
    model = TicketClassifier(input_dim, num_classes)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


class Predictor:
    """Loads saved 3-model artifacts once and classifies ticket text."""

    def __init__(self, force_numpy=False):
        self.model_config = joblib.load(config.MODEL_CONFIG_PATH)
        self.vectorizer = joblib.load(config.VECTORIZER_PATH)
        self.topic_encoder = joblib.load(config.TOPIC_ENCODER_PATH)
        self.priority_encoder = joblib.load(config.PRIORITY_ENCODER_PATH)
        self.reason_encoder = joblib.load(config.REASON_ENCODER_PATH)

        use_torch = (
            HAS_TORCH
            and not force_numpy
            and config.TOPIC_MODEL_PATH.exists()
            and config.PRIORITY_MODEL_PATH.exists()
            and config.REASON_MODEL_PATH.exists()
        )

        if use_torch:
            self.backend = "pytorch"
            input_dim = int(self.model_config["input_dim"])
            self.topic_model = _load_torch_model(
                config.TOPIC_MODEL_PATH, len(self.topic_encoder.classes_), input_dim
            )
            self.priority_model = _load_torch_model(
                config.PRIORITY_MODEL_PATH, len(self.priority_encoder.classes_), input_dim
            )
            self.reason_model = _load_torch_model(
                config.REASON_MODEL_PATH, len(self.reason_encoder.classes_), input_dim
            )
        elif config.WEIGHTS_NP_PATH.exists():
            self.backend = "numpy"
            npz = np.load(config.WEIGHTS_NP_PATH)
            self.topic_model = _NumpyMLP(npz, "topic")
            self.priority_model = _NumpyMLP(npz, "priority")
            self.reason_model = _NumpyMLP(npz, "reason")
        else:
            raise FileNotFoundError(
                f"No model weights found in {config.ARTIFACT_DIR}. Run: python main.py train"
            )

    def _classify(self, model, encoder, vec_2d):
        if self.backend == "pytorch":
            tensor = torch.from_numpy(vec_2d).float()
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0].numpy()
        else:
            probs = model.predict_probs(vec_2d[0])

        idx = int(np.argmax(probs))
        label = str(encoder.inverse_transform([idx])[0])
        conf_pct = round(float(probs[idx]) * 100, 2)
        return label, conf_pct

    def predict(self, raw_text):
        """Return classification + routing dict for a single ticket."""
        cleaned = clean_text(raw_text)
        vec = self.vectorizer.transform([cleaned]).toarray().astype(np.float32)

        topic_group, topic_conf = self._classify(self.topic_model, self.topic_encoder, vec)
        priority, prio_conf = self._classify(self.priority_model, self.priority_encoder, vec)
        priority_reason, reason_conf = self._classify(self.reason_model, self.reason_encoder, vec)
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
