"""Inference using saved three-model artifacts (PyTorch locally, pure NumPy+JSON on Vercel)."""
from collections import Counter
import json
import math
import re
import numpy as np

from . import config
from .preprocessing import clean_text

try:
    import joblib
    import torch
    from .model import TicketClassifier
    HAS_TORCH = True
except ImportError:
    joblib = None
    torch = None
    TicketClassifier = None
    HAS_TORCH = False

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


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


class _PureTfidf:
    """Exact replica of TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, norm='l2')."""

    def __init__(self, vocab, idf):
        self.vocab = vocab
        self.idf = np.asarray(idf, dtype=np.float32)
        self.dim = len(self.idf)

    def transform_1d(self, cleaned_text):
        tokens = _TOKEN_RE.findall(cleaned_text)
        terms = list(tokens)
        if len(tokens) >= 2:
            terms.extend(f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))

        counts = Counter(t for t in terms if t in self.vocab)
        vec = np.zeros(self.dim, dtype=np.float32)
        if not counts:
            return vec

        for term, tf in counts.items():
            idx = self.vocab[term]
            vec[idx] = (1.0 + math.log(tf)) * self.idf[idx]

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec


class _NumpyMLP:
    """Exact 3-layer MLP forward pass in NumPy (zero PyTorch/sklearn dependency)."""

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
        use_torch = (
            HAS_TORCH
            and not force_numpy
            and config.TOPIC_MODEL_PATH.exists()
            and config.PRIORITY_MODEL_PATH.exists()
            and config.REASON_MODEL_PATH.exists()
            and config.VECTORIZER_PATH.exists()
        )

        if use_torch:
            self.backend = "pytorch"
            self.model_config = joblib.load(config.MODEL_CONFIG_PATH)
            self.vectorizer = joblib.load(config.VECTORIZER_PATH)
            self.topic_classes = list(joblib.load(config.TOPIC_ENCODER_PATH).classes_)
            self.priority_classes = list(joblib.load(config.PRIORITY_ENCODER_PATH).classes_)
            self.reason_classes = list(joblib.load(config.REASON_ENCODER_PATH).classes_)

            input_dim = int(self.model_config["input_dim"])
            self.topic_model = _load_torch_model(
                config.TOPIC_MODEL_PATH, len(self.topic_classes), input_dim
            )
            self.priority_model = _load_torch_model(
                config.PRIORITY_MODEL_PATH, len(self.priority_classes), input_dim
            )
            self.reason_model = _load_torch_model(
                config.REASON_MODEL_PATH, len(self.reason_classes), input_dim
            )
        elif config.WEIGHTS_NP_PATH.exists() and config.MODEL_META_PATH.exists():
            self.backend = "numpy"
            with open(config.MODEL_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.vectorizer = _PureTfidf(meta["vocab"], meta["idf"])
            self.topic_classes = meta["topic_classes"]
            self.priority_classes = meta["priority_classes"]
            self.reason_classes = meta["reason_classes"]

            npz = np.load(config.WEIGHTS_NP_PATH)
            self.topic_model = _NumpyMLP(npz, "topic")
            self.priority_model = _NumpyMLP(npz, "priority")
            self.reason_model = _NumpyMLP(npz, "reason")
        else:
            raise FileNotFoundError(
                f"No model artifacts found in {config.ARTIFACT_DIR}. Run: python main.py train"
            )

    def _classify(self, model, classes, vec_1d):
        if self.backend == "pytorch":
            tensor = torch.from_numpy(vec_1d[None, :]).float()
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0].numpy()
        else:
            probs = model.predict_probs(vec_1d)

        idx = int(np.argmax(probs))
        label = str(classes[idx])
        conf_pct = round(float(probs[idx]) * 100, 2)
        return label, conf_pct

    def predict(self, raw_text):
        """Return classification + routing dict for a single ticket."""
        cleaned = clean_text(raw_text)
        if self.backend == "pytorch":
            vec_1d = self.vectorizer.transform([cleaned]).toarray()[0].astype(np.float32)
        else:
            vec_1d = self.vectorizer.transform_1d(cleaned)

        topic_group, topic_conf = self._classify(self.topic_model, self.topic_classes, vec_1d)
        priority, prio_conf = self._classify(self.priority_model, self.priority_classes, vec_1d)
        priority_reason, reason_conf = self._classify(self.reason_model, self.reason_classes, vec_1d)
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
