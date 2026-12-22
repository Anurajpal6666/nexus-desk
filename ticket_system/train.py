"""
Beginner-friendly training script for NEXUS Desk.

What this script does (in 7 simple steps):
  1. Loads the CSV file and cleans each ticket's text.
  2. Turns text labels into numbers (0, 1, 2, ...).
  3. Splits the data into Train (80%), Validation (10%), and Test (10%).
  4. Converts text into TF-IDF numbers (fit ONLY on Train to prevent leakage).
  5. Trains 3 PyTorch models:
       - Topic Model           (8 classes, e.g. Hardware, HR Support, Access)
       - Priority Model        (3 classes: High, Medium, Low)
       - Priority Reason Model (18 classes, e.g. Urgent / critical keyword)
  6. Evaluates all 3 models on unseen Test tickets.
  7. Saves all models/encoders to `artifacts/` and runs a quick live test.

How to run:
    python main.py train
"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .model import TicketClassifier
from .preprocessing import clean_text

# Automatically use GPU if available, otherwise CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """Fix random seeds so every run produces repeatable results."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(num_rows, labels, batch_size, shuffle):
    """
    Create a DataLoader over row indexes (0, 1, 2, ...).
    This avoids converting all 52,000 TF-IDF rows into dense arrays at once,
    keeping memory usage very low.
    """
    row_numbers = torch.arange(num_rows)
    label_tensor = torch.tensor(labels, dtype=torch.long)
    dataset = TensorDataset(row_numbers, label_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_one_model(name, X_train, y_train, X_val, y_val, num_classes, epochs, batch_size, save_path):
    """
    Train one TicketClassifier neural network with validation and early stopping.
    Saves the best weights (lowest validation loss) to `save_path`.
    """
    print(f"\n=== Training {name} ({num_classes} classes) on {DEVICE} ===")

    model = TicketClassifier(input_dim=X_train.shape[1], num_classes=num_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    train_loader = make_loader(X_train.shape[0], y_train, batch_size, shuffle=True)
    val_loader = make_loader(X_val.shape[0], y_val, batch_size, shuffle=False)

    best_val_loss = float("inf")
    no_improve_epochs = 0
    patience = 3  # Stop early if validation loss does not improve for 3 epochs

    for epoch in range(1, epochs + 1):
        # 1) Training loop (updates model weights)
        model.train()
        total_train_loss = 0.0

        for row_idx, labels in train_loader:
            batch_x = X_train[row_idx.numpy()].toarray()
            inputs = torch.tensor(batch_x, dtype=torch.float32, device=DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()                # Clear gradients from previous batch
            outputs = model(inputs)              # Predict class scores
            loss = loss_fn(outputs, labels)      # Measure prediction error
            loss.backward()                      # Calculate gradients
            optimizer.step()                     # Update model weights

            total_train_loss += loss.item()

        # 2) Validation loop (checks accuracy on unseen validation tickets)
        model.eval()
        total_val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():  # No weight updates during validation
            for row_idx, labels in val_loader:
                batch_x = X_val[row_idx.numpy()].toarray()
                inputs = torch.tensor(batch_x, dtype=torch.float32, device=DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(inputs)
                total_val_loss += loss_fn(outputs, labels).item()

                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += len(labels)

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        val_acc = (correct / total) * 100

        print(
            f"Epoch {epoch:2d}/{epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"val_acc={val_acc:.2f}%"
        )

        # Save whenever validation loss improves
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve_epochs = 0
            torch.save(model.state_dict(), save_path)
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})")
                break

    # Load back the best saved weights before returning
    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    return model


def evaluate_model(name, model, X_test, y_test, encoder, batch_size):
    """Evaluate a trained model on the held-out test set."""
    model.eval()
    all_preds = []

    with torch.no_grad():
        for start in range(0, X_test.shape[0], batch_size):
            batch_x = X_test[start : start + batch_size].toarray()
            inputs = torch.tensor(batch_x, dtype=torch.float32, device=DEVICE)
            preds = model(inputs).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)

    acc = accuracy_score(y_test, all_preds) * 100
    f1 = f1_score(y_test, all_preds, average="weighted")

    print(f"\n=== {name} TEST REPORT (Accuracy: {acc:.2f}% | Weighted F1: {f1:.4f}) ===")
    print(classification_report(y_test, all_preds, target_names=encoder.classes_, zero_division=0))


def run_sanity_check():
    """Load the saved artifacts with Predictor and test 3 realistic tickets."""
    from .predictor import Predictor

    print("\n=== Live Sanity Check (Testing Saved Models) ===")
    predictor = Predictor()
    test_tickets = [
        "My office laptop cannot connect to the company Wi-Fi after restart.",
        "I need to update my payroll bank details and tax form with HR.",
        "URGENT: Production server is down and customers cannot log in.",
    ]
    for text in test_tickets:
        res = predictor.predict(text)
        print(
            f"- \"{text[:55]}...\"\n"
            f"  -> Topic: {res['topic_group']} ({res['category_confidence']}%) | "
            f"Priority: {res['priority']} ({res['priority_confidence']}%) | "
            f"Reason: {res['priority_reason']}"
        )


def train(csv_path=config.DEFAULT_CSV, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE):
    """Run the complete 7-step training pipeline."""
    set_seed(config.SEED)

    # STEP 1: Load dataset and clean text
    path = Path(csv_path)
    if not path.exists():
        sys.exit(f"CSV file not found: {path}")

    df = pd.read_csv(path)[[config.TEXT_COL] + config.TARGET_COLS].dropna().copy()
    df["clean_text"] = df[config.TEXT_COL].apply(clean_text)
    df = df[df["clean_text"] != ""].reset_index(drop=True)
    print(f"Step 1: Loaded {len(df):,} clean tickets from {path.name}")

    # STEP 2: Convert text labels into integer IDs
    topic_enc = LabelEncoder().fit(df[config.TOPIC_COL])
    priority_enc = LabelEncoder().fit(df[config.PRIORITY_COL])
    reason_enc = LabelEncoder().fit(df[config.REASON_COL])

    y_topic = topic_enc.transform(df[config.TOPIC_COL])
    y_priority = priority_enc.transform(df[config.PRIORITY_COL])
    y_reason = reason_enc.transform(df[config.REASON_COL])
    print(
        f"Step 2: Encoded labels -> "
        f"{len(topic_enc.classes_)} topics, "
        f"{len(priority_enc.classes_)} priorities, "
        f"{len(reason_enc.classes_)} reasons"
    )

    # STEP 3: Split into 80% Train, 10% Validation, 10% Test
    all_rows = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        all_rows, test_size=0.20, random_state=config.SEED, stratify=y_topic
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=config.SEED, stratify=y_topic[temp_idx]
    )
    print(f"Step 3: Split -> train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}")

    # STEP 4: Convert cleaned text into TF-IDF vectors (fit ONLY on Train)
    vectorizer = TfidfVectorizer(
        max_features=config.MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(df["clean_text"].iloc[train_idx])
    X_val = vectorizer.transform(df["clean_text"].iloc[val_idx])
    X_test = vectorizer.transform(df["clean_text"].iloc[test_idx])
    print(f"Step 4: TF-IDF ready ({X_train.shape[1]} features)")

    # STEP 5: Train all 3 models and save best weights
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    topic_model = train_one_model(
        "Topic Model", X_train, y_topic[train_idx], X_val, y_topic[val_idx],
        len(topic_enc.classes_), epochs, batch_size, config.TOPIC_MODEL_PATH,
    )
    priority_model = train_one_model(
        "Priority Model", X_train, y_priority[train_idx], X_val, y_priority[val_idx],
        len(priority_enc.classes_), epochs, batch_size, config.PRIORITY_MODEL_PATH,
    )
    reason_model = train_one_model(
        "Priority Reason Model", X_train, y_reason[train_idx], X_val, y_reason[val_idx],
        len(reason_enc.classes_), epochs, batch_size, config.REASON_MODEL_PATH,
    )

    # STEP 6: Evaluate on unseen test tickets
    evaluate_model("TOPIC", topic_model, X_test, y_topic[test_idx], topic_enc, batch_size)
    evaluate_model("PRIORITY", priority_model, X_test, y_priority[test_idx], priority_enc, batch_size)
    evaluate_model("PRIORITY REASON", reason_model, X_test, y_reason[test_idx], reason_enc, batch_size)

    # STEP 7: Save vectorizer, encoders, and model config
    model_config = {
        "input_dim": X_train.shape[1],
        "topic_classes": len(topic_enc.classes_),
        "priority_classes": len(priority_enc.classes_),
        "reason_classes": len(reason_enc.classes_),
    }
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    joblib.dump(topic_enc, config.TOPIC_ENCODER_PATH)
    joblib.dump(priority_enc, config.PRIORITY_ENCODER_PATH)
    joblib.dump(reason_enc, config.REASON_ENCODER_PATH)
    joblib.dump(model_config, config.MODEL_CONFIG_PATH)

    # Also export compact float16 NumPy weights + JSON metadata for Vercel serverless
    import json
    np_arrays = {}
    for prefix, model in [("topic", topic_model), ("priority", priority_model), ("reason", reason_model)]:
        for k, v in model.state_dict().items():
            np_arrays[f"{prefix}_{k}"] = v.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(config.WEIGHTS_NP_PATH, **np_arrays)

    meta = {
        "vocab": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
        "idf": [round(float(x), 6) for x in vectorizer.idf_],
        "topic_classes": [str(c) for c in topic_enc.classes_],
        "priority_classes": [str(c) for c in priority_enc.classes_],
        "reason_classes": [str(c) for c in reason_enc.classes_],
    }
    with open(config.MODEL_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    print(f"\nStep 7: Saved all artifacts to {config.ARTIFACT_DIR}")

    run_sanity_check()


if __name__ == "__main__":
    train()
