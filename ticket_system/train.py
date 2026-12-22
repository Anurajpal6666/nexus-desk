"""Simple trainer for Subcategory and Priority_Reason models."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .model import TicketClassifier
from .preprocessing import clean_text

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def loader_from(X, y, batch_size, shuffle):
    dataset = TensorDataset(torch.from_numpy(X), torch.tensor(y, dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def fit(model, train_loader, val_loader, epochs, save_path):
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        va_loss = correct = total = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                va_loss += loss_fn(out, y).item()
                correct += (out.argmax(1) == y).sum().item()
                total += len(y)

        tr_loss /= len(train_loader)
        va_loss /= len(val_loader)
        print(f"Epoch {epoch}/{epochs} | tr={tr_loss:.4f} | va={va_loss:.4f} | acc={correct/total*100:.2f}%")

        if va_loss < best_loss:
            best_loss = va_loss
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    return model


def predict(model, loader, encoder):
    model.eval()
    ids = []
    with torch.no_grad():
        for X, _ in loader:
            ids.extend(model(X.to(DEVICE)).argmax(1).cpu().numpy())
    return encoder.inverse_transform(ids)


def train(csv_path, sub_epochs=config.SUB_EPOCHS, reason_epochs=config.REASON_EPOCHS, batch_size=config.BATCH_SIZE):
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    path = Path(csv_path)
    if not path.exists():
        sys.exit(f"CSV not found: {path}")

    df = pd.read_csv(path)
    cols = [config.TEXT_COL] + config.TARGET_COLS
    data = df[cols].dropna().drop_duplicates().copy()
    data["text"] = data[config.TEXT_COL].apply(clean_text)
    data = data[data["text"] != ""].reset_index(drop=True)

    # Split: 80% train, 10% val, 10% test
    train_df, temp_df = train_test_split(data, test_size=0.2, random_state=config.SEED, stratify=data[config.SUBCAT_COL])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=config.SEED, stratify=temp_df[config.SUBCAT_COL])

    # Features (fit only on train)
    vec = TfidfVectorizer(max_features=config.MAX_FEATURES, dtype=np.float32)
    X_tr = vec.fit_transform(train_df["text"]).toarray()
    X_va = vec.transform(val_df["text"]).toarray()
    X_te = vec.transform(test_df["text"]).toarray()

    # Labels
    sub_enc = LabelEncoder().fit(train_df[config.SUBCAT_COL])
    reason_enc = LabelEncoder().fit(train_df[config.REASON_COL])

    y_sub_tr, y_sub_va, y_sub_te = [sub_enc.transform(d[config.SUBCAT_COL]) for d in (train_df, val_df, test_df)]
    y_rea_tr, y_rea_va, y_rea_te = [reason_enc.transform(d[config.REASON_COL]) for d in (train_df, val_df, test_df)]

    # Train both models
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    sub_model = fit(
        TicketClassifier(X_tr.shape[1], len(sub_enc.classes_)).to(DEVICE),
        loader_from(X_tr, y_sub_tr, batch_size, True),
        loader_from(X_va, y_sub_va, batch_size, False),
        sub_epochs,
        config.SUB_MODEL_PATH,
    )
    reason_model = fit(
        TicketClassifier(X_tr.shape[1], len(reason_enc.classes_)).to(DEVICE),
        loader_from(X_tr, y_rea_tr, batch_size, True),
        loader_from(X_va, y_rea_va, batch_size, False),
        reason_epochs,
        config.REASON_MODEL_PATH,
    )

    # Evaluate
    topic_map = dict(zip(data[config.SUBCAT_COL], data[config.TOPIC_COL]))
    priority_map = dict(zip(data[config.REASON_COL], data[config.PRIORITY_COL]))

    pred_sub = predict(sub_model, loader_from(X_te, y_sub_te, batch_size, False), sub_enc)
    pred_reason = predict(reason_model, loader_from(X_te, y_rea_te, batch_size, False), reason_enc)

    for title, y_true, y_pred in [
        ("TOPIC_GROUP", test_df[config.TOPIC_COL], [topic_map[s] for s in pred_sub]),
        ("PRIORITY", test_df[config.PRIORITY_COL], [priority_map[r] for r in pred_reason]),
        ("PRIORITY_REASON", test_df[config.REASON_COL], pred_reason),
        ("SUBCATEGORY", test_df[config.SUBCAT_COL], pred_sub),
    ]:
        print(f"\n=== {title} REPORT ===")
        print(classification_report(y_true, y_pred, zero_division=0))

    # Save encoders & maps
    joblib.dump(vec, config.VECTORIZER_PATH)
    joblib.dump(sub_enc, config.SUB_ENCODER_PATH)
    joblib.dump(reason_enc, config.REASON_ENCODER_PATH)
    joblib.dump(topic_map, config.TOPIC_MAP_PATH)
    joblib.dump(priority_map, config.PRIORITY_MAP_PATH)
    print(f"Saved artifacts to {config.ARTIFACT_DIR}")