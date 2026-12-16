from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_utils import FEATURES, load_or_create_dataset

def train_and_save_model(data_path, model_path, metrics_path):
    df = load_or_create_dataset(data_path)
    X = df[FEATURES]
    y = df["diabetes"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    classifier = pipeline.named_steps["classifier"]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "features": FEATURES,
        "feature_importance": np.abs(classifier.coef_[0]).tolist(),
        "test_records": int(len(y_test)),
        "dataset_note": "Synthetic demonstration data; not clinically validated.",
    }
    model_path, metrics_path = Path(model_path), Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return pipeline, metrics

def load_or_train_model(data_path, model_path, metrics_path):
    model_path, metrics_path = Path(model_path), Path(metrics_path)
    if model_path.exists() and metrics_path.exists():
        model = joblib.load(model_path)
        metrics = json.loads(metrics_path.read_text())
        return model, metrics
    return train_and_save_model(data_path, model_path, metrics_path)

def predict_risk(model, values):
    row = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])
