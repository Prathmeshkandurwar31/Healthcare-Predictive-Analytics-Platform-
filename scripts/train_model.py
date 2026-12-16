import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_utils import load_or_create_dataset
from src.model import train_and_save_model

data_path = ROOT / "data" / "healthcare_data.csv"
model_path = ROOT / "models" / "diabetes_risk_model.joblib"
metrics_path = ROOT / "reports" / "model_metrics.json"

df = load_or_create_dataset(data_path)
model, metrics = train_and_save_model(data_path, model_path, metrics_path)
print(f"Dataset rows: {len(df)}")
print("Model training complete.")
for name in ("accuracy", "precision", "recall", "f1_score"):
    print(f"{name}: {metrics[name]:.3f}")
