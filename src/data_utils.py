from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age"
]

def generate_synthetic_data(n_samples=1500, random_state=42):
    """Create clearly synthetic demo data; not derived from real patients."""
    rng = np.random.default_rng(random_state)
    age = rng.integers(18, 81, n_samples)
    pregnancies = np.clip(rng.poisson(1.5, n_samples), 0, 12)
    glucose = np.clip(rng.normal(112, 28, n_samples), 55, 230)
    blood_pressure = np.clip(rng.normal(72, 12, n_samples), 35, 125)
    skin_thickness = np.clip(rng.normal(22, 10, n_samples), 2, 65)
    insulin = np.clip(rng.lognormal(4.2, 0.65, n_samples), 10, 500)
    bmi = np.clip(rng.normal(29, 6, n_samples), 16, 58)
    pedigree = np.clip(rng.gamma(2.0, 0.22, n_samples), 0.05, 2.5)

    # A synthetic rule creates a learnable label; it is not a clinical formula.
    score = (
        -5.0 + 0.035 * (glucose - 100) + 0.055 * (bmi - 25)
        + 0.018 * (age - 35) + 0.12 * pregnancies
        + 0.65 * pedigree + rng.normal(0, 0.8, n_samples)
    )
    probability = 1 / (1 + np.exp(-score))
    diabetes = rng.binomial(1, probability)

    return pd.DataFrame({
        "pregnancies": pregnancies.astype(int),
        "glucose": glucose.round(1),
        "blood_pressure": blood_pressure.round(1),
        "skin_thickness": skin_thickness.round(1),
        "insulin": insulin.round(1),
        "bmi": bmi.round(1),
        "diabetes_pedigree": pedigree.round(3),
        "age": age.astype(int),
        "diabetes": diabetes.astype(int),
    })

def load_or_create_dataset(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return pd.read_csv(path)
    data = generate_synthetic_data()
    data.to_csv(path, index=False)
    return data
