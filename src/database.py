import sqlite3
from pathlib import Path
import pandas as pd

def init_db(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                pregnancies INTEGER, glucose REAL, blood_pressure REAL,
                skin_thickness REAL, insulin REAL, bmi REAL,
                diabetes_pedigree REAL, age INTEGER,
                probability REAL, predicted_class INTEGER
            )
        """)

def save_prediction(db_path, values, probability, predicted_class):
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT INTO predictions (
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, diabetes_pedigree, age, probability, predicted_class
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            values["pregnancies"], values["glucose"], values["blood_pressure"],
            values["skin_thickness"], values["insulin"], values["bmi"],
            values["diabetes_pedigree"], values["age"], probability, predicted_class
        ))

def get_predictions(db_path):
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY created_at DESC", conn)
