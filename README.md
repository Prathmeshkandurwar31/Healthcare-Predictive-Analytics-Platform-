<<<<<<< HEAD
# Healthcare Predictive Analytics Platform

An educational end-to-end healthcare analytics project built with Python, Pandas,
Scikit-learn, Streamlit, Matplotlib, Seaborn, and SQLite.

## Features
- Interactive dashboard with summary metrics and charts
- Synthetic healthcare dataset generation
- Data exploration and filtering
- Logistic-regression diabetes-label classification demo
- Model metrics: accuracy, precision, recall, F1-score, confusion matrix
- Local SQLite storage for submitted demo predictions
- CSV downloads

## Important safety note
This repository uses **synthetic demonstration data**. The model is not clinically
validated and must not be used for diagnosis, treatment, triage, or medical decisions.
Do not enter real patient-identifiable information.

## Requirements
- Python 3.10 or newer
- VS Code
- Python extension for VS Code

## Setup in VS Code

### 1. Open the project
Extract the ZIP file, open VS Code, then choose **File → Open Folder** and select
`Healthcare-Predictive-Analytics-Platform`.

### 2. Create a virtual environment

Windows PowerShell:
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:
```cmd
.venv\Scripts\activate.bat
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train the model
```bash
python scripts/train_model.py
```
The script creates the synthetic CSV dataset, trains the model, and saves model
metrics and the trained model locally.

### 5. Run the dashboard
```bash
streamlit run app.py
```
Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Project structure
```text
Healthcare-Predictive-Analytics-Platform/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── scripts/
│   └── train_model.py
└── src/
    ├── __init__.py
    ├── data_utils.py
    ├── model.py
    └── database.py
```

Generated files are intentionally excluded from Git:
- `data/healthcare_data.csv`
- `data/healthcare_records.db`
- `models/diabetes_risk_model.joblib`
- `reports/model_metrics.json`

They are recreated locally by the training script or app.

## Upload to GitHub

Create a new **public** repository named `Healthcare-Predictive-Analytics-Platform`.
Do not initialize it with a README if you already have this project's README.

In the VS Code terminal:
```bash
git init
git add .
git commit -m "Initial commit: Healthcare Predictive Analytics Platform"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Healthcare-Predictive-Analytics-Platform.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub username.

## Suggested future improvements
- Add a properly sourced, licensed public dataset for research-only experiments
- Add cross-validation and calibration analysis
- Add unit tests and input validation
- Add Docker deployment and CI workflow
- Add role-based access controls only if moving beyond a local demo
=======
# Healthcare-Predictive-Analytics-Platform
A collection of LeetCode questions to ace the coding interview! - Created using [LeetHub v2](https://github.com/arunbhardwaj/LeetHub-2.0)
>>>>>>> 4333f7ab491a6df27302da777b91d76db7b110cf
