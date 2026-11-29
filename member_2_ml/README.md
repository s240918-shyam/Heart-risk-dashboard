# Heart Disease Risk Profiler Dashboard — Member 2 (ML Model Development)

This workspace contains the Machine Learning model training and evaluation code for **Member 2** of the **Heart Disease Risk Profiler Dashboard** college project.

## Workspace Files

- `train_model.py` — Loads Member 1's cleaned dataset, separates features (`X`) and target (`y`), performs an 80/20 train-test split, trains **Logistic Regression**, **Decision Tree**, and **Random Forest** models, selects the best model, and saves it as `model.pkl`.
- `evaluation.py` — Evaluates trained models using **accuracy**, **precision**, **recall**, **F1-score**, and **confusion matrix**, prints a comparison table, and selects the best-performing model.
- `requirements.txt` — Python dependencies required for model training and evaluation.
- `README.md` — Setup and usage guide for Member 2.

## Dataset & Target Definition

- **Input file:** `cleaned_heart.csv` (303 rows, 14 columns; kept unmodified).
- **Input features (13 columns):** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.
- **Target column:** `num`, converted in memory to binary classification:
  - `0` = No disease (`num == 0`)
  - `1` = Disease present (`num > 0`)

> **Disclaimer:** This model is developed for an academic college project and is **not medically validated**.

## Setup

1. Create and activate a Python virtual environment (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run `train_model.py` (configured by default to read `cleaned_heart.csv` and target `num`):

```bash
python train_model.py
```

The script performs a stratified 80/20 train-test split, trains Logistic Regression (with `StandardScaler` inside a scikit-learn `Pipeline`), Decision Tree, and Random Forest on the training split only, evaluates all three models, and saves the best model as `model.pkl` ready to accept new patient inputs in the dashboard.
