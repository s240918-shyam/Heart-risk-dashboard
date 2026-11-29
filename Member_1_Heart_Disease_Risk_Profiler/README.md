# Member 1 — Dataset Preparation & Exploratory Data Analysis

Project: **Heart Disease Risk Profiler**

This package contains Member 1's work only:
- Load the UCI heart-disease CSV dataset
- Inspect columns, data types, missing values and duplicates
- Clean the dataset and save a cleaned CSV
- Generate basic exploratory graphs and a text summary

**Machine-learning model training/prediction is Member 2's responsibility** and is not included here.

## 1. Folder structure

```text
Member_1_Heart_Disease_Risk_Profiler/
├── dataset/
│   └── heart.csv                     # UCI Cleveland Heart Disease (303 rows, 14 columns)
├── preprocessing/
│   └── data_cleaning.py              # Cleans raw data, imputes missing values
├── outputs/                           # Generated reports, CSV and charts
│   ├── cleaned_heart.csv
│   ├── data_quality_report.txt
│   ├── eda_summary.txt
│   ├── missing_values.png
│   ├── target_distribution.png
│   ├── correlation_heatmap.png
│   └── feature_distributions.png
├── data_analysis.py                   # EDA script — generates charts and summary
├── requirements.txt
└── README.md
```

## 2. Install packages

Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
```

## 3. Run the preprocessing

```bash
python preprocessing/data_cleaning.py
```

It reads `dataset/heart.csv` and creates:
- `outputs/cleaned_heart.csv`
- `outputs/data_quality_report.txt`

## 4. Run exploratory data analysis

```bash
python data_analysis.py
```

It creates charts in `outputs/` and `outputs/eda_summary.txt`.

## 5. Dataset notes

This module uses the UCI Cleveland Heart Disease dataset (303 patients, 14 attributes).
The target column is `num` (0 = no heart disease, 1–4 = increasing severity).
Missing values in `ca` and `thal` are imputed with the column median during cleaning.
The scripts detect common target names (`target`, `num`, `HeartDisease`, `heart_disease`, `output`).
