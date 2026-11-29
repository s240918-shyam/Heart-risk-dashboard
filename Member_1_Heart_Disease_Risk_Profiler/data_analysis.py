"""Member 1: exploratory data analysis (EDA) and visualizations."""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
CLEAN_FILE = ROOT / "outputs" / "cleaned_heart.csv"
RAW_FILE = ROOT / "dataset" / "heart.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET_CANDIDATES = ["target", "num", "HeartDisease", "heart_disease", "output"]


def find_target(columns):
    """Return the first matching target column name, or None."""
    lower_map = {str(c).lower(): c for c in columns}
    for candidate in TARGET_CANDIDATES:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def main():
    # --- Decide which dataset file to use ---
    source = CLEAN_FILE if CLEAN_FILE.exists() else RAW_FILE
    if not source.exists():
        raise FileNotFoundError(
            "Dataset not found. Place dataset/heart.csv or run "
            "data_cleaning.py to create outputs/cleaned_heart.csv first."
        )

    df = pd.read_csv(source, na_values=["?", "NA", "N/A", "null", ""])
    target = find_target(df.columns)
    missing_all = df.isnull().sum()

    # ===== Build the EDA summary report =====
    summary = [
        "HEART DISEASE PROFILER — EXPLORATORY DATA ANALYSIS",
        "=" * 55,
        f"Dataset used : {source.name}",
        "",
        "1. DATASET SHAPE",
        f"   Rows    : {len(df)}",
        f"   Columns : {len(df.columns)}",
        "",
        "2. COLUMN NAMES",
    ]
    for col in df.columns:
        summary.append(f"   - {col}")

    summary.append("")
    summary.append("3. DATA TYPES")
    summary.append(df.dtypes.to_string())

    summary.append("")
    summary.append("4. SUMMARY STATISTICS")
    summary.append(df.describe(include="all").transpose().to_string())

    summary.append("")
    summary.append("5. MISSING VALUE COUNTS")
    summary.append(missing_all.to_string())

    summary.append("")
    summary.append("6. TARGET DISTRIBUTION")
    if target is not None:
        summary.append(f"   Target column detected: {target}")
        summary.append(df[target].value_counts().sort_index().to_string())
    else:
        summary.append(
            "   Target column was not detected automatically. "
            "Check your CSV headers and add the correct target name to "
            "TARGET_CANDIDATES in data_analysis.py."
        )

    # ===== Generate charts =====
    sns.set_theme(style="whitegrid")
    charts_saved = []

    # Chart 1 — Missing values (use RAW dataset to show pre-cleaning gaps)
    raw_df = pd.read_csv(RAW_FILE, na_values=["?", "NA", "N/A", "null", ""])
    raw_missing = raw_df.isnull().sum()
    raw_missing_nonzero = raw_missing[raw_missing > 0]
    if not raw_missing_nonzero.empty:
        plt.figure(figsize=(10, 5))
        raw_missing_nonzero.sort_values(ascending=False).plot(kind="bar",
                                                              color="#E07B54")
        plt.title("Missing Values by Column (Before Cleaning)")
        plt.xlabel("Column")
        plt.ylabel("Missing Count")
        plt.tight_layout()
        path = OUTPUT_DIR / "missing_values.png"
        plt.savefig(path, dpi=150)
        plt.close()
        charts_saved.append(path.name)
    else:
        summary.append("\nNo missing values in raw dataset — missing_values.png not generated.")

    # Chart 2 — Target distribution
    if target is not None:
        plt.figure(figsize=(7, 5))
        sns.countplot(data=df, x=target, palette="Set2")
        plt.title(f"Distribution of Target Column: {target}")
        plt.xlabel(target)
        plt.ylabel("Number of Records")
        plt.tight_layout()
        path = OUTPUT_DIR / "target_distribution.png"
        plt.savefig(path, dpi=150)
        plt.close()
        charts_saved.append(path.name)

    # Chart 3 — Correlation heatmap
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] >= 2:
        plt.figure(figsize=(11, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm",
                    fmt=".2f", square=False)
        plt.title("Correlation Heatmap of Numeric Features")
        plt.tight_layout()
        path = OUTPUT_DIR / "correlation_heatmap.png"
        plt.savefig(path, dpi=150)
        plt.close()
        charts_saved.append(path.name)

    # Chart 4 — Feature distributions (histograms)
    if not numeric_df.empty:
        numeric_df.hist(figsize=(14, 10), bins=20, edgecolor="black")
        plt.suptitle("Distributions of Numeric Features", fontsize=14,
                     fontweight="bold")
        plt.tight_layout()
        path = OUTPUT_DIR / "feature_distributions.png"
        plt.savefig(path, dpi=150)
        plt.close()
        charts_saved.append(path.name)

    # Append chart list to summary
    summary.append("")
    summary.append("7. CHARTS GENERATED")
    for name in charts_saved:
        summary.append(f"   - outputs/{name}")

    # ===== Save the report =====
    summary_path = OUTPUT_DIR / "eda_summary.txt"
    report_text = "\n".join(summary) + "\n"
    summary_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"EDA outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
