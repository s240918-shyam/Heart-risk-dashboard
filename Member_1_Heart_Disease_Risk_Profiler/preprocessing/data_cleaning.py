"""Member 1: load, inspect, clean heart.csv, and write a data quality report."""

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]       # Member_1_Heart_Disease_Risk_Profiler/
INPUT_FILE = ROOT / "dataset" / "heart.csv"
OUTPUT_CSV = ROOT / "outputs" / "cleaned_heart.csv"
REPORT_FILE = ROOT / "outputs" / "data_quality_report.txt"
MISSING_MARKERS = ["?", "NA", "N/A", "null", ""]


def main():
    # Ensure the outputs directory exists
    OUTPUT_CSV.parent.mkdir(exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}\n"
            "Put your UCI CSV file in the dataset folder and name it heart.csv."
        )

    # Step 1: Load dataset while treating common missing-value markers as NaN
    data = pd.read_csv(INPUT_FILE, na_values=MISSING_MARKERS, skipinitialspace=True)
    original_rows, original_cols = data.shape
    missing_before = data.isnull().sum()

    # Step 2: Check and remove duplicate rows
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    # Step 3: Impute missing values (median for numerical, mode for categorical)
    for column in data.columns:
        if data[column].isnull().any():
            if pd.api.types.is_numeric_dtype(data[column]):
                data[column] = data[column].fillna(data[column].median())
            else:
                modes = data[column].mode(dropna=True)
                fill_value = modes.iloc[0] if not modes.empty else "Unknown"
                data[column] = data[column].fillna(fill_value)

    missing_after = data.isnull().sum()
    final_rows, final_cols = data.shape

    # Step 4: Save cleaned dataset
    data.to_csv(OUTPUT_CSV, index=False)

    # Step 5: Build and save data quality report
    report_lines = [
        "HEART DISEASE DATASET — DATA QUALITY REPORT",
        "=" * 48,
        f"Original rows: {original_rows}",
        f"Original columns: {original_cols}",
        "",
        "Missing values before cleaning:",
        missing_before.to_string(),
        "",
        f"Duplicate rows removed: {duplicate_count}",
        "",
        "Missing values after cleaning:",
        missing_after.to_string(),
        "",
        f"Final rows: {final_rows}",
        f"Final columns: {final_cols}",
        f"Cleaned dataset saved to: {OUTPUT_CSV.name}",
    ]
    report_text = "\n".join(report_lines) + "\n"
    REPORT_FILE.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Data quality report saved to: {REPORT_FILE.name}")


if __name__ == "__main__":
    main()
