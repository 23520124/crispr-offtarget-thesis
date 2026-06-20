import argparse
from pathlib import Path

import pandas as pd

from src.data.load_data import load_csv, standardize_columns
from src.features.sequence_features import add_basic_sequence_features, get_all_chars


def main():
    parser = argparse.ArgumentParser(description="Run simple EDA for CRISPR off-target CSV.")
    parser.add_argument("--input", required=True, help="Path to input CSV file.")
    parser.add_argument("--output", default="results/eda_summary.csv", help="Path to output summary CSV.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = load_csv(input_path)
    df = standardize_columns(df_raw)

    summary = {
        "file": input_path.name,
        "rows": len(df),
        "cols": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
        "has_label": "label" in df.columns,
    }

    if "label" in df.columns:
        summary["label_0"] = int((df["label"] == 0).sum())
        summary["label_1"] = int((df["label"] == 1).sum())
        summary["positive_rate"] = float(df["label"].mean())

    for col in ["guide_seq", "target_seq"]:
        if col in df.columns:
            summary[f"{col}_chars"] = get_all_chars(df[col])
            summary[f"{col}_lengths"] = str(df[col].str.len().value_counts().sort_index().to_dict())

    if {"guide_seq", "target_seq", "label"}.issubset(df.columns):
        df_feat = add_basic_sequence_features(df)
        summary["mismatch_count_mean"] = float(df_feat["mismatch_count"].mean())
        summary["mismatch_count_median"] = float(df_feat["mismatch_count"].median())

    pd.DataFrame([summary]).to_csv(output_path, index=False)
    print(f"Saved EDA summary to: {output_path}")


if __name__ == "__main__":
    main()
