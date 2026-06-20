import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import load_csv, standardize_columns
from src.features.encoding import encode_dataframe_8xl


def main():
    parser = argparse.ArgumentParser(description="Create encoded dataset 8xL for CRISPR off-target prediction.")
    parser.add_argument("--input", required=True, help="Path to raw CSV.")
    parser.add_argument("--output", default="data/processed/encoded_dataset.npz", help="Output NPZ path.")
    parser.add_argument("--length", type=int, default=23, help="Sequence length for encoding.")
    args = parser.parse_args()

    df = standardize_columns(load_csv(args.input))
    df = df.dropna(subset=["guide_seq", "target_seq", "label"])

    # Gộp duplicate pair: nếu có ít nhất một label=1 thì giữ label=1
    df = (
        df.groupby(["guide_seq", "target_seq"], as_index=False)
        .agg({"label": "max"})
    )

    x, y = encode_dataframe_8xl(df, length=args.length)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output_path, x=x, y=y)
    print(f"Saved encoded dataset to: {output_path}")
    print("X shape:", x.shape)
    print("y shape:", y.shape)


if __name__ == "__main__":
    main()
