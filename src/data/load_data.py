from pathlib import Path
import pandas as pd


def load_csv(path: str | Path) -> pd.DataFrame:
    """Đọc một file CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")
    return pd.read_csv(path)


def find_read_col(df: pd.DataFrame) -> str | None:
    """Tìm cột read/reads nếu có."""
    for col in ["read", "reads", "Read", "Reads", "Read_normalised"]:
        if col in df.columns:
            return col
    return None


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Chuẩn hóa tên cột:
    - guide_seq: on_seq / crRNA / sgRNA_seq
    - target_seq: off_seq / DNA
    - read_value: read/reads/Read nếu có
    """
    df = df.copy()
    rename_map = {}

    if "on_seq" in df.columns:
        rename_map["on_seq"] = "guide_seq"
    elif "crRNA" in df.columns:
        rename_map["crRNA"] = "guide_seq"
    elif "sgRNA_seq" in df.columns:
        rename_map["sgRNA_seq"] = "guide_seq"

    if "off_seq" in df.columns:
        rename_map["off_seq"] = "target_seq"
    elif "DNA" in df.columns:
        rename_map["DNA"] = "target_seq"

    read_col = find_read_col(df)
    if read_col is not None:
        rename_map[read_col] = "read_value"

    df = df.rename(columns=rename_map)

    for col in ["guide_seq", "target_seq"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.upper()

    return df
