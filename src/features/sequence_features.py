import numpy as np
import pandas as pd


def get_all_chars(series: pd.Series) -> str:
    """Lấy toàn bộ ký tự xuất hiện trong một cột sequence."""
    chars = set()
    for value in series.dropna().astype(str):
        chars.update(list(value.upper()))
    return "".join(sorted(chars))


def gc_content(seq: str, length: int | None = None) -> float:
    """Tính GC content của sequence."""
    seq = str(seq).upper()
    if length is not None:
        seq = seq[:length]
    valid = [x for x in seq if x in ["A", "C", "G", "T"]]
    if not valid:
        return np.nan
    return (valid.count("G") + valid.count("C")) / len(valid)


def count_mismatch(guide: str, target: str, length: int = 20) -> int:
    """Đếm số vị trí khác nhau giữa guide và target."""
    guide = str(guide).upper()
    target = str(target).upper()
    return sum(a != b for a, b in zip(guide[:length], target[:length]))


def get_pam(seq: str) -> str | float:
    """Lấy 3 ký tự cuối làm PAM nếu sequence đủ dài."""
    seq = str(seq).upper()
    if len(seq) >= 23:
        return seq[-3:]
    return np.nan


def add_basic_sequence_features(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    """Tạo các đặc trưng EDA đơn giản từ guide_seq và target_seq."""
    df = df.copy()

    df["guide_len"] = df["guide_seq"].str.len()
    df["target_len"] = df["target_seq"].str.len()

    df["guide_gc"] = df["guide_seq"].apply(lambda x: gc_content(x, length))
    df["target_gc"] = df["target_seq"].apply(lambda x: gc_content(x, length))

    df["guide_pam"] = df["guide_seq"].apply(get_pam)
    df["target_pam"] = df["target_seq"].apply(get_pam)

    df["mismatch_count"] = df.apply(
        lambda row: count_mismatch(row["guide_seq"], row["target_seq"], length),
        axis=1,
    )

    for i in range(length):
        df[f"mismatch_pos_{i + 1}"] = df.apply(
            lambda row: int(str(row["guide_seq"])[i].upper() != str(row["target_seq"])[i].upper())
            if len(str(row["guide_seq"])) > i and len(str(row["target_seq"])) > i
            else np.nan,
            axis=1,
        )

    return df
