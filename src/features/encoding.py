import numpy as np

BASES = ["A", "C", "G", "T"]
BASE_TO_INDEX = {base: idx for idx, base in enumerate(BASES)}


def one_hot_base(base: str) -> np.ndarray:
    """One-hot cho A/C/G/T. Ký tự lạ sẽ là vector 0."""
    vec = np.zeros(4, dtype=np.float32)
    idx = BASE_TO_INDEX.get(str(base).upper())
    if idx is not None:
        vec[idx] = 1.0
    return vec


def encode_pair_8xl(guide: str, target: str, length: int = 23) -> np.ndarray:
    """
    Encode cặp guide-target thành ma trận 8 x L:
    - 4 dòng đầu: guide
    - 4 dòng sau: target
    """
    guide = str(guide).upper()
    target = str(target).upper()

    mat = np.zeros((8, length), dtype=np.float32)

    for i in range(min(length, len(guide))):
        mat[0:4, i] = one_hot_base(guide[i])

    for i in range(min(length, len(target))):
        mat[4:8, i] = one_hot_base(target[i])

    return mat


def encode_dataframe_8xl(df, length: int = 23) -> tuple[np.ndarray, np.ndarray]:
    """Encode toàn bộ dataframe có guide_seq, target_seq, label."""
    x = np.stack([
        encode_pair_8xl(row.guide_seq, row.target_seq, length)
        for row in df.itertuples(index=False)
    ])
    y = df["label"].astype(int).to_numpy()
    return x, y
