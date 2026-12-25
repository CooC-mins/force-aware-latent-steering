"""GateSearch v1 冻结特征提取（纯 NumPy，零随机流消耗，零 dev 依赖）。

输入 chunks: 长度 >= K 的列表，每项含 obs23(23), eef_z, f_mean, f_max, disp_mm。
门控决策点定义：完成前 K 个 chunk（索引 0..K-1）且未成功之后，即 len(chunks)==K 时刻。
"""
import numpy as np

FEATURE_DIM = 82


def _stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    tail = arr[-5:] if len(arr) >= 5 else arr
    return [float(np.mean(arr)), float(np.max(arr)), float(np.mean(tail))]


def extract_features(chunks, K: int) -> np.ndarray:
    assert K >= 5 and len(chunks) >= K, f"need >=K chunks, got len={len(chunks)} K={K}"
    sub = chunks[:K]
    obs = np.asarray([c["obs23"] for c in sub], dtype=np.float64)
    assert obs.shape == (K, 23), f"obs shape {obs.shape} != {(K, 23)}"
    obs_last = obs[-1]
    obs_tail = obs[-5:]
    obs_mean5 = np.mean(obs_tail, axis=0)
    obs_std5 = np.std(obs_tail, axis=0)

    fm_stats = _stats([c["f_mean"] for c in sub])
    fmax_stats = _stats([c["f_max"] for c in sub])
    disp_stats = _stats([c["disp_mm"] for c in sub])

    zs = [float(c["eef_z"]) for c in sub]
    z_stats = [zs[0], zs[-1], zs[0] - zs[-1], zs[-5] - zs[-1]]

    vec = np.concatenate([
        obs_last, obs_mean5, obs_std5,
        np.asarray(fm_stats + fmax_stats + disp_stats + z_stats, dtype=np.float64),
    ]).astype(np.float64)
    assert vec.shape == (FEATURE_DIM,), f"feature dim {vec.shape} != {FEATURE_DIM}"
    assert np.all(np.isfinite(vec)), "non-finite feature values"
    return vec
