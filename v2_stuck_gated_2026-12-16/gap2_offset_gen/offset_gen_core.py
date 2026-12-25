"""Gap 2 偏移泛化实验：纯 CPU 可单测的核心常量、seed 守卫与指标函数。"""
import numpy as np

K = 20
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
SALT = "v2_dev_eval_v1"
W_SALT = "v2_gate_search_v1_w"
POLICY_SEEDS = [1, 2, 3, 4, 5]

OFFSET_BLOCKS = {
    "OFF_P5": dict(offset_dx=0.005, seed0=761000, n=200),   # 761000-761199, 40/ps
    "OFF_P15": dict(offset_dx=0.015, seed0=761400, n=200),  # 761400-761599, 40/ps
}

BONF_ALPHA = 0.05
M_OFFSETS = 2
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_OFFSETS))   # 1.25
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_OFFSETS))  # 98.75

EASY_RET_GATE = 0.92
CLF_SHA16_EXPECTED = "01adb296e47f5134"
FEAT_SHA16_EXPECTED = "904b17d1d4596a40"


def assert_legal_seed(seed, block_name=None):
    s = int(seed)
    if 81000 <= s <= 81199:
        raise ValueError(f"SEALED SEGMENT GUARD: {s} in 81000-81199 is strictly forbidden")
    if 79500 <= s <= 79599:
        raise ValueError(f"DEV SEGMENT GUARD: {s} in 79500-79599 forbidden in this extension experiment")
    matched = []
    for name, b in OFFSET_BLOCKS.items():
        if b["seed0"] <= s < b["seed0"] + b["n"]:
            matched.append(name)
    if not matched:
        raise ValueError(f"SEED OUTSIDE PREREG RANGES: {s}")
    if block_name is not None and matched[0] != block_name:
        raise ValueError(f"SEED {s} belongs to {matched[0]}, not {block_name}")


def expected_ps(seed, block_name):
    assert_legal_seed(seed, block_name)
    b = OFFSET_BLOCKS[block_name]
    return POLICY_SEEDS[(int(seed) - b["seed0"]) % len(POLICY_SEEDS)]


def force_rate(oe_fti, n_chunks):
    dur = n_chunks * ACT * DT
    return float(oe_fti) / dur if dur > 0 else 0.0


def pair_force_deltas(base_rec, gs_rec):
    """返回 gate_search - baseline 的配对差（FTI、力率、公共窗口 FTI、峰值）。"""
    nb, ng = int(base_rec["n_chunks"]), int(gs_rec["n_chunks"])
    nmin = min(nb, ng)
    b_win = sum(ACT * DT * float(c[3]) for c in base_rec["chunks"] if K <= int(c[0]) < nmin)
    g_win = sum(ACT * DT * float(c[3]) for c in gs_rec["chunks"] if K <= int(c[0]) < nmin)
    return dict(
        d_fti=float(gs_rec["oe_fti"]) - float(base_rec["oe_fti"]),
        d_rate=force_rate(gs_rec["oe_fti"], ng) - force_rate(base_rec["oe_fti"], nb),
        d_common_postK_fti=g_win - b_win,
        n_common_postK_chunks=max(0, nmin - K),
        d_ms_total=float(gs_rec["oe_ms_peak"]) - float(base_rec["oe_ms_peak"]),
        d_ms_postK=float(gs_rec["oe_ms_postK_peak"]) - float(base_rec["oe_ms_postK_peak"]),
    )
