"""AdmitGate（选择性导纳门控，去随机 w）消融：纯 CPU 可单测的常量、seed 守卫与判据函数。"""

K = 20
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
OFFSET_DX = 0.01
SALT = "v2_dev_eval_v1"
W_SALT = "v2_gate_search_v1_w"
POLICY_SEEDS = [1, 2, 3, 4, 5]

SEED0 = 762400
N_EPISODES = 250            # 762400-762649，每 ps 50 局
BLOCK_NAME = "ADMITGATE_P10_250"

# Co-Primary 安全家族 M=2（AdmitGate vs Baseline、GS vs Baseline 各自 IUT 门）→ Bonferroni α=0.05/2
BONF_ALPHA = 0.05
M_CO_PRIMARY = 2
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_CO_PRIMARY))        # 1.25
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_CO_PRIMARY))  # 98.75
EASY_RET_GATE = 0.92

CLF_SHA16_EXPECTED = "01adb296e47f5134"
FEAT_SHA16_EXPECTED = "904b17d1d4596a40"

ARMS = ["System-Baseline", "System-AdmitGate", "System-GS"]
EXEC_MODES = {"System-Baseline": "baseline", "System-AdmitGate": "admit_only", "System-GS": "gs_random_w"}


def assert_legal_seed(seed):
    s = int(seed)
    if 81000 <= s <= 81199:
        raise ValueError(f"SEALED GUARD: {s}")
    if 79500 <= s <= 79599:
        raise ValueError(f"DEV GUARD: {s}")
    if not (SEED0 <= s < SEED0 + N_EPISODES):
        raise ValueError(f"OUTSIDE SEED RANGE [{SEED0},{SEED0+N_EPISODES-1}]: {s}")
    return True


def expected_ps(seed):
    assert_legal_seed(seed)
    return POLICY_SEEDS[(int(seed) - SEED0) % len(POLICY_SEEDS)]


def force_rate(ep):
    return float(ep["oe_fti"]) / (int(ep["n_chunks"]) * ACT * DT)


def pass_safety_gate(easy_ret, dfti_ci, drate_ci):
    """dfti_ci / drate_ci 为二元 [lo, hi]（调用方传 Bonferroni 97.5% CI）。"""
    return bool(easy_ret >= EASY_RET_GATE and dfti_ci[1] < 0 and drate_ci[1] < 0)
