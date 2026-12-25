"""Gated Latent Handoff 可行性分支试验：纯 CPU 可单测的反事实组装与可行性门函数。"""
import numpy as np

K = 20
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
OFFSET_DX = 0.01
SALT = "v2_dev_eval_v1"
HANDOFF_SALT = "v2_gated_handoff_branch_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]

FEAS_SEED0 = 760500
FEAS_N = 120                  # 760500–760619（纯训练段，分类器训练集 760000–760499 之外）
FEAS_BLOCK = "FEAS_TRAIN_760500_760619"

VARIANTS = ["H_CBF", "H_CBF_ADM"]  # H_CBF: CBF actor predict_diffused；H_CBF_ADM: 同动作再加 NormalAdmittance(f_th=15)
M_CAND = 2
BONF_ALPHA = 0.05
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_CAND))        # 1.25 -> 97.5% 双侧
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_CAND))  # 98.75

CLF_SHA16_EXPECTED = "01adb296e47f5134"
FEAT_SHA16_EXPECTED = "904b17d1d4596a40"

G1_BASE_GAIN = 0.02
G1_EASY_MIN = 0.92
G2_HARD_MIN = 0.25


def assert_feas_seed(seed):
    s = int(seed)
    if 81000 <= s <= 81199 or 79500 <= s <= 79599:
        raise ValueError(f"dev/sealed forbidden: {s}")
    if not (FEAS_SEED0 <= s < FEAS_SEED0 + FEAS_N):
        raise ValueError(f"outside FEAS seed range [{FEAS_SEED0},{FEAS_SEED0+FEAS_N-1}]: {s}")
    return True


def expected_ps(seed):
    assert_feas_seed(seed)
    return POLICY_SEEDS[(int(seed) - FEAS_SEED0) % 5]


def assemble_counterfactual(base_outcome, flagged, branch, K_gate):
    """精确反事实组装门控交接策略结果：
    未标记 -> 与 baseline 完全相同（success、oe_fti、oe_ms_peak）；
    标记 -> 从同一快照分叉执行 branch 的结果，总 FTI = pre 段 + branch 段（调用方把 pre_fti/pre_ms 打包进 branch）。
    branch 需含键 pre_fti, pre_ms, branch_fti, branch_ms, success。
    """
    if not flagged:
        return dict(success=bool(base_outcome["success"]), oe_fti=float(base_outcome["oe_fti"]),
                    oe_ms_peak=float(base_outcome["oe_ms_peak"]))
    return dict(success=bool(branch["success"]),
                oe_fti=round(float(branch["pre_fti"]) + float(branch["branch_fti"]), 4),
                oe_ms_peak=round(max(float(branch["pre_ms"]), float(branch["branch_ms"])), 4))


def feas_gate_flags(hard_rec_e2e, easy_ret, succ_total, base_succ_rate, dfti_bonf_ci, dms_bonf_ci):
    """返回 (pass_succ_feas, pass_full_feas)；CI 参数均为二元 [lo, hi]。"""
    pass_g12 = bool(hard_rec_e2e >= G2_HARD_MIN and easy_ret >= G1_EASY_MIN and succ_total >= base_succ_rate + G1_BASE_GAIN - 1e-12)
    pass_full = bool(pass_g12 and dfti_bonf_ci[1] < 0 and dms_bonf_ci[1] < 0)
    return pass_g12, pass_full
