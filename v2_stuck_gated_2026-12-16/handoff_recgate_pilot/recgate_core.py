"""Recoverability-Gate Handoff（可恢复性门控潜策略交接）纯 CPU 核心函数与冻结常量。

与 pilot 1 的唯一机制差异：门控判据从 `p_fail >= 0.7`（baseline 高失败风险）改为
`p_fail <= t_v`（未成功局中 baseline 失败风险较低、CBF 潜 actor 更可解的子集）。
`t_cbf=0.50`、`t_adm=0.60` 由 `select_gate_thresholds.py` 仅从纯训练段 760500–760619 旧数据
按确定性规则选出并冻结于 `gate_thresholds.json`（sha16 硬锁）。本文件不触碰任何 GPU。
"""
import numpy as np

K = 20
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
OFFSET_DX = 0.01
SALT = "v2_dev_eval_v1"
RECGATE_BRANCH_SALT = "v2_recgate_branch_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]

REC_SEED0 = 760702
REC_N = 150
REC_BLOCK = "REC_TRAIN_760702_760851"

# 预注册候选变体（M=2）及其在 make_row 中 raw 分支键后缀映射
VARIANTS = ["R_CBF", "R_CBF_ADM"]
VARIANT_BRANCH_SUFFIX = {"R_CBF": "CBF", "R_CBF_ADM": "CBF_ADM"}
# 第 3 个参考分支：baseline actor + NormalAdmittance(15) 从 K 起（B_ADM_K），仅作 adm15 参照与对照
ADM_REF_KEY = "B_ADM_K"

GATE_PARAMS_SHA16 = "9223b8c10a846550"

CLF_SHA16_EXPECTED = "01adb296e47f5134"
FEAT_SHA16_EXPECTED = "904b17d1d4596a40"

M_CAND = 2
BONF_ALPHA = 0.05
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_CAND))       # 1.25
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_CAND))  # 98.75

G1_BASE_GAIN = 0.02
G1_ADM_REF_GAIN = 0.05
G1_EASY_MIN = 0.92
G2_HARD_MIN = 0.25


def assert_rec_seed(seed):
    s = int(seed)
    if 81000 <= s <= 81199 or 79500 <= s <= 79599:
        raise ValueError(f"dev/sealed forbidden: {s}")
    if not (REC_SEED0 <= s < REC_SEED0 + REC_N):
        raise ValueError(f"outside REC seed range [{REC_SEED0},{REC_SEED0 + REC_N - 1}]: {s}")
    return True


def expected_ps(seed):
    assert_rec_seed(seed)
    return POLICY_SEEDS[(int(seed) - REC_SEED0) % 5]


def compute_flags(p_fail, t_cbf, t_adm):
    """返回 (flagged_R_CBF, flagged_R_CBF_ADM)。p_fail 为 None（K 前已成功无快照）时均 False。"""
    if p_fail is None:
        return False, False
    pf = float(p_fail)
    return bool(pf <= float(t_cbf)), bool(pf <= float(t_adm))


def assemble_counterfactual(base_outcome, flagged, branch, K_gate):
    """未标记恒等于 baseline（I=0）；标记则用 branch（须含 pre_fti, pre_ms, branch_fti, branch_ms, success）。"""
    if not flagged:
        return dict(success=bool(base_outcome["success"]), oe_fti=float(base_outcome["oe_fti"]),
                    oe_ms_peak=float(base_outcome["oe_ms_peak"]))
    assert branch is not None
    return dict(success=bool(branch["success"]),
                oe_fti=round(float(branch["pre_fti"]) + float(branch["branch_fti"]), 4),
                oe_ms_peak=round(max(float(branch["pre_ms"]), float(branch["branch_ms"])), 4))


def feas_gate_flags(hard_rec_e2e, easy_ret, succ_total, base_succ_rate, dfti_bonf_ci, dms_bonf_ci):
    pass_g12 = bool(hard_rec_e2e >= G2_HARD_MIN and easy_ret >= G1_EASY_MIN
                    and succ_total >= base_succ_rate + G1_BASE_GAIN - 1e-12)
    pass_full = bool(pass_g12 and dfti_bonf_ci[1] < 0 and dms_bonf_ci[1] < 0)
    return pass_g12, pass_full
