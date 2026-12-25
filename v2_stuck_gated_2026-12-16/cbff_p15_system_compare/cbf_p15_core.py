"""CBF/ffp 三系统对照实验：纯 CPU 可单测的常量、seed 守卫与预注册分支判据函数。"""
import math

K = 20
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
OFFSET_DX = 0.015            # 主设标准 +10mm，对齐 gate_clf 训练/dev 工况
SEED0 = 762000
N_EPISODES = 250            # 761600-761849，每 ps 50 局
BLOCK_NAME = "CBF_P15_250"
POLICY_SEEDS = [1, 2, 3, 4, 5]
SALT = "v2_dev_eval_v1"
W_SALT = "v2_gate_search_v1_w"

# 3 个主系统对比族（CBF-Base、GS-Base 的 succ/fti/rate 主指标）→ Bonferroni α=0.05/3
BONF_ALPHA = 0.05
M_PRIMARY = 3
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_PRIMARY))        # 0.8333
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_PRIMARY))  # 99.1667

EASY_RET_REF = 0.92
CLF_SHA16_EXPECTED = "01adb296e47f5134"
FEAT_SHA16_EXPECTED = "904b17d1d4596a40"

ARMS = ["System-Baseline", "System-GS", "System-CBF"]


def assert_legal_seed(seed):
    s = int(seed)
    if 81000 <= s <= 81199:
        raise ValueError(f"SEALED GUARD: {s}")
    if 79500 <= s <= 79599:
        raise ValueError(f"DEV GUARD: {s} forbidden (fresh extension segment only)")
    if not (SEED0 <= s < SEED0 + N_EPISODES):
        raise ValueError(f"OUTSIDE PREREG SEED RANGE [{SEED0},{SEED0+N_EPISODES-1}]: {s}")
    return True


def expected_ps(seed):
    assert_legal_seed(seed)
    return POLICY_SEEDS[(int(seed) - SEED0) % len(POLICY_SEEDS)]


def succ_at(ep, cutoff=60):
    """first_succ_chunk 为 0-indexed chunk 序号；succ@cutoff := success 且 first_succ_chunk <= cutoff。"""
    fs = ep.get("first_succ_chunk")
    return bool(ep["success"] and fs is not None and int(fs) <= cutoff)


def force_rate(ep):
    dur = int(ep["n_chunks"]) * ACT * DT
    return float(ep["oe_fti"]) / dur if dur > 0 else 0.0


def system_metrics(rows, key):
    n = len(rows)
    eps = [r[key] for r in rows]
    return dict(
        n=n,
        succ_total=round(sum(bool(e["success"]) for e in eps) / n, 4),
        succ_at_60=round(sum(succ_at(e, 60) for e in eps) / n, 4),
        easy_ret_vs_baseeasy=None,  # 由 analyzer 结合 System-Baseline easy 集合填
        fti_mean=round(sum(float(e["oe_fti"]) for e in eps) / n, 3),
        force_rate_mean=round(sum(force_rate(e) for e in eps) / n, 3),
        ms_peak_mean=round(sum(float(e["oe_ms_peak"]) for e in eps) / n, 3),
        ms_postK_peak_mean=round(sum(float(e["oe_ms_postK_peak"]) for e in eps) / n, 3),
        duration_s_mean=round(sum(int(e["n_chunks"]) * ACT * DT for e in eps) / n, 3),
    )


def classify_branch(cbf_succ_adv_base, cbf_force_adv_base, gs_force_adv_base, cbf_lower_fti_rate_than_gs):
    """PREREG 冻结的互斥完备分支规则（输入全部来自事前冻结的 CI 判据，纯函数便于单测）。"""
    if cbf_succ_adv_base and cbf_force_adv_base and cbf_lower_fti_rate_than_gs:
        return "branchB_cbf_comprehensive_advantage"
    if cbf_succ_adv_base and (not cbf_force_adv_base) and gs_force_adv_base:
        return "branchA_success_vs_load_complementarity"
    if (not cbf_succ_adv_base) and gs_force_adv_base:
        return "branchC_cbf_succ_adv_not_replicated_gs_load_stable"
    return "mixed_or_indeterminate_report_all_ci"
