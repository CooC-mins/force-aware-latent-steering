"""Progress-Timeout Dual-Mode Handoff（进度超时双模态潜交接）纯 CPU 核心逻辑与冻结常量。

机制：固定 K=20 chunk（80 环境步）为时间边界，无分类器门控：
- 候选 V1：ci<K 走 baseline actor 原生动作；若第 K chunk 起点仍未成功（cumulative is_success=False），
  自 ci=K 起锁存切换为 CBF 微调 actor 原生动作至 100 chunk 末（后段不套 adm15 滤波）；
  若第 K 末前已成功，则不切换，继续 baseline actor（与 baseline 臂全程恒等 I=0）。
- 候选 V4：ci<K 走 baseline actor + NormalAdmittance(15)（导师 §2.1 常开快环标称态）；
  若第 K chunk 起点仍未成功，自 ci=K 起锁存切为 CBF actor 原生动作（去掉 adm 滤波器）；
  若 K 前已成功，则不切换并继续 baseline+adm15（与 adm15 臂全程恒等 I=0）。
- 对照臂 baseline（全程 baseline 原生）、adm15（全程 baseline+NormalAdmittance(15)）。
全部 4 臂统一跑满 100 chunks（400 env steps）不早停，success 为全程 is_success 累计锁存。
"""
K = 20
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
OFFSET_DX = 0.01
SALT = "v2_dev_eval_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]

PT_SEED0 = 763000
PT_N = 200
PT_BLOCK = "PT_TRAIN_763000_763199"

ARMS = ["baseline", "adm15", "V1", "V4"]
CANDIDATES = ["V1", "V4"]
UNSwitched_REF_ARM = {"V1": "baseline", "V4": "adm15"}

M_CAND = 2
BONF_ALPHA = 0.05
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_CAND))        # 1.25
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_CAND))  # 98.75

G1_BASE_GAIN = 0.02
G1_ADM_GAIN = 0.05
G1_EASY_MIN = 0.92
G2_HARD_MIN = 0.25


def assert_pt_seed(seed):
    s = int(seed)
    if 81000 <= s <= 81199 or 79500 <= s <= 79599:
        raise ValueError(f"dev/sealed forbidden: {s}")
    if not (PT_SEED0 <= s < PT_SEED0 + PT_N):
        raise ValueError(f"outside PT seed range [{PT_SEED0},{PT_SEED0 + PT_N - 1}]: {s}")
    return True


def expected_ps(seed):
    assert_pt_seed(seed)
    return POLICY_SEEDS[(int(seed) - PT_SEED0) % 5]


def controller_for_chunk(arm, ci, switched, K_gate):
    """返回 (use_cbf_actor, use_adm_filter) 纯函数；switched 为调用方在进入 ci==K 时一次性锁存的布尔。"""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm == "baseline":
        return False, False
    if arm == "adm15":
        return False, True
    use_cbf = bool(switched) if int(ci) >= int(K_gate) else False
    if arm == "V1":
        return use_cbf, False
    # arm == "V4": 切到 CBF 后去掉 adm 滤波；未切换时保持 baseline+adm15
    return use_cbf, (not use_cbf)


def candidate_gate_flags(hard_rec, easy_ret, succ_v, succ_base, succ_adm, dfti_bonf_ci, dms_bonf_ci):
    """返回命名字典，避免位置解包歧义。CI 参数均为二元 [lo, hi]（Bonf97.5%）。"""
    g1_basic_ok = bool(easy_ret >= G1_EASY_MIN and succ_v >= succ_base + G1_BASE_GAIN - 1e-12)
    g1_adm_item_ok = bool(succ_v >= succ_adm + G1_ADM_GAIN - 1e-12)
    g2_ok = bool(hard_rec >= G2_HARD_MIN)
    pass_g12_full = bool(g1_basic_ok and g1_adm_item_ok and g2_ok)
    pass_full = bool(pass_g12_full and dfti_bonf_ci[1] < 0 and dms_bonf_ci[1] < 0)
    return dict(g1_basic_ok=g1_basic_ok, g1_adm_item_ok=g1_adm_item_ok, g2_ok=g2_ok,
                pass_g12_full=pass_g12_full, pass_full_feas=pass_full)
