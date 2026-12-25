"""Gap 3 腕力传感器闭环消融：纯 CPU 可单测的常量、seed 守卫、R1c 仿射校准与指标函数。"""
import numpy as np

ACT = 4
DT = 0.05
MAX_CHUNKS = 100
POSTK_METRIC_START = 20      # 跨臂统一 post-K 力峰值统计窗口起点（与 R2 自选 K 无关，口径清晰）
OFFSET_DX = 0.01
SALT = "v2_dev_eval_v1"
W_SALT = "v2_gate_search_v1_w"
SENSOR_SALT = "v2_gap3_wrist_sensor_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]

# W1 训练段腕力数据采集（与 GateSearch v1 train_episodes.jsonl 完全相同的 500 个训练 seed）
TRAIN_SEED0 = 760000
TRAIN_N = 500

# W3 闭环正式评测段（全新未用扩展段，40/ps）
EVAL_SEED0 = 761200
EVAL_N = 200

# 传感器冻结超参（control_freq=20 → delay_steps=1 精确 50ms）
SENSOR_PARAMS = dict(
    f_noise_std=0.5, t_noise_std=0.03,
    bias_f_std=0.8, bias_t_std=0.03,
    delay_steps=1, tare_settle_samples=1,  # 在标准初始 env.step(0) 后单点基准 tare_now=True，不增加任何物理步
)

K_FIXED = 20
TAU_FIXED = 0.7            # Exact-GS 与 R1c 用原冻结分类器 cl_config 的 K=20, tau=0.7

# 主门（2 个腕力传感臂 R1c、R2 各作 co-primary 端点，Bonferroni M=2）
BONF_ALPHA = 0.05
M_ARMS = 2
LO_Q = 100.0 * (BONF_ALPHA / (2 * M_ARMS))        # 1.25
HI_Q = 100.0 * (1.0 - BONF_ALPHA / (2 * M_ARMS))  # 98.75
EASY_RET_GATE = 0.92

GATE_ARMS = ["Exact-GS", "R1c", "R2"]
ALL_ARMS = ["Baseline", "Exact-GS", "R1c", "R2"]

CLF_SHA16_EXPECTED = "01adb296e47f5134"
FEAT_SHA16_EXPECTED = "904b17d1d4596a40"


def assert_train_seed(seed):
    s = int(seed)
    if 79500 <= s <= 79599 or 81000 <= s <= 81199:
        raise ValueError(f"forbidden dev/sealed seed {s}")
    if not (TRAIN_SEED0 <= s < TRAIN_SEED0 + TRAIN_N):
        raise ValueError(f"outside W1 training seed range: {s}")
    return True


def assert_eval_seed(seed):
    s = int(seed)
    if 79500 <= s <= 79599 or 81000 <= s <= 81199:
        raise ValueError(f"forbidden dev/sealed seed {s}")
    if not (EVAL_SEED0 <= s < EVAL_SEED0 + EVAL_N):
        raise ValueError(f"outside W3 eval seed range [{EVAL_SEED0},{EVAL_SEED0+EVAL_N-1}]: {s}")
    return True


def expected_ps_train(seed):
    assert_train_seed(seed)
    return POLICY_SEEDS[(int(seed) - TRAIN_SEED0) % 5]


def expected_ps_eval(seed):
    assert_eval_seed(seed)
    return POLICY_SEEDS[(int(seed) - EVAL_SEED0) % 5]


def fit_affine(w_vals, exact_vals):
    """最小二乘拟合 exact ≈ a * wrist + b；返回 (a, b)，要求斜率 a > 0。"""
    a, b = np.polyfit(np.asarray(w_vals, dtype=np.float64), np.asarray(exact_vals, dtype=np.float64), 1)
    a, b = float(a), float(b)
    assert np.isfinite(a) and np.isfinite(b) and a > 0, f"non-positive/non-finite affine slope: {a}, {b}"
    return a, b


def apply_affine(x, a, b):
    return float(a * float(x) + b)


def arm_wrist_features(feat_chunks_wrist_raw, arm, K_used, calib):
    """输入原始腕力 chunk 字典列表（含 f_mean=wf_mean, f_max=wf_max, 及其他字段）。
    对 R2 返回原样腕力特征字典（前 K_used）；对 R1c 用 calib 的 (a,b) 替换 f_mean/f_max；Exact-GS 不用此函数。"""
    out = []
    for c in feat_chunks_wrist_raw[:K_used]:
        d = dict(c)
        if arm == "R1c":
            d["f_mean"] = apply_affine(c["f_mean"], calib["a_mean"], calib["b_mean"])
            d["f_max"] = apply_affine(c["f_max"], calib["a_max"], calib["b_max"])
        elif arm == "R2":
            pass
        else:
            raise ValueError(f"unknown wrist arm {arm}")
        out.append(d)
    return out


def force_rate(ep):
    dur = int(ep["n_chunks"]) * ACT * DT
    return float(ep["oe_fti"]) / dur if dur > 0 else 0.0


def wrist_pass_bool(easy_ret, dfti_ci_bonf, drate_ci_bonf):
    """ci_bonf 参数均为二元 [下界, 上界]。"""
    return bool(easy_ret >= EASY_RET_GATE and dfti_ci_bonf[1] < 0 and drate_ci_bonf[1] < 0)
