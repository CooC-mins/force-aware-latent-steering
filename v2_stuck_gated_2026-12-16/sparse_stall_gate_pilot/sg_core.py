"""Sparse Phase-Stall Physical Gate — 纯 CPU 门控逻辑与冻结常量（无 torch/env 依赖）。

核心原则：
- 唯一确证候选 `PhaseStallGate`：触发只用因果物理量（chunk 索引 ci、已完成 chunk 的 EEF 高度 z=eef_z_round6、
  平均接触力 f_mean_round4[N]），严禁读取 `is_success`/`succeeded`（下标 4）或任何真值标签；无学习分类器、无 w 插值、无固定超时兜底。
- 参考定时切换臂 `Timer20`：纯 chunk 索引 ci>=TIMER_K(=20) 无条件锁存切 CBF（预注册描述性参照，非确证候选，不使用 is_success）。
- 切换在 chunk 起点（动作生成之前）判定一次并锁存（latch 不回翻）。
- 所有臂统一跑满 MAX_CHUNKS=100 chunks（400 env steps）不早停，success 为全程 is_success OR 锁存。
- `PhaseStallGate` 未切换时整段轨迹与 baseline 严格 I=0；已切换（含 Timer20）时前 switch_ci 个 chunk 与 baseline 完全相等。
"""
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
OFFSET_DX = 0.01
SALT = "v2_dev_eval_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]

SG_SEED0 = 763400
SG_N = 200
SG_BLOCK = "SG_TRAIN_763400_763599"

ARMS = ["baseline", "CBF_t0", "PhaseStallGate", "Timer20"]
CANDIDATES = ["PhaseStallGate"]          # 唯一确证候选（M=1）
REF_SWITCH_ARMS = ["Timer20"]            # 预注册描述性参照切换臂（不计入主门多重性）

# PhaseStallGate：相位/停滞物理门（无固定 K 兜底）。
# ci>=K_MIN_STALL 且最近 W_STALL 个已完成 chunk 的平均 f_mean >= F_STALL(N) 且高度 z 极差 (max-min) <= Z_RANGE_STALL(m)。
K_MIN_STALL = 20
W_STALL = 8
F_STALL = 2.0
Z_RANGE_STALL = 0.015
TIMER_K = 20

# 统计族与门参数：1 个确证候选 + fixed-sequence 两步层级检验，FWER alpha=0.05（每步用普通 95% CI 即 M=1）
M_CAND = 1
ALPHA = 0.05
LO_95 = 2.5
HI_95 = 97.5
MS_NI_DELTA = 0.5
EASY_RET_FLOOR = 0.94

GATE_CONSTANTS = dict(
    K_MIN_STALL=K_MIN_STALL, W_STALL=W_STALL, F_STALL=F_STALL,
    Z_RANGE_STALL=Z_RANGE_STALL, TIMER_K=TIMER_K,
    EASY_RET_FLOOR=EASY_RET_FLOOR, MS_NI_DELTA=MS_NI_DELTA,
)


def assert_sg_seed(seed):
    s = int(seed)
    if isinstance(seed, bool) or int(s) != seed:
        raise ValueError(f"non-integer seed: {seed}")
    if 81000 <= s <= 81199 or 79500 <= s <= 79599:
        raise ValueError(f"dev/sealed forbidden: {s}")
    if not (SG_SEED0 <= s < SG_SEED0 + SG_N):
        raise ValueError(f"outside SG seed range [{SG_SEED0},{SG_SEED0 + SG_N - 1}]: {s}")
    return True


def expected_ps(seed):
    assert_sg_seed(seed)
    return POLICY_SEEDS[(int(seed) - SG_SEED0) % len(POLICY_SEEDS)]


def trigger_condition_met(arm, ci, chunks_hist, gate_constants=None):
    """纯物理触发条件（不含锁存状态）。chunks_hist 为已完成 chunk 列表，每项格式为
    [ci, eef_z_round6, disp_mm_round4, f_mean_round4, succeeded_bool]，门只读取下标 0/1/3（本实现仅用 1 与 3 和 ci）。
    返回 Python bool。调用方负责在动作生成前以 ci 与已完成历史调用。"""
    gc = GATE_CONSTANTS if gate_constants is None else gate_constants
    ci = int(ci)
    if arm == "Timer20":
        return bool(ci >= int(gc["TIMER_K"]))
    if arm != "PhaseStallGate":
        return False
    w = int(gc["W_STALL"])
    if ci < int(gc["K_MIN_STALL"]) or len(chunks_hist) < w:
        return False
    win = chunks_hist[len(chunks_hist) - w:]
    f_bar = sum(float(c[3]) for c in win) / w
    zs = [float(c[1]) for c in win]
    z_range = max(zs) - min(zs)
    return bool(f_bar >= float(gc["F_STALL"]) and z_range <= float(gc["Z_RANGE_STALL"]))


def update_switched(arm, ci, chunks_hist, switched, gate_opts=None):
    """锁存状态更新：一旦 switched=True 永不回翻；baseline/CBF_t0 永不切换。
    gate_opts（disable_switch / force_trigger_ci / gate_constants）仅作用于确证候选 PhaseStallGate，
    用于冒烟纯软件分支覆盖测试，正式运行为 None；参照臂 Timer20 不受测试覆盖参数影响，恒按 TIMER_K 触发。"""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm in ("baseline", "CBF_t0"):
        return False
    if switched:
        return True
    if arm == "PhaseStallGate":
        opts = gate_opts or {}
        if opts.get("disable_switch", False):
            return False
        if opts.get("force_trigger_ci") is not None:
            return bool(int(ci) >= int(opts["force_trigger_ci"]))
        return trigger_condition_met(arm, ci, chunks_hist, opts.get("gate_constants"))
    # arm == "Timer20"（参照定时切换，不受 gate_opts 干扰）
    return trigger_condition_met("Timer20", ci, chunks_hist, None)


def use_cbf_for_arm(arm, switched):
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm == "baseline":
        return False
    if arm == "CBF_t0":
        return True
    return bool(switched)


def candidate_primary_flags(succ_ci_95, easy_ret, d_easy_vs_cbf_ci_95, dfti_ci_95, dms_ci_95):
    """预注册 fixed-sequence 层级主门裁决（唯一候选 M=1，每步 95% CI，FWER alpha=0.05）：
    第 1 步：相对 baseline 的 Δsucc 95% CI 下界 > 0；
    第 2 步（仅第 1 步过后计入）：baseline-easy 子集上候选相对 CBF_t0 的 easy_ret 配对差 95% CI 下界 > 0 且 easy_ret >= 0.94。
    次级参考（不改判主门）：FTI 显著降载（d_fti 95% CI 上界<0）与 MS_peak 非劣（d_ms 95% CI 上界 < MS_NI_DELTA）。
    参数 CI 均为二元序列 [lo, hi]。调用方须显式以关键字传入全部值，避免元组位置解包歧义。"""
    step1_succ = bool(succ_ci_95[0] > 0.0)
    step2_easy = bool(d_easy_vs_cbf_ci_95[0] > 0.0 and float(easy_ret) >= EASY_RET_FLOOR)
    pass_primary_pareto = bool(step1_succ and step2_easy)
    fti_sig = bool(dfti_ci_95[1] < 0.0)
    ms_ni_ok = bool(dms_ci_95[1] < MS_NI_DELTA)
    return dict(step1_succ_vs_base=step1_succ, step2_easy_vs_cbf_and_floor=step2_easy,
                pass_primary_pareto=pass_primary_pareto, fti_sig_vs_base=fti_sig, ms_ni_ok_vs_base=ms_ni_ok)
