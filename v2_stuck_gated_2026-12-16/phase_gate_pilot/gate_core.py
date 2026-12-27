"""Physical Phase/Stall-Gated Dual-Expert Latent Routing — 纯 CPU 门控逻辑与冻结常量（无 torch/env 依赖）。

核心原则：
- 门触发只使用因果物理量（已完成 chunk 的索引 ci、每步平均接触力 f_mean[N]、每步 EEF 位移 disp_mm[mm/step]），
  不使用 `is_success` 特权真值做触发判定，不使用任何学习分类器，不做 w 空间线性插值。
- 切换在 chunk 起点（动作生成之前）判定一次并锁存（latch 不回翻）。
- 所有臂统一跑满 MAX_CHUNKS=100 chunks（400 env steps）不早停，success 为全程 is_success OR 锁存。
- 未切换候选与 baseline 严格同轨迹（I=0）；任一已切换候选的前 switch_ci 个 chunk 与 baseline 逐字段恒等。
"""
K = 20  # 历史对照参考值（本实验候选不使用固定 K 超时切换）
ACT = 4
DT = 0.05
MAX_CHUNKS = 100
OFFSET_DX = 0.01
SALT = "v2_dev_eval_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]

PG_SEED0 = 763200
PG_N = 200
PG_BLOCK = "PG_TRAIN_763200_763399"

ARMS = ["baseline", "CBF_t0", "ContactGate", "StallGate"]
CANDIDATES = ["ContactGate", "StallGate"]
REF_I0_ARM = {"ContactGate": "baseline", "StallGate": "baseline"}

# ContactGate：接触相位门。前 K_MIN_CONTACT chunk 内不触发；最近 W_CONTACT 个已完成 chunk 的平均 f_mean >= F_CONTACT 即触发。
K_MIN_CONTACT = 8
W_CONTACT = 2
F_CONTACT = 0.8

# StallGate：力-停滞卡阻门（含兜底超时）。ci>=K_FALLBACK_STALL 必触发；或 ci>=K_MIN_STALL 且最近 W_STALL 个已完成 chunk
# 的平均 f_mean >= F_STALL 且平均 disp_mm < D_STALL 时触发。
K_MIN_STALL = 20
W_STALL = 3
F_STALL = 2.0
D_STALL = 0.5
K_FALLBACK_STALL = 50

# 统计族与门参数
M_CAND = 2
ALPHA = 0.05
LO_BONF = 100.0 * (ALPHA / (2 * M_CAND))        # 1.25  (Bonf M=2 97.5% CI)
HI_BONF = 100.0 * (1.0 - ALPHA / (2 * M_CAND))  # 98.75
MS_NI_DELTA = 0.5       # MS_peak 非劣点界（N），次级参考指标
EASY_RET_FLOOR = 0.94   # 标称 easy 保留率点下限（次级参考/联合条件）

GATE_CONSTANTS = dict(
    K_MIN_CONTACT=K_MIN_CONTACT, W_CONTACT=W_CONTACT, F_CONTACT=F_CONTACT,
    K_MIN_STALL=K_MIN_STALL, W_STALL=W_STALL, F_STALL=F_STALL, D_STALL=D_STALL,
    K_FALLBACK_STALL=K_FALLBACK_STALL,
)


def assert_pg_seed(seed):
    s = int(seed)
    if isinstance(seed, bool) or int(s) != seed:
        raise ValueError(f"non-integer seed: {seed}")
    if 81000 <= s <= 81199 or 79500 <= s <= 79599:
        raise ValueError(f"dev/sealed forbidden: {s}")
    if not (PG_SEED0 <= s < PG_SEED0 + PG_N):
        raise ValueError(f"outside PG seed range [{PG_SEED0},{PG_SEED0 + PG_N - 1}]: {s}")
    return True


def expected_ps(seed):
    assert_pg_seed(seed)
    return POLICY_SEEDS[(int(seed) - PG_SEED0) % len(POLICY_SEEDS)]


def trigger_condition_met(arm, ci, chunks_hist, gate_constants=None):
    """纯物理触发条件（不含锁存状态）。chunks_hist 为已完成 chunk 列表，每项为
    [ci, eef_z, disp_mm, f_mean, succeeded] 或至少前 4 元可索引的序列。ci 为即将开始的 chunk 索引。"""
    gc = GATE_CONSTANTS if gate_constants is None else gate_constants
    ci = int(ci)
    if arm not in CANDIDATES:
        return False
    if arm == "ContactGate":
        w = int(gc["W_CONTACT"])
        if ci < int(gc["K_MIN_CONTACT"]) or len(chunks_hist) < w:
            return False
        f_bar = sum(float(chunks_hist[j][3]) for j in range(len(chunks_hist) - w, len(chunks_hist))) / w
        return bool(f_bar >= float(gc["F_CONTACT"]))
    # arm == "StallGate"
    if ci >= int(gc["K_FALLBACK_STALL"]):
        return True
    w = int(gc["W_STALL"])
    if ci < int(gc["K_MIN_STALL"]) or len(chunks_hist) < w:
        return False
    f_bar = sum(float(chunks_hist[j][3]) for j in range(len(chunks_hist) - w, len(chunks_hist))) / w
    d_bar = sum(float(chunks_hist[j][2]) for j in range(len(chunks_hist) - w, len(chunks_hist))) / w
    return bool(f_bar >= float(gc["F_STALL"]) and d_bar < float(gc["D_STALL"]))


def update_switched(arm, ci, chunks_hist, switched, gate_opts=None):
    """锁存状态更新：一旦 switched=True 永不回翻；参考臂永不切换。
    gate_opts 仅用于冒烟纯软件分支覆盖测试（disable_switch / force_trigger_ci），正式运行为 None。"""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm not in CANDIDATES:
        return False
    if switched:
        return True
    opts = gate_opts or {}
    if opts.get("disable_switch", False):
        return False
    if opts.get("force_trigger_ci") is not None:
        return bool(int(ci) >= int(opts["force_trigger_ci"]))
    return trigger_condition_met(arm, ci, chunks_hist, opts.get("gate_constants"))


def use_cbf_for_arm(arm, switched):
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm == "baseline":
        return False
    if arm == "CBF_t0":
        return True
    return bool(switched)


def candidate_primary_flags(succ_ci_bonf, easy_ret, d_easy_vs_cbf_ci_bonf, dfti_bonf_ci, dms_bonf_ci):
    """预注册层级固定顺序（fixed-sequence）主门裁决，返回命名布尔字典：
    第 1 步：相对 baseline 的 Δsucc Bonf(M=2)97.5% CI 下界 > 0；
    第 2 步（仅第 1 步过后计入）：baseline-easy 子集上候选相对 CBF_t0 的 easy_ret 配对差 Bonf97.5% CI 下界 > 0 且 easy_ret >= 0.94。
    次级参考：FTI 显著降载（CI 上界<0）与 MS_peak 非劣（CI 上界 < MS_NI_DELTA）。
    参数 CI 均为二元序列 [lo, hi]。调用方须显式传入全部值，避免元组位置解包歧义。"""
    step1_succ = bool(succ_ci_bonf[0] > 0.0)
    step2_easy = bool(d_easy_vs_cbf_ci_bonf[0] > 0.0 and float(easy_ret) >= EASY_RET_FLOOR)
    pass_primary_pareto = bool(step1_succ and step2_easy)
    fti_sig = bool(dfti_bonf_ci[1] < 0.0)
    ms_ni_ok = bool(dms_bonf_ci[1] < MS_NI_DELTA)
    return dict(step1_succ_vs_base=step1_succ, step2_easy_vs_cbf_and_floor=step2_easy,
                pass_primary_pareto=pass_primary_pareto, fti_sig_vs_base=fti_sig, ms_ni_ok_vs_base=ms_ni_ok)
