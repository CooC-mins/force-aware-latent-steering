"""Controlled-OE-DSRL B1（终路线锁定）纯 CPU 核心常量、门控、惩罚函数与预检/主门裁决规则。

终路线锁定纪律（2026-12-27 用户批准）：
- 新专家 `CBF_v2` 从指定 `ps` 的 `baseline_240k` 暖启动微调，奖励惩罚只在 `ActionChunkWrapper` 内层逐 env step
  读取 `EnvForceExtractor` 的 `oe_sum_pegenv` 计算有界 Huber 超额惩罚（单步绝对值严格封顶）。
- 旧 `fixed_force_penalty` 权重（本包称 `CBF_old` / `Indep-DSRL`）存在 Q11/Q12 勘误，仅作独立盆地参照臂，不称力正则专家。
- 主门固定顺序层级检验（FWER alpha=0.05，免 Bonf）：先测 `CBF_v2_t0`（单策略从头跑），仅当其不过时才测 `Route_v2`（物理门路由）。
本模块不 import torch / mujoco，供单测、离线预检与分析脚本共用。
"""
import math

ACT = 4
DT = 0.05
MAX_CHUNKS = 100
SALT = "v2_dev_eval_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]
NUT_ADR = 9

# B1 pilot：只训 ps=1 的 CBF_v2，因此正式评测 200 局全部固定 policy_seed=B1_PS，与所训模型严格对应
B1_PS = 1
B1_N = 200
B1_R1_SEED0 = 763600
B1_R1_BLOCK = "B1_R1_TRAIN_763600_763799"
B1_R2_SEED0 = 764800           # 预留第 2 轮全新评测段（本轮不跑，严禁复用第 1 轮段）
B1_OFFSET_DX = 0.01            # +10mm 正式评测偏移

# 预检专用训练段种子（0mm 标称环境、baseline 策略跑力轨迹，非正式验证数据，绝不进 dev/sealed）
PRECHECK_SEED0 = 760100
PRECHECK_N = 48                # 760100–760147

ARMS = ["baseline", "CBF_v2_t0", "Route_v2", "CBF_old_t0"]
# 固定顺序确证候选：CBF_v2_t0 优先；Route_v2 仅在前者未过主门时才进入确证检验
FIXED_SEQ_CANDIDATES = ["CBF_v2_t0", "Route_v2"]
REF_ARMS = ["baseline", "CBF_old_t0"]

# Route_v2 门常量：与 SG 冻结 PhaseStallGate 完全相同（不在 CBF_v2 数据上调门，零学习、无兜底、不读 is_success）
K_MIN_STALL = 20
W_STALL = 8
F_STALL = 2.0
Z_RANGE_STALL = 0.015

EASY_RET_FLOOR = 0.94
MS_NI_DELTA = 0.5
ALPHA = 0.05
LO_95 = 2.5
HI_95 = 97.5

# 预检确定性二选一候选惩罚参数（在预检运行前已冻结于本文件；选 A 优先，A 不过才看 B，都不过则 PRECHECK 失败不训练）
PRECHECK_CONFIGS = [
    dict(name="A", F_TH=4.0, DELTA=4.0, BETA=0.04, PEN_CAP=0.6),
    dict(name="B", F_TH=3.0, DELTA=4.0, BETA=0.06, PEN_CAP=0.8),
]
PRECHECK_BANDS = dict(
    viol_rate_lo=0.02,
    viol_rate_hi=0.25,
    easy_pen_ratio_max=0.08,
    fail_succ_pen_ratio_min=3.0,
)

# B1 正式暖启动训练超参（写死，正式训练须与 b1_meta / PREREG 一致）
TRAIN_HYPER = dict(
    n_prefill_sb3=10000,        # SB3 num_timesteps 单位（=1 个 4 步 chunk 转移；4 envs 下 2500 vec steps）
    burnin_grad_steps=1500,     # critic-only burn-in 梯度步数（冻结 actor 与 ent_coef 的 step）
    n_additional_sb3=25000,     # 联合微调新增 num_timesteps 数（≈2.6h GPU）
    actor_lr=1e-4,
    critic_lr=3e-4,
    batch_size=256,
    n_envs=4,                  # 显式锁定 4 个并行 env（覆盖 dsrl_square.yaml 默认 n_envs=1，避免 25k 步放大 4 倍训练更新）
    ent_coef_mode="auto_keep_loaded",
)


def assert_not_dev_sealed(s):
    if 79500 <= s <= 79599 or 81000 <= s <= 81199:
        raise ValueError(f"dev/sealed forbidden seed: {s}")


def assert_b1_eval_seed(seed, seed0=B1_R1_SEED0, n=B1_N):
    s = int(seed)
    if isinstance(seed, bool) or int(s) != seed:
        raise ValueError(f"non-integer seed: {seed}")
    assert_not_dev_sealed(s)
    if not (seed0 <= s < seed0 + n):
        raise ValueError(f"outside B1 eval seed range [{seed0},{seed0+n-1}]: {s}")
    return True


def expected_b1_ps(seed, seed0=B1_R1_SEED0):
    assert_b1_eval_seed(seed, seed0)
    return B1_PS


def assert_precheck_seed(seed):
    s = int(seed)
    assert_not_dev_sealed(s)
    if not (PRECHECK_SEED0 <= s < PRECHECK_SEED0 + PRECHECK_N):
        raise ValueError(f"outside precheck seed range: {s}")
    return True


def huber_step_penalty(f_val, f_th, delta, beta, pen_cap):
    """单 env step 有界 Huber 超额惩罚（返回 <=0 的 float，绝对值严格 <= pen_cap）：
    x = max(0, F - F_TH)；h(x) = x^2/(2*delta) (x<=delta) 否则 (x - delta/2)；pen = max(-pen_cap, -beta*h(x))。
    调用方须传入校验过的常数（delta>0, beta>=0, pen_cap>0, f_th>=0）。不读任何 is_success。"""
    f = float(f_val)
    if not math.isfinite(f):
        raise ValueError(f"non-finite force input: {f_val}")
    assert delta > 0 and beta >= 0 and pen_cap > 0 and f_th >= 0
    x = max(0.0, f - float(f_th))
    h = (x * x / (2.0 * float(delta))) if x <= float(delta) else (x - 0.5 * float(delta))
    return float(max(-float(pen_cap), -float(beta) * h))


def model_kind_for_arm(arm, switched):
    if arm == "baseline":
        return "base"
    if arm == "CBF_v2_t0":
        return "new_cbf"
    if arm == "CBF_old_t0":
        return "old_cbf"
    if arm == "Route_v2":
        return "new_cbf" if switched else "base"
    raise ValueError(f"unknown arm: {arm}")


def trigger_route_v2(ci, chunks_hist, gate_constants=None):
    """Route_v2 纯物理触发条件（PhaseStallGate 同参数）：只读下标 1 (eef_z) 与 3 (f_mean)，绝不读下标 4。"""
    gc = dict(K_MIN_STALL=K_MIN_STALL, W_STALL=W_STALL, F_STALL=F_STALL, Z_RANGE_STALL=Z_RANGE_STALL) \
        if gate_constants is None else gate_constants
    ci = int(ci)
    w = int(gc["W_STALL"])
    if ci < int(gc["K_MIN_STALL"]) or len(chunks_hist) < w:
        return False
    win = chunks_hist[len(chunks_hist) - w:]
    f_bar = sum(float(c[3]) for c in win) / w
    zs = [float(c[1]) for c in win]
    return bool(f_bar >= float(gc["F_STALL"]) and (max(zs) - min(zs)) <= float(gc["Z_RANGE_STALL"]))


def update_switched(arm, ci, chunks_hist, switched, gate_opts=None):
    """锁存更新：仅 Route_v2 可切换；其余三臂恒 False。gate_opts（disable_switch / force_trigger_ci）仅供冒烟纯软件覆盖测试。"""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm != "Route_v2":
        return False
    if switched:
        return True
    opts = gate_opts or {}
    if opts.get("disable_switch", False):
        return False
    if opts.get("force_trigger_ci") is not None:
        return bool(int(ci) >= int(opts["force_trigger_ci"]))
    return trigger_route_v2(ci, chunks_hist, opts.get("gate_constants"))


def candidate_flags(cand_name, succ_ci_95, easy_ret, d_easy_vs_cbf_v2_ci_95, dfti_ci_95, dms_ci_95, tested_in_sequence=True):
    """固定顺序层级主门布尔值。
    - CBF_v2_t0：Step1 d_succ CI 下界>0；Step2 easy_ret>=0.94。
    - Route_v2：Step1 d_succ CI 下界>0；Step2 easy_ret>=0.94 且 base-easy 子集上对 CBF_v2_t0 的 d_easy CI 下界>0。
    tested_in_sequence=False 时（因前序候选已通过而按 fixed-sequence 规则未进入检验），所有主门布尔一律 False。"""
    if not tested_in_sequence:
        return dict(tested_in_fixed_sequence=False, step1_succ_vs_base=False,
                    step2_easy_pass=False, pass_primary_pareto=False,
                    fti_sig_vs_base=bool(dfti_ci_95[1] < 0.0), ms_ni_ok_vs_base=bool(dms_ci_95[1] < MS_NI_DELTA))
    step1 = bool(succ_ci_95[0] > 0.0)
    if cand_name == "CBF_v2_t0":
        step2 = bool(float(easy_ret) >= EASY_RET_FLOOR)
    elif cand_name == "Route_v2":
        step2 = bool(float(easy_ret) >= EASY_RET_FLOOR and d_easy_vs_cbf_v2_ci_95[0] > 0.0)
    else:
        raise ValueError(f"{cand_name} is not a fixed-sequence candidate")
    return dict(tested_in_fixed_sequence=True, step1_succ_vs_base=step1,
                step2_easy_pass=step2, pass_primary_pareto=bool(step1 and step2),
                fti_sig_vs_base=bool(dfti_ci_95[1] < 0.0), ms_ni_ok_vs_base=bool(dms_ci_95[1] < MS_NI_DELTA))


def select_penalty_config(traces, configs=PRECHECK_CONFIGS, bands=PRECHECK_BANDS):
    """对预检记录的 per-env-step force 与 task reward 序列纯离线评估 A/B 候选并确定性选择。
    traces 元素为 dict(f=[float]*400, r_task=[float]*400, success=bool)，长度 N 全部有效。返回 (selected_cfg_or_None, stats_dict)。"""
    assert len(traces) > 0
    per_cfg = []
    for cfg in configs:
        f_th, delta, beta, cap = float(cfg["F_TH"]), float(cfg["DELTA"]), float(cfg["BETA"]), float(cfg["PEN_CAP"])
        all_f = []
        succ_p, fail_p, succ_t = [], [], []
        max_abs_pen = 0.0
        for tr in traces:
            fs = tr["f"]
            rs = tr["r_task"]
            assert len(fs) == len(rs) and len(fs) > 0
            pens = [huber_step_penalty(f, f_th, delta, beta, cap) for f in fs]
            all_f.extend(float(f) for f in fs)
            p_sum = sum(pens)
            max_abs_pen = max(max_abs_pen, max(abs(p) for p in pens))
            t_abs = abs(sum(float(r) for r in rs))
            if tr["success"]:
                succ_p.append(abs(p_sum))
                succ_t.append(t_abs)
            else:
                fail_p.append(abs(p_sum))
        n_steps = len(all_f)
        viol_rate = sum(1 for f in all_f if f > f_th) / n_steps
        mean_succ_p = sum(succ_p) / len(succ_p) if succ_p else 0.0
        mean_fail_p = sum(fail_p) / len(fail_p) if fail_p else 0.0
        mean_succ_t = sum(succ_t) / len(succ_t) if succ_t else 0.0
        easy_ratio = (mean_succ_p / mean_succ_t) if mean_succ_t > 1e-9 else float("inf")
        fail_succ_ratio = (mean_fail_p / mean_succ_p) if mean_succ_p > 1e-12 else (float("inf") if mean_fail_p > 0 else 0.0)
        checks = dict(
            viol_in_band=bool(bands["viol_rate_lo"] <= viol_rate <= bands["viol_rate_hi"]),
            easy_pen_ok=bool(easy_ratio <= bands["easy_pen_ratio_max"]),
            fail_concentration_ok=bool(fail_succ_ratio >= bands["fail_succ_pen_ratio_min"]),
            cap_bound_ok=bool(max_abs_pen <= cap + 1e-9),
        )
        passed = all(checks.values())
        per_cfg.append(dict(
            name=cfg["name"], penalty=dict(F_TH=f_th, DELTA=delta, BETA=beta, PEN_CAP=cap),
            n_traces=len(traces), n_success_traces=len(succ_p), n_fail_traces=len(fail_p),
            viol_rate=round(viol_rate, 6), mean_succ_pen_abs=round(mean_succ_p, 5),
            mean_fail_pen_abs=round(mean_fail_p, 5), mean_succ_task_pen_abs=round(mean_succ_t, 3),
            easy_pen_ratio=round(easy_ratio, 6), fail_succ_pen_ratio=round(fail_succ_ratio, 6),
            max_abs_step_pen=round(max_abs_pen, 6), checks=checks, passed=bool(passed),
        ))
    selected = None
    for c in per_cfg:
        if c["passed"]:
            selected = dict(name=c["name"], **c["penalty"])
            break
    return selected, dict(bands=bands, candidates=per_cfg)
