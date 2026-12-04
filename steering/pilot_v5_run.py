#!/usr/bin/env python3
"""Steering Pilot v5 执行单（预注册锁定版）— 唯一改动：steering 参数跨 iter EMA 阻尼。

依据 v4a 归档（steering_pilot_v4a_summary.md，tag pilot-v4a-archive）：
spike 出现在 critic 仍赢 naive 的 iter（iter1 最佳 0.826 / iter4 0.991），critic 崩坏在 spike 之后
→ 振荡主通道 = 批量 steering 更新本身，critic 噪声非必要条件。正中预注册分支
「critic 稳但 spike 仍在 → v5 steering 更新阻尼」。

唯一改动（归因干净）：独立 EMA network（β=0.5，每 iter 一次 θ_ema ← 0.5θ_ema + 0.5θ_raw）；
raw network 正常训练（Adam 状态不动，EMA 不覆盖在训网络——避免动量/二阶矩失配）；
rollout 与 eval 一律用 EMA network；日志同记 raw/EMA 参数范数。
其余全部照 v4a：critic 配置（400 steps/minibatch 8192/cap 800 FIFO/warmup/固定 val）、tr=0.25、
λ 规则、停止规则、三段 seeds、paired 协议、硬上限 3.5h。

mid-eval 调整（DS 定稿）：mid@5 升 100 paired seeds（反转主证据）；mid@10/15 取消。
反转判据写死：Δfti_final 比 Δfti_mid@5 恶化 >1N，或 Δsuccess_final 比 mid@5 差 >3pp。
A₄ 严格性注记：A≤5.2 是严线；若 A 落在 5.2–7 且 spike 频率下降、单步反转消失，
判「部分改善」交人工看轨迹，不机械判死（此条预注册写入，非事后开口子）。
success 口径：只写「点估计未明显下降」，禁写非劣成立。

PILOT_V5_SMOKE=1 仅用于启动前自检（缩规模）；正式运行不设此变量。
"""
import os, sys, json, time, math, copy, hashlib, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch
import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)

from steering.train_m0 import build_stack, M0Config
from steering.cost_critic import AdaptiveLagrangian
from steering.pilot_run import check_paired_stops, paired_diff, eval_stats  # D1 修复版配对规则

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
DT = 0.05
OVER_T = [1.0, 2.0, 5.0, 10.0]
DX, NUT_ADR = 0.01, 9

# ================= 预注册锁定常数（v5：唯一改动=EMA） =================
if os.environ.get("PILOT_V5_SMOKE") == "1":
    OUTDIR = "steering_pilot_v5_smoke"
    N_ITERS, TRAIN_EPS = 1, 1
    EVAL_SEEDS = [60000]
    WARMUP_SEEDS = [61000, 61001]
    MID_EVAL_SEEDS, MID_ITERS = [], set()
    CRITIC_STEPS_PER_ITER, CRITIC_MINIBATCH, STEERING_UPDATES = 10, 64, 5
    TIME_CAP_S = 3600
else:
    OUTDIR = "steering_pilot_v5_2026-12-04"
    N_ITERS, TRAIN_EPS = 17, 50          # 计时核算：eval 段 300 eps（pre+mid@5 100+post），train 段 1050 eps；18 iter 预测 3.66h>3.5h → 砍到 17（预测 3.27h）
    EVAL_SEEDS = [60000 + i for i in range(100)]
    WARMUP_SEEDS = [61000 + i for i in range(100)]
    MID_EVAL_SEEDS = EVAL_SEEDS          # mid@5 升 100 paired（反转主证据）
    MID_ITERS = {5}                      # mid@10/15 取消（DS 定稿）
    CRITIC_STEPS_PER_ITER, CRITIC_MINIBATCH, STEERING_UPDATES = 400, 8192, 100
    TIME_CAP_S = 3.5 * 3600
EMA_BETA = 0.5                # v5 唯一改动：θ_ema ← (1−β)θ_ema + β·θ_raw，每 iter 一次
TRUST_REGION = 0.25           # 与 v3 相同，不动
COST_TARGET = 3.61
LAM_LR, LAM_INIT = 0.01, 1.0
LAM_UNRESP_EPS = 1e-9
FTI_VIOLATE = 1.05 * COST_TARGET
LR_CRITIC = LR_STEERING = 3e-4
TORCH_SEED = 0
TRAIN_SEED_BASE = 62000       # 三段不相交：eval 60000 / warmup 61000 / train 62000+
BUFFER_CAP_EPS = 800          # recency FIFO
A_V3 = 10.4                   # v3 FTI 振幅 = 13.8 − 3.4
A_PASS = 5.2                  # v4a 通过线 = 0.5 × A_v3
FTI_SPIKE_AUX = 7.22          # 辅判据 = 2 × 3.61
SOFT_ITER_SKIP_S = 3.05 * 3600
SOFT_MIDEVAL_SKIP_S = 2.9 * 3600
# ==================================================


def log_line(f, rec):
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()


def load_done_seeds(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["ep_seed"])
            except Exception:
                pass
    return done


def offset_sync(env, sim, ep_seed):
    ret = env.reset(seed=ep_seed)
    obs = ret[0] if isinstance(ret, tuple) else ret
    q = sim.data.qpos.copy()
    q[NUT_ADR] += DX
    sim.data.qpos[:] = q
    sim.forward()
    return env.step(np.zeros(7))[0]


def remaining_fti_labels(ep_chunks):
    """精确标签：chunk t 的 remaining oe_fti = DT × 从 chunk t 首子步到 episode 末的 Σ oe_sum。"""
    oe = np.concatenate([c["oe_sum_steps"] for c in ep_chunks])
    rem = oe[::-1].cumsum()[::-1] * DT
    return rem.reshape(len(ep_chunks), -1)[:, 0]


def amplitude_A(fti_list):
    """FTI 振幅判据公式：A = max(FTI_1..k) − min(FTI_1..k)。"""
    return float(max(fti_list) - min(fti_list)) if fti_list else 0.0


def select_val_episodes(pool_seeds):
    """固定验证集：episode 池按 episode 划 20%（ep_seed%5==0），冻结终身。"""
    return sorted(s for s in pool_seeds if s % 5 == 0)


def apply_fifo_cap(buffer, cap):
    """recency FIFO：超过 cap 时丢弃最旧 episode。返回 (buffer, n_dropped)。"""
    dropped = 0
    while len(buffer) > cap:
        buffer.pop(0)
        dropped += 1
    return buffer, dropped


def setup_ema(stack):
    """v5 唯一改动：独立 EMA network。raw 正常训练；rollout/eval 一律用 EMA。"""
    stack["steering_ema"] = copy.deepcopy(stack["steering"])
    stack["wrapper"].steering = stack["steering_ema"]     # rollout/eval 路径改用 EMA
    return stack["steering_ema"]


def ema_update(ema_net, raw_net, beta):
    """每 iter 一次：θ_ema ← (1−β)·θ_ema + β·θ_raw（不碰 raw 的 Adam 状态）。"""
    with torch.no_grad():
        for pe, pr in zip(ema_net.parameters(), raw_net.parameters()):
            pe.mul_(1.0 - beta).add_(pr, alpha=beta)


def param_norm(net):
    with torch.no_grad():
        return float(torch.sqrt(sum(p.pow(2).sum() for p in net.parameters())))


def ema_raw_diff(ema_net, raw_net):
    with torch.no_grad():
        return float(torch.sqrt(sum((pe - pr).pow(2).sum()
                                    for pe, pr in zip(ema_net.parameters(), raw_net.parameters()))))


def reversal_flags(d_mid, d_final):
    """反转判据（写死）：Δfti_final 比 Δfti_mid 恶化 >1N，或 Δsuccess_final 比 mid 差 >3pp。"""
    d_fti_rev = d_final["d_oe_fti"] - d_mid["d_oe_fti"]
    d_succ_rev = d_final["d_success"] - d_mid["d_success"]
    return {"d_fti_final_minus_mid": round(d_fti_rev, 4),
            "d_success_final_minus_mid": round(d_succ_rev, 4),
            "reversal_fti_gt_1N": bool(d_fti_rev > 1.0),
            "reversal_success_gt_3pp": bool(d_succ_rev < -0.03)}


def rollout(stack, ep_seed, collect_chunks):
    """单 episode（+10mm，100 chunks 不早停）。chunk 缓冲含逐底层步 oe_sum（4 值）。"""
    env, sim, reader = stack["env"], stack["sim"], stack["reader"]
    model, wrapper, steering = stack["model"], stack["wrapper"], stack["steering"]
    hcfg = stack["hydra_cfg"]
    MAX_CHUNKS = int(hcfg.env.max_episode_steps / hcfg.act_steps)
    ACT = int(hcfg.act_steps)
    obs = offset_sync(env, sim, ep_seed)
    init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
    obs_b = obs[None, :] if obs.ndim == 1 else obs

    chunks = []
    chunk_labels_c, qs = [], []
    oe_ms_ep, oe_sum_ep = 0.0, 0.0
    contact_steps = 0
    native = False
    first_succ_step = None
    gidx = 0
    for ci in range(MAX_CHUNKS):
        act, _ = model.predict_diffused(obs_b, deterministic=False)
        a_chunk = act[0].reshape(ACT, -1)
        with torch.no_grad():
            q_pair = model.critic_noise(wrapper.last_obs, (wrapper.last_base_noise + wrapper.last_delta).reshape(1, -1))
            q_frozen = float(torch.min(torch.stack(list(q_pair), dim=0), dim=0).values.squeeze())
        c_oe_ms = 0.0
        oe_sum_steps = []
        for si in range(ACT):
            ret = env.step(np.asarray(a_chunk[si], dtype=np.float64))
            obs, _, _, info_i = ret[0], ret[1], ret[2], ret[3]
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            fr = reader.read()
            oe_sum_steps.append(fr["oe_sum"])
            c_oe_ms = max(c_oe_ms, fr["oe_ms"])
            oe_ms_ep = max(oe_ms_ep, fr["oe_ms"])
            oe_sum_ep += fr["oe_sum"]
            if fr["oe_sum"] > 0:
                contact_steps += 1
            if bool(info_i.get('is_success', False)):
                native = True
                if first_succ_step is None:
                    first_succ_step = gidx
            gidx += 1
        chunk_labels_c.append(c_oe_ms)
        qs.append(q_frozen)
        if collect_chunks:
            chunks.append({"obs": wrapper.last_obs.reshape(-1).cpu().numpy().copy(),
                           "base_noise": wrapper.last_base_noise.reshape(-1).cpu().numpy().copy(),
                           "delta_used": wrapper.last_delta.reshape(-1).cpu().numpy().copy(),
                           "oe_sum_steps": np.array(oe_sum_steps, dtype=np.float64),
                           "c_chunk": c_oe_ms, "ep_seed": int(ep_seed)})
    stats = steering.cumulative_stats()
    if collect_chunks:
        lab0 = float(remaining_fti_labels(chunks)[0])
        assert abs(lab0 - oe_sum_ep * DT) < 1e-9, f"label invariant broken: {lab0} vs {oe_sum_ep*DT}"
    labels = np.array(chunk_labels_c)
    rec = {
        "ep_seed": int(ep_seed), "init_state_hash": init_hash,
        "success_native": int(native), "first_success_env_step": first_succ_step,
        "contact_steps_oe": contact_steps,
        "oe_ms_peak": round(oe_ms_ep, 4), "oe_fti": round(oe_sum_ep * DT, 4),
        **{f"over_limit_{int(t)}N": int((labels > t).sum()) for t in OVER_T},
        "q_mean": round(float(np.mean(qs)), 4),
        "cost_mean": round(float(labels.mean()), 4),
        "residual_norm_pre_mean": round(steering.last_stats.get("norm_pre_mean", 0.0), 6),
        "residual_norm_post_mean": round(steering.last_stats.get("norm_post_mean", 0.0), 6),
        "residual_trunc_rate_cum": round(stats["trunc_rate"], 6),
        "residual_sat_rate_cum": round(stats["sat_rate"], 6),
    }
    return rec, chunks


def paired_eval(stack, seeds, phase, lam, iter_no, outdir):
    path = f"{outdir}/{phase}.jsonl"
    done = load_done_seeds(path)
    todo = [s for s in seeds if s not in done]
    t0 = time.time()
    with open(path, "a", buffering=1) as f:
        for s in todo:
            rec, _ = rollout(stack, s, collect_chunks=False)
            rec.update({"phase": phase, "iter": iter_no, "lambda": lam.value})
            log_line(f, rec)
    rows = [json.loads(l) for l in open(path)]
    return rows, (time.time() - t0) / max(len(todo), 1)


def save_buffer_npz(path, eps_chunks_list):
    np.savez(path,
             obs=np.stack([c["obs"] for e in eps_chunks_list for c in e]),
             base_noise=np.stack([c["base_noise"] for e in eps_chunks_list for c in e]),
             delta_used=np.stack([c["delta_used"] for e in eps_chunks_list for c in e]),
             oe_sum_steps=np.stack([c["oe_sum_steps"] for e in eps_chunks_list for c in e]),
             c_chunk=np.array([c["c_chunk"] for e in eps_chunks_list for c in e], dtype=np.float64),
             ep_seeds=np.array([c["ep_seed"] for e in eps_chunks_list for c in e], dtype=np.int64),
             meta=json.dumps([{"ep_seed": e[0]["ep_seed"]} for e in eps_chunks_list]))


def load_buffer_npz(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    out = []
    for ep in meta:
        sel = (z["ep_seeds"] == ep["ep_seed"])
        out.append([{"obs": o, "base_noise": b, "delta_used": d, "oe_sum_steps": s,
                     "c_chunk": float(cc), "ep_seed": int(ep["ep_seed"])}
                    for o, b, d, s, cc in zip(z["obs"][sel], z["base_noise"][sel],
                                              z["delta_used"][sel], z["oe_sum_steps"][sel],
                                              z["c_chunk"][sel])])
    return out


def pack_episodes(eps_list, device):
    """critic 输入=(obs, base_noise+Δ) 51 维；力字段只进标签（tests 回归保证）。"""
    obs = np.stack([c["obs"] for e in eps_list for c in e])
    nu = np.stack([c["base_noise"] + c["delta_used"] for e in eps_list for c in e])
    lb = np.concatenate([remaining_fti_labels(e) for e in eps_list])
    return (torch.tensor(obs, dtype=torch.float32, device=device),
            torch.tensor(nu, dtype=torch.float32, device=device),
            torch.tensor(lb.astype(np.float32), device=device))


def train_critic_minibatch(cost_critic, obs_t, nu_t, lb_t, steps, mb, opt):
    """固定步数 minibatch critic 更新：步数不随缓冲增长（v4a 规则 3）。返回逐步 loss。"""
    n = obs_t.shape[0]
    mbs = min(mb, n)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, n, (mbs,), device=obs_t.device)
        loss = torch.nn.functional.mse_loss(cost_critic(obs_t[idx], nu_t[idx]), lb_t[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def update_phase(stack, buffer, lam, iter_no, iter_log, val_seeds, val_pack):
    """v4a：critic 固定步数 minibatch；steering 与 v3 相同（全批量 100 步）。
    val_seeds/val_pack：冻结验证集（warmup+iter1 划 20%），chunks 不跨 train/val。"""
    steering, cost_critic = stack["steering"], stack["cost_critic"]
    critic_noise = stack["model"].critic_noise
    device = next(steering.parameters()).device
    tr_eps = [e for e in buffer if e[0]["ep_seed"] not in val_seeds]
    if CRITIC_STEPS_PER_ITER == 0 and STEERING_UPDATES == 0:
        labels_all = np.concatenate([remaining_fti_labels(e) for e in buffer])
        assert np.all(np.isfinite(labels_all)), "labels non-finite"
        assert len(tr_eps) > 0, "smoke: empty train split"
        iter_log.update({"smoke_labels_finite": True,
                         "smoke_label_mean": round(float(labels_all.mean()), 6)})
        return True, None

    obs_t, nu_t, lb_t = pack_episodes(tr_eps, device)
    opt_c = torch.optim.Adam(cost_critic.parameters(), lr=LR_CRITIC)
    losses = train_critic_minibatch(cost_critic, obs_t, nu_t, lb_t,
                                    CRITIC_STEPS_PER_ITER, CRITIC_MINIBATCH, opt_c)
    if not np.isfinite(losses[-1]):
        return False, "loss_non_finite(critic)"
    iter_log["critic_train_loss"] = round(losses[-1], 6)
    iter_log["critic_steps"] = len(losses)
    # 固定验证集评估（冻结张量，episode 级隔离）
    if val_pack is not None:
        obs_v, nu_v, lb_v = val_pack
        naive_mae = float(torch.abs(lb_v - lb_t.mean()).mean())
        with torch.no_grad():
            pv = cost_critic(obs_v, nu_v)
            val_mae = float((pv - lb_v).abs().mean())
        iter_log.update({"critic_val_mae": round(val_mae, 6),
                         "critic_val_naive_mae": round(naive_mae, 6),
                         "critic_val_beats_naive": bool(val_mae < naive_mae),
                         "critic_val_ratio": round(val_mae / max(naive_mae, 1e-12), 4),
                         "critic_val_beats_naive_10pct": bool(val_mae <= 0.9 * naive_mae)})

    bn_t = torch.tensor(np.stack([c["base_noise"] for e in tr_eps for c in e]),
                        dtype=torch.float32, device=device)
    steering.reset_stats()
    loss_s = None
    opt_s = torch.optim.Adam(steering.parameters(), lr=LR_STEERING)
    for _ in range(STEERING_UPDATES):
        delta = steering(obs_t)
        steered = bn_t + delta
        cost_pred = cost_critic(obs_t, steered)
        q_pair = critic_noise(obs_t, steered)
        q_task = torch.min(torch.stack(list(q_pair), dim=0), dim=0).values.squeeze(-1)
        loss_s = (lam.value * cost_pred - q_task).mean()
        opt_s.zero_grad(); loss_s.backward(); opt_s.step()
    if loss_s is not None and not torch.isfinite(loss_s):
        return False, "loss_non_finite(steering)"
    if loss_s is not None:
        sstats = steering.cumulative_stats()
        iter_log.update({"steering_loss": round(float(loss_s.detach().cpu()), 6),
                         "steering_sat_rate_iter": round(sstats["sat_rate"], 6),
                         "steering_trunc_rate_iter": round(sstats["trunc_rate"], 6)})
    return True, None


@hydra.main(config_path="../cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    os.makedirs(OUTDIR, exist_ok=True)
    m0cfg = M0Config(device=cfg.device, trust_region=TRUST_REGION)
    torch.manual_seed(TORCH_SEED)
    np.random.seed(TORCH_SEED)
    stack = build_stack(cfg, CKPT, m0cfg)
    stack["hydra_cfg"] = cfg
    steering_ema = setup_ema(stack)      # v5：rollout/eval 用 EMA，stack["steering"]=raw 训练侧不动
    lam = AdaptiveLagrangian(init=LAM_INIT, lr=LAM_LR, target=COST_TARGET)
    t0 = time.time()
    header = {"type": "run_header", "spec": "steering pilot v5 (locked)",
              "single_variable_change": "independent EMA network beta=0.5 per iter; rollout/eval use EMA, raw trains normally",
              "ema_beta": EMA_BETA,
              "changes_vs_v4a": ["EMA beta=0.5 (only change)",
                                 "mid@5 = 100 paired seeds (reversal main evidence)",
                                 "mid@10/15 cancelled"],
              "label": "remaining episode oe_fti (exact, per-substep oe_sum)",
              "trust_region": TRUST_REGION, "cost_target": COST_TARGET, "lam_lr": LAM_LR,
              "critic_loss": "plain_mse", "val_baseline": "global_mean_remaining_fti_frozen_val",
              "critic_steps_per_iter": CRITIC_STEPS_PER_ITER, "critic_minibatch": CRITIC_MINIBATCH,
              "n_iters": N_ITERS, "train_eps": TRAIN_EPS,
              "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
              "warmup_seeds": [WARMUP_SEEDS[0], WARMUP_SEEDS[-1]],
              "train_seed_base": TRAIN_SEED_BASE,
              "seed_segments_disjoint": "eval 60000-60099 / warmup 61000-61099 / train 62000+",
              "buffer_cap_eps": BUFFER_CAP_EPS,
              "fti_amplitude_pass": {"formula": "A=max-min realized fti", "A_v3": A_V3, "A_pass": A_PASS,
                                     "aux_spike_max": FTI_SPIKE_AUX,
                                     "partial_band": "5.2-7 & spike 频率下降 & 单步反转消失 → 部分改善，人工看轨迹"},
              "reversal_criteria": {"fti_final_minus_mid_gt": 1.0, "success_final_minus_mid_lt": -0.03},
              "success_wording": "只写点估计未明显下降，禁写非劣成立",
              "ema": f"beta={EMA_BETA} per-iter, rollout/eval use EMA, raw trains normally",
              "steering_updates": STEERING_UPDATES, "lr_critic": LR_CRITIC, "lr_steering": LR_STEERING,
              "torch_seed": TORCH_SEED, "ckpt": CKPT, "dx": DX,
              "smoke": os.environ.get("PILOT_V5_SMOKE") == "1"}
    hdr_path = f"{OUTDIR}/run_header.json"
    if not os.path.exists(hdr_path):
        json.dump(header, open(hdr_path, "w"), ensure_ascii=False, indent=2)

    iter_log_path = f"{OUTDIR}/iter_log.jsonl"
    stop_path = f"{OUTDIR}/STOP.json"

    def stop(reason, extra=None):
        rec = {"stop_reason": reason, "elapsed_s": round(time.time() - t0, 1), **(extra or {})}
        json.dump(rec, open(stop_path, "w"), ensure_ascii=False, indent=2)
        print(f"[STOP] {reason}", flush=True)

    pre_rows, t_eval_ep = paired_eval(stack, EVAL_SEEDS, "pre_eval", lam, 0, OUTDIR)
    pre_stats = eval_stats(pre_rows)
    print(f"[pre-eval] n={pre_stats['n']} success={pre_stats['success']:.3f} "
          f"oe_ms_peak={pre_stats['oe_ms_peak']:.2f} oe_fti={pre_stats['oe_fti']:.2f} "
          f"t_eval_ep={t_eval_ep:.2f}s", flush=True)

    # ---- warmup（独立 seeds 61000–61099，只训 critic，steering 保持 Δ=0） ----
    warm_path = f"{OUTDIR}/warmup.jsonl"
    warm_done = load_done_seeds(warm_path)
    warm_chunks = []
    tw0 = time.time()
    n_warm_new = 0
    with open(warm_path, "a", buffering=1) as f:
        for s in WARMUP_SEEDS:
            if s in warm_done:
                continue
            rec, chunks = rollout(stack, s, collect_chunks=True)
            rec.update({"phase": "warmup", "iter": 0, "lambda": lam.value})
            log_line(f, rec)
            warm_chunks.append(chunks)
            n_warm_new += 1
    t_train_ep = (time.time() - tw0) / max(n_warm_new, 1)
    warm_npz = f"{OUTDIR}/buffer_warmup.npz"
    if warm_chunks or not os.path.exists(warm_npz):
        old = load_buffer_npz(warm_npz) if os.path.exists(warm_npz) else []
        have = {e[0]["ep_seed"] for e in warm_chunks}
        old = [e for e in old if e[0]["ep_seed"] not in have]
        save_buffer_npz(warm_npz, old + warm_chunks)
    warm_all = load_buffer_npz(warm_npz)
    warm_recs = [json.loads(l) for l in open(warm_path)]
    warmup_fti = float(np.mean([r["oe_fti"] for r in warm_recs]))

    buffer = list(warm_all)
    iter_log = {"iter": 0, "phase": "warmup", "n_warmup_eps": len(warm_all),
                "warmup_fti": warmup_fti, "t_train_ep_s": round(t_train_ep, 3),
                "t_eval_ep_s": round(t_eval_ep, 3), "lambda": lam.value,
                "ema": "absent"}

    # warmup 只训 critic（固定 400 步 minibatch；val 集尚未定义，训练用全部 warmup episodes）
    device = next(stack["steering"].parameters()).device
    if CRITIC_STEPS_PER_ITER > 0:
        obs_w, nu_w, lb_w = pack_episodes(warm_all, device)
        opt_c = torch.optim.Adam(stack["cost_critic"].parameters(), lr=LR_CRITIC)
        wl = train_critic_minibatch(stack["cost_critic"], obs_w, nu_w, lb_w,
                                    CRITIC_STEPS_PER_ITER, CRITIC_MINIBATCH, opt_c)
        if not np.isfinite(wl[-1]):
            with open(iter_log_path, "a", buffering=1) as f:
                log_line(f, iter_log)
            stop("loss_non_finite(critic_warmup)")
            stack["env"].close()
            return
        iter_log["critic_warmup_train_loss"] = round(wl[-1], 6)
        iter_log["critic_steps"] = len(wl)
    else:
        labels_w = np.concatenate([remaining_fti_labels(e) for e in warm_all])
        assert np.all(np.isfinite(labels_w))
        iter_log["smoke_labels_finite"] = True
    with open(iter_log_path, "a", buffering=1) as f:
        log_line(f, iter_log)
    print(f"[warmup] n={len(warm_all)} fti={warmup_fti:.3f} critic_steps={iter_log.get('critic_steps')} "
          f"train_loss={iter_log.get('critic_warmup_train_loss')} t_train_ep={t_train_ep:.2f}s", flush=True)

    # ---- 主循环 ----
    val_seeds, val_pack = [], None
    val_json = f"{OUTDIR}/val_episodes.json"
    val_npz = f"{OUTDIR}/val_data.npz"
    if os.path.exists(val_json) and os.path.exists(val_npz):
        val_seeds = set(json.load(open(val_json)))
        z = np.load(val_npz)
        val_pack = (torch.tensor(z["obs"], dtype=torch.float32, device=device),
                    torch.tensor(z["nu"], dtype=torch.float32, device=device),
                    torch.tensor(z["lb"], dtype=torch.float32, device=device))

    lam_hist, val_bad_streak = [], 0
    fti_violate_streak, lam_unresp_streak = 0, 0
    realized_hist, fifo_dropped_cum = [], 0
    stops = []
    done_iters = set()
    if os.path.exists(iter_log_path):
        for line in open(iter_log_path):
            try:
                r = json.loads(line)
                if r.get("iter", 0) > 0:
                    done_iters.add(r["iter"])
            except Exception:
                pass
    for it in sorted(done_iters):
        p = f"{OUTDIR}/buffer_iter_{it:02d}.npz"
        if os.path.exists(p):
            buffer.extend(load_buffer_npz(p))
    buffer, fifo_dropped_cum = apply_fifo_cap(buffer, BUFFER_CAP_EPS)

    prev_eval_lam = lam.value
    for it in range(1, N_ITERS + 1):
        if it in done_iters:
            continue
        if time.time() - t0 > SOFT_ITER_SKIP_S:
            stop(f"time_soft_cap_before_iter_{it}")
            break
        seeds = [TRAIN_SEED_BASE + (it - 1) * TRAIN_EPS + j for j in range(TRAIN_EPS)]
        ep_path = f"{OUTDIR}/train_iter_{it:02d}.jsonl"
        done = load_done_seeds(ep_path)
        iter_chunks = []
        with open(ep_path, "a", buffering=1) as f:
            for s in seeds:
                if s in done:
                    continue
                rec, chunks = rollout(stack, s, collect_chunks=True)
                rec.update({"phase": "train", "iter": it, "lambda": lam.value})
                log_line(f, rec)
                iter_chunks.append(chunks)
        buf_npz = f"{OUTDIR}/buffer_iter_{it:02d}.npz"
        all_eps_chunks = list(iter_chunks)
        if os.path.exists(buf_npz) and len(iter_chunks) < TRAIN_EPS:
            old = load_buffer_npz(buf_npz)
            have = {e[0]["ep_seed"] for e in iter_chunks}
            all_eps_chunks += [e for e in old if e[0]["ep_seed"] not in have]
        save_buffer_npz(buf_npz, all_eps_chunks)
        buffer.extend(all_eps_chunks)
        buffer, dropped = apply_fifo_cap(buffer, BUFFER_CAP_EPS)
        fifo_dropped_cum += dropped

        # iter1 完成后定义冻结验证集（warmup+iter1 episode 池 20%，终身不变）
        if it == 1 and not val_seeds:
            pool = [e[0]["ep_seed"] for e in warm_all] + [e[0]["ep_seed"] for e in all_eps_chunks]
            val_list = select_val_episodes(pool)
            val_seeds = set(val_list)
            json.dump(sorted(val_list), open(val_json, "w"))
            val_eps = [e for e in (warm_all + all_eps_chunks) if e[0]["ep_seed"] in val_seeds]
            obs_v, nu_v, lb_v = pack_episodes(val_eps, device)
            np.savez(val_npz, obs=obs_v.cpu().numpy(), nu=nu_v.cpu().numpy(), lb=lb_v.cpu().numpy())
            val_pack = (obs_v, nu_v, lb_v)

        all_recs = [json.loads(l) for l in open(ep_path)]
        realized_fti = float(np.mean([r["oe_fti"] for r in all_recs]))
        realized_hist.append(realized_fti)
        iter_log = {"iter": it, "n_buffer_eps": len(buffer),
                    "fifo_dropped_cum": fifo_dropped_cum,
                    "val_n_episodes": len(val_seeds),
                    "train_success": float(np.mean([r["success_native"] for r in all_recs])),
                    "train_oe_ms_peak": float(np.mean([r["oe_ms_peak"] for r in all_recs])),
                    "train_oe_fti": realized_fti,
                    "train_q_mean": float(np.mean([r["q_mean"] for r in all_recs])),
                    "lambda_pre_update": lam.value}
        ok, why = update_phase(stack, buffer, lam, it, iter_log, val_seeds, val_pack)
        if not ok:
            with open(iter_log_path, "a", buffering=1) as f:
                log_line(f, iter_log)
            stop(why)
            break
        # v5 唯一改动：每 iter 一次 EMA 更新（θ_ema ← 0.5θ_ema + 0.5θ_raw）
        ema_update(steering_ema, stack["steering"], EMA_BETA)
        iter_log["ema_param_norm"] = round(param_norm(steering_ema), 6)
        iter_log["raw_param_norm"] = round(param_norm(stack["steering"]), 6)
        iter_log["ema_raw_diff_l2"] = round(ema_raw_diff(steering_ema, stack["steering"]), 6)
        lam_prev = lam.value
        lam.update(realized_fti)
        lam_hist.append(lam.value)
        iter_log["lambda"] = lam.value
        iter_log["realized_fti"] = realized_fti
        iter_log["fti_dev_from_target"] = round(realized_fti - COST_TARGET, 4)
        iter_log["d_lambda"] = round(lam.value - lam_prev, 6)
        iter_log["fti_amplitude_A"] = round(amplitude_A(realized_hist), 4)
        iter_log["fti_spike_gt_7p22"] = bool(realized_fti > FTI_SPIKE_AUX)
        iter_log["elapsed_s"] = round(time.time() - t0, 1)
        if lam.value > 100:
            stops.append(f"lambda_gt_100({lam.value:.1f})")
        if len(lam_hist) >= 10 and all(lam_hist[i+1] > lam_hist[i] for i in range(len(lam_hist)-10, len(lam_hist)-1)):
            stops.append("lambda_monotone_up_10iters")
        if realized_fti > FTI_VIOLATE:
            fti_violate_streak += 1
            if lam.value <= lam_prev + LAM_UNRESP_EPS:
                lam_unresp_streak += 1
            else:
                lam_unresp_streak = 0
        else:
            fti_violate_streak, lam_unresp_streak = 0, 0
        if it > 3 and fti_violate_streak >= 3 and lam_unresp_streak >= 3:
            stops.append(f"constraint_impl_failure(iter{it}, fti>{FTI_VIOLATE:.3f}x3, lam_frozen)")
        if iter_log.get("critic_val_beats_naive") is False:
            val_bad_streak += 1
        else:
            val_bad_streak = 0
        if val_bad_streak >= 3:
            stops.append(f"critic_val_worse_than_naive_x3(iter{it})")
        if it in MID_ITERS and time.time() - t0 < SOFT_MIDEVAL_SKIP_S:
            mid_rows, _ = paired_eval(stack, MID_EVAL_SEEDS, f"mid_eval_iter_{it:02d}", lam, it, OUTDIR)
            check_paired_stops(pre_rows, mid_rows, f"mid{it}", stops, iter_log)
            ms = eval_stats(mid_rows)
            iter_log[f"mid{it}_stats"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in ms.items()}
            d = paired_diff(pre_rows, mid_rows)
            sat_recent = iter_log.get("steering_sat_rate_iter", 0.0)
            if (lam.value > prev_eval_lam and sat_recent > 0.8
                    and d["d_success"] < 0 and d["d_oe_fti"] > 0):
                stops.append(f"lam_up_but_saturated_and_both_worse(mid{it})")
            prev_eval_lam = lam.value
        with open(iter_log_path, "a", buffering=1) as f:
            log_line(f, iter_log)
        torch.save({"iter": it, "steering_raw": stack["steering"].state_dict(),
                    "steering_ema": steering_ema.state_dict(),
                    "cost_critic": stack["cost_critic"].state_dict(),
                    "lam": lam.value, "lam_hist": lam_hist},
                   f"{OUTDIR}/pilot_state.pt")
        print(f"[iter {it}] succ={iter_log['train_success']:.3f} fti={realized_fti:.3f} "
              f"A={iter_log['fti_amplitude_A']:.2f} lam={lam.value:.4f} "
              f"sat={iter_log.get('steering_sat_rate_iter', 0):.3f} "
              f"val={iter_log.get('critic_val_mae')} naive={iter_log.get('critic_val_naive_mae')} "
              f"ratio={iter_log.get('critic_val_ratio')} buf={len(buffer)} "
              f"ema_diff={iter_log['ema_raw_diff_l2']:.3f} "
              f"elapsed={iter_log['elapsed_s']:.0f}s", flush=True)
        if stops:
            stop("; ".join(stops), {"iter": it})
            break
        if time.time() - t0 > TIME_CAP_S:
            stop(f"time_hard_cap({TIME_CAP_S}s)")
            break

    elapsed = time.time() - t0
    skip_post = any(str(s).startswith("loss_non_finite") for s in stops) or elapsed > TIME_CAP_S - 1500
    if skip_post:
        print(f"[post-eval] skipped (stops={stops}, elapsed={elapsed:.0f}s)", flush=True)
    else:
        post_rows, _ = paired_eval(stack, EVAL_SEEDS, "post_eval", lam, N_ITERS, OUTDIR)
        post_stats = eval_stats(post_rows)
        d = paired_diff(pre_rows, post_rows)
        check_paired_stops(pre_rows, post_rows, "post", [], {})
        n_iters_done = sum(1 for l in open(iter_log_path) if json.loads(l).get("iter", 0) > 0)
        # mid@5（100 paired）反转判据：final 比 mid 恶化 >1N(fti) 或 >3pp(success)
        reversal = None
        d_mid5 = None
        mid5_path = f"{OUTDIR}/mid_eval_iter_05.jsonl"
        if os.path.exists(mid5_path):
            mid5_rows = [json.loads(l) for l in open(mid5_path)]
            d_mid5 = paired_diff(pre_rows, mid5_rows)
            reversal = reversal_flags(d_mid5, d)
        final = {"type": "final", "pre": pre_stats, "post": post_stats, "paired": d,
                 "mid5_paired": (d_mid5 if reversal else None), "reversal": reversal,
                 "iters_completed": n_iters_done, "lambda_final": lam.value,
                 "fti_amplitude_A": round(amplitude_A(realized_hist), 4),
                 "A_pass_line": A_PASS, "elapsed_s": round(elapsed, 1)}
        json.dump(final, open(f"{OUTDIR}/final_summary.json", "w"), ensure_ascii=False, indent=2)
        print(f"[post-eval] n={post_stats['n']} success={post_stats['success']:.3f} "
              f"(Δ{d['d_success']:+.3f}) oe_ms_peak={post_stats['oe_ms_peak']:.2f} "
              f"(Δ{d['d_oe_ms_peak']:+.2f}) oe_fti={post_stats['oe_fti']:.2f} (Δ{d['d_oe_fti']:+.2f})",
              flush=True)
    stack["env"].close()
    print(f"[PILOT v5 DONE] elapsed={time.time()-t0:.0f}s stops={stops or 'none'}", flush=True)


if __name__ == "__main__":
    main()
