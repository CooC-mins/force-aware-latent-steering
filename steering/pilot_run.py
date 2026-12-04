#!/usr/bin/env python3
"""Steering Pilot 执行单（预注册锁定版）— critic-guided constrained steering pilot。

预注册规格（批准于 2026-12-04，commit 锁定后不得改代码/超参）：
- trust_region=0.5 固定；cost_target=0.201 N；标签 c_t = chunk 内 4 底层步 obj×peg oe_ms max；
- CostCritic：episode 级 80/20（ep_seed % 5 == 0 → val）、weighted MSE w_pos=16.2、
  val 正样本 MAE 对照全零基线；
- 环境 +10mm、baseline seed1；eval seeds 60000~60099（pre/post 同批配对）；
  train seeds 70000+iter*50+j（与 eval 不重叠）；
- 规模：100 pre + 1000 train (20 iter × 50) + 100 post = 1200 eps；
  另含停止条件监控用 mid-eval（iter 5/10/15 × 25 seeds = 75 eps，总计 1275 eps ≈ 3.15h，
  超 1200 预算线但在 3.5h 硬上限内；mid-eval 仅作停止条件监控，不作模型选择——只评估 final）。
- 停止条件：loss 非有限 / λ>100 或连续 10 iter 单调升 / residual 饱和率>0.8 持续 5 iter /
  paired success 降>0.10（>0.05 预警）/ 冻结 Q 改善但 paired success 恶化 /
  critic val 正样本 MAE 连续 3 次差于全零基线 / paired oe_ms_peak 恶化>+1N 或 oe_fti 相对恶化>10% /
  20 iter 或 3.5h 硬上限。

PILOT_SMOKE=1 仅用于启动前代码自检（缩规模），正式运行不设此变量。
"""
import os, sys, json, time, math, hashlib, warnings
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

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
DT = 0.05
OVER_T = [1.0, 2.0, 5.0, 10.0]
DX, NUT_ADR = 0.01, 9

# ================= 预注册锁定常数 =================
if os.environ.get("PILOT_SMOKE") == "1":
    OUTDIR = "steering_pilot_smoke"
    N_ITERS, TRAIN_EPS = 2, 2
    EVAL_SEEDS = [60000, 60001, 60002]
    MID_EVAL_SEEDS, MID_ITERS = [], set()
    CRITIC_UPDATES, STEERING_UPDATES = 5, 5
    TIME_CAP_S = 3600
else:
    OUTDIR = "steering_pilot_2026-12-04"
    N_ITERS, TRAIN_EPS = 20, 50
    EVAL_SEEDS = [60000 + i for i in range(100)]
    MID_EVAL_SEEDS = [60000 + i for i in range(25)]
    MID_ITERS = {5, 10, 15}
    CRITIC_UPDATES, STEERING_UPDATES = 200, 100
    TIME_CAP_S = 3.5 * 3600
TRUST_REGION = 0.5
COST_TARGET = 0.201
W_POS = 16.2
LR_CRITIC = LR_STEERING = 3e-4
LAM_LR, LAM_INIT = 0.01, 1.0
TORCH_SEED = 0
TRAIN_SEED_BASE = 70000
SOFT_ITER_SKIP_S = 3.05 * 3600     # 超过则不再开新 iter（为 post-eval 预留 ~20min）
SOFT_MIDEVAL_SKIP_S = 2.9 * 3600   # 超过则跳过 mid-eval（mid-eval 是预算外加项）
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


def rollout(stack, ep_seed, collect_chunks):
    """单 episode（+10mm 协议，100 chunks 不早停）。返回 episode 记录与可选 chunk 缓冲。"""
    env, sim, reader = stack["env"], stack["sim"], stack["reader"]
    model, wrapper, steering = stack["model"], stack["wrapper"], stack["steering"]
    hcfg = stack["hydra_cfg"]
    MAX_CHUNKS = int(hcfg.env.max_episode_steps / hcfg.act_steps)
    ACT = int(hcfg.act_steps)
    obs = offset_sync(env, sim, ep_seed)
    init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
    obs_b = obs[None, :] if obs.ndim == 1 else obs

    chunks = []
    labels, qs = [], []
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
        c_oe_ms, c_oe_sum = 0.0, 0.0
        for si in range(ACT):
            ret = env.step(np.asarray(a_chunk[si], dtype=np.float64))
            obs, _, _, info_i = ret[0], ret[1], ret[2], ret[3]
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            fr = reader.read()
            c_oe_ms = max(c_oe_ms, fr["oe_ms"])
            c_oe_sum += fr["oe_sum"]
            oe_ms_ep = max(oe_ms_ep, fr["oe_ms"])
            oe_sum_ep += fr["oe_sum"]
            if fr["oe_sum"] > 0:
                contact_steps += 1
            if bool(info_i.get('is_success', False)):
                native = True
                if first_succ_step is None:
                    first_succ_step = gidx
            gidx += 1
        labels.append(c_oe_ms)
        qs.append(q_frozen)
        if collect_chunks:
            chunks.append({"obs": wrapper.last_obs.reshape(-1).cpu().numpy().copy(),
                           "base_noise": wrapper.last_base_noise.reshape(-1).cpu().numpy().copy(),
                           "delta_used": wrapper.last_delta.reshape(-1).cpu().numpy().copy(),
                           "label": c_oe_ms, "ep_seed": int(ep_seed)})
    labels = np.array(labels)
    stats = steering.cumulative_stats()
    rec = {
        "ep_seed": int(ep_seed), "init_state_hash": init_hash,
        "success_native": int(native), "first_success_env_step": first_succ_step,
        "contact_steps_oe": contact_steps,
        "oe_ms_peak": round(oe_ms_ep, 4), "oe_fti": round(oe_sum_ep * DT, 4),
        **{f"over_limit_{int(t)}N": int((labels > t).sum()) for t in OVER_T},
        "q_mean": round(float(np.mean(qs)), 4),
        "cost_mean": round(float(labels.mean()), 4),
        "residual_norm_pre_mean": round(steering.last_stats.get("norm_pre_mean", 0.0), 6),
        "residual_trunc_rate_cum": round(stats["trunc_rate"], 6),
        "residual_sat_rate_cum": round(stats["sat_rate"], 6),
    }
    return rec, chunks


def paired_eval(stack, seeds, phase, lam, iter_no, outdir):
    path = f"{outdir}/{phase}.jsonl"
    done = load_done_seeds(path)
    todo = [s for s in seeds if s not in done]
    with open(path, "a", buffering=1) as f:
        for s in todo:
            rec, _ = rollout(stack, s, collect_chunks=False)
            rec.update({"phase": phase, "iter": iter_no, "lambda": lam.value})
            log_line(f, rec)
    rows = [json.loads(l) for l in open(path)]
    return rows


def eval_stats(rows):
    return {
        "n": len(rows),
        "success": float(np.mean([r["success_native"] for r in rows])),
        "oe_ms_peak": float(np.mean([r["oe_ms_peak"] for r in rows])),
        "oe_fti": float(np.mean([r["oe_fti"] for r in rows])),
        "q_mean": float(np.mean([r["q_mean"] for r in rows])),
        "cost_mean": float(np.mean([r["cost_mean"] for r in rows])),
    }


def paired_diff(pre_rows, rows):
    pre = {r["ep_seed"]: r for r in pre_rows}
    common = sorted(set(pre) & {r["ep_seed"] for r in rows})
    cur = {r["ep_seed"]: r for r in rows}
    return {
        "n_pairs": len(common),
        "d_success": float(np.mean([cur[s]["success_native"] - pre[s]["success_native"] for s in common])),
        "d_oe_ms_peak": float(np.mean([cur[s]["oe_ms_peak"] - pre[s]["oe_ms_peak"] for s in common])),
        "d_oe_fti": float(np.mean([cur[s]["oe_fti"] - pre[s]["oe_fti"] for s in common])),
        "d_q_mean": float(np.mean([cur[s]["q_mean"] - pre[s]["q_mean"] for s in common])),
    }


def update_phase(stack, buffer, lam, iter_no, iter_log):
    steering, cost_critic = stack["steering"], stack["cost_critic"]
    critic_noise = stack["model"].critic_noise
    device = next(steering.parameters()).device
    tr_eps = [e for e in buffer if e[0]["ep_seed"] % 5 != 0]
    va_eps = [e for e in buffer if e[0]["ep_seed"] % 5 == 0]

    def pack(eps_list):
        obs = np.stack([c["obs"] for e in eps_list for c in e])
        bn = np.stack([c["base_noise"] for e in eps_list for c in e])
        du = np.stack([c["delta_used"] for e in eps_list for c in e])
        lb = np.array([c["label"] for e in eps_list for c in e], dtype=np.float32)
        return (torch.tensor(obs, dtype=torch.float32, device=device),
                torch.tensor(bn, dtype=torch.float32, device=device),
                torch.tensor(du, dtype=torch.float32, device=device),
                torch.tensor(lb, device=device))

    obs_t, bn_t, du_t, lb_t = pack(tr_eps)
    obs_v, bn_v, du_v, lb_v = pack(va_eps)
    nu_v = bn_v + du_v

    opt_c = torch.optim.Adam(cost_critic.parameters(), lr=LR_CRITIC)
    opt_s = torch.optim.Adam(steering.parameters(), lr=LR_STEERING)

    nu_t = bn_t + du_t
    w_t = torch.where(lb_t > 0, torch.full_like(lb_t, W_POS), torch.ones_like(lb_t))
    loss_c = None
    for _ in range(CRITIC_UPDATES):
        pred = cost_critic(obs_t, nu_t)
        loss_c = ((pred - lb_t) ** 2 * w_t).mean()
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()
    if not torch.isfinite(loss_c):
        return False, "loss_non_finite(critic)"
    iter_log["critic_train_loss"] = round(float(loss_c.detach().cpu()), 6)

    with torch.no_grad():
        pv = cost_critic(obs_v, nu_v)
        val_mse = float(((pv - lb_v) ** 2).mean())
        pos = lb_v > 0
        val_pos_mae = float((pv[pos] - lb_v[pos]).abs().mean()) if pos.any() else None
        zero_pos_mae = float(lb_v[pos].mean()) if pos.any() else None
    iter_log.update({"critic_val_mse": round(val_mse, 6),
                     "critic_val_pos_mae": (round(val_pos_mae, 6) if val_pos_mae is not None else None),
                     "critic_val_zero_pos_mae": (round(zero_pos_mae, 6) if zero_pos_mae is not None else None)})

    steering.reset_stats()
    loss_s = None
    for _ in range(STEERING_UPDATES):
        delta = steering(obs_t)
        steered = bn_t + delta
        cost_pred = cost_critic(obs_t, steered)
        q_pair = critic_noise(obs_t, steered)
        q_task = torch.min(torch.stack(list(q_pair), dim=0), dim=0).values.squeeze(-1)
        loss_s = (lam.value * cost_pred - q_task).mean()
        opt_s.zero_grad()
        loss_s.backward()
        opt_s.step()
    if not torch.isfinite(loss_s):
        return False, "loss_non_finite(steering)"
    sstats = steering.cumulative_stats()
    iter_log.update({"steering_loss": round(float(loss_s.detach().cpu()), 6),
                     "steering_sat_rate_iter": round(sstats["sat_rate"], 6),
                     "steering_trunc_rate_iter": round(sstats["trunc_rate"], 6)})
    return True, None


def check_paired_stops(pre_rows, eval_rows, phase, stops, iter_log):
    """paired 停止规则（D1 修复版）。
    硬性要求：eval 的 ep_seed 集合必须是 pre 的子集且逐 seed 配对；否则拒绝比较（ValueError）。
    禁止用 pre-100 边际均值对比 mid-25 边际均值（2026-12-04 pilot 误触发的根因）。
    """
    pre_seeds = {r["ep_seed"] for r in pre_rows}
    eval_seeds = [r["ep_seed"] for r in eval_rows]
    if not set(eval_seeds) <= pre_seeds:
        raise ValueError(f"[paired-guard] {phase}: eval seeds 不是 pre seeds 的子集，拒绝非配对比较")
    d = paired_diff(pre_rows, eval_rows)
    if d["n_pairs"] != len(eval_rows):
        raise ValueError(f"[paired-guard] {phase}: 存在未配对 eval 行，拒绝比较")
    iter_log[f"paired_{phase}"] = d
    if d["d_success"] < -0.05:
        iter_log[f"warn_success_drop_gt005_{phase}"] = round(d["d_success"], 4)
    if d["d_success"] < -0.10:
        stops.append(f"paired_success_drop({phase}, {d['d_success']:+.3f})")
    # 冻结 Q 改善判断必须用同 seed paired 差（d_q_mean），禁止跨 seed 集边际均值比较
    if d["d_q_mean"] > 0 and d["d_success"] < 0:
        stops.append(f"frozen_q_up_but_success_down({phase}, paired_dq={d['d_q_mean']:+.3f}, dsucc={d['d_success']:+.3f})")
    pre_ms = float(np.mean([r["oe_ms_peak"] for r in pre_rows]))
    pre_fti = float(np.mean([r["oe_fti"] for r in pre_rows]))
    if d["d_oe_ms_peak"] > 1.0:
        stops.append(f"paired_oe_ms_peak_worse({phase}, {d['d_oe_ms_peak']:+.3f}N, pre={pre_ms:.2f})")
    if pre_fti > 0 and d["d_oe_fti"] / pre_fti > 0.10:
        stops.append(f"paired_oe_fti_worse_rel({phase}, {d['d_oe_fti']/pre_fti:+.3f})")


@hydra.main(config_path="../cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    os.makedirs(OUTDIR, exist_ok=True)
    m0cfg = M0Config(device=cfg.device, trust_region=TRUST_REGION)
    torch.manual_seed(TORCH_SEED)
    np.random.seed(TORCH_SEED)
    stack = build_stack(cfg, CKPT, m0cfg)
    stack["hydra_cfg"] = cfg
    lam = AdaptiveLagrangian(init=LAM_INIT, lr=LAM_LR, target=COST_TARGET)
    t0 = time.time()
    header = {"type": "run_header", "spec": "steering pilot (locked)", "trust_region": TRUST_REGION,
              "cost_target": COST_TARGET, "w_pos": W_POS, "n_iters": N_ITERS, "train_eps": TRAIN_EPS,
              "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]], "train_seed_base": TRAIN_SEED_BASE,
              "critic_updates": CRITIC_UPDATES, "steering_updates": STEERING_UPDATES,
              "lr_critic": LR_CRITIC, "lr_steering": LR_STEERING, "lam_lr": LAM_LR,
              "torch_seed": TORCH_SEED, "ckpt": CKPT, "dx": DX,
              "smoke": os.environ.get("PILOT_SMOKE") == "1"}
    hdr_path = f"{OUTDIR}/run_header.json"
    if not os.path.exists(hdr_path):
        json.dump(header, open(hdr_path, "w"), ensure_ascii=False, indent=2)

    iter_log_path = f"{OUTDIR}/iter_log.jsonl"
    stop_path = f"{OUTDIR}/STOP.json"

    def stop(reason, extra=None):
        rec = {"stop_reason": reason, "elapsed_s": round(time.time() - t0, 1), **(extra or {})}
        json.dump(rec, open(stop_path, "w"), ensure_ascii=False, indent=2)
        print(f"[STOP] {reason}", flush=True)

    # ---- pre-eval（Δ=0 初始模块） ----
    pre_rows = paired_eval(stack, EVAL_SEEDS, "pre_eval", lam, 0, OUTDIR)
    pre_stats = eval_stats(pre_rows)
    print(f"[pre-eval] n={pre_stats['n']} success={pre_stats['success']:.3f} "
          f"oe_ms_peak={pre_stats['oe_ms_peak']:.2f} oe_fti={pre_stats['oe_fti']:.2f}", flush=True)

    buffer = []          # list of episode-chunk lists
    lam_hist, sat_bad_streak, val_bad_streak = [], 0, 0
    stops = []
    done_iters = set()
    if os.path.exists(iter_log_path):
        for line in open(iter_log_path):
            try:
                done_iters.add(json.loads(line)["iter"])
            except Exception:
                pass
    # buffer 恢复（崩溃续跑）：chunk 缓冲逐 iter 存 npz；加载全部已完成 iter 的 npz
    for it in sorted(done_iters):
        p = f"{OUTDIR}/buffer_iter_{it:02d}.npz"
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            for ep in meta:
                eps_chunks = []
                sel = (z["ep_seeds"] == ep["ep_seed"])
                for o, b, d, l in zip(z["obs"][sel], z["base_noise"][sel], z["delta_used"][sel], z["labels"][sel]):
                    eps_chunks.append({"obs": o, "base_noise": b, "delta_used": d, "label": float(l),
                                       "ep_seed": int(ep["ep_seed"])})
                buffer.append(eps_chunks)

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
        iter_recs = []
        with open(ep_path, "a", buffering=1) as f:
            for s in seeds:
                if s in done:
                    continue
                rec, chunks = rollout(stack, s, collect_chunks=True)
                rec.update({"phase": "train", "iter": it, "lambda": lam.value})
                log_line(f, rec)
                iter_chunks.append(chunks)
                iter_recs.append(rec)
        # 恢复该 iter 已落盘 episodes 的 chunk（npz 按 iter 保存，覆盖写）
        buf_npz = f"{OUTDIR}/buffer_iter_{it:02d}.npz"
        all_eps_chunks = []
        if iter_chunks:
            all_eps_chunks.extend(iter_chunks)
        if os.path.exists(buf_npz) and len(iter_recs) < TRAIN_EPS:
            z = np.load(buf_npz, allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            have = {c[0]["ep_seed"] for c in iter_chunks}
            for ep in meta:
                if ep["ep_seed"] in have:
                    continue
                sel = (z["ep_seeds"] == ep["ep_seed"])
                all_eps_chunks.append([{"obs": o, "base_noise": b, "delta_used": d, "label": float(l),
                                        "ep_seed": int(ep["ep_seed"])}
                                       for o, b, d, l in zip(z["obs"][sel], z["base_noise"][sel],
                                                             z["delta_used"][sel], z["labels"][sel])])
        np.savez(buf_npz,
                 obs=np.stack([c["obs"] for e in all_eps_chunks for c in e]),
                 base_noise=np.stack([c["base_noise"] for e in all_eps_chunks for c in e]),
                 delta_used=np.stack([c["delta_used"] for e in all_eps_chunks for c in e]),
                 labels=np.array([c["label"] for e in all_eps_chunks for c in e], dtype=np.float32),
                 ep_seeds=np.array([c["ep_seed"] for e in all_eps_chunks for c in e], dtype=np.int64),
                 meta=json.dumps([{"ep_seed": e[0]["ep_seed"]} for e in all_eps_chunks]))
        buffer.extend(all_eps_chunks)
        all_recs = [json.loads(l) for l in open(ep_path)]
        iter_log = {"iter": it, "n_buffer_eps": len(buffer),
                    "train_success": float(np.mean([r["success_native"] for r in all_recs])),
                    "train_oe_ms_peak": float(np.mean([r["oe_ms_peak"] for r in all_recs])),
                    "train_oe_fti": float(np.mean([r["oe_fti"] for r in all_recs])),
                    "train_cost_mean": float(np.mean([r["cost_mean"] for r in all_recs])),
                    "train_q_mean": float(np.mean([r["q_mean"] for r in all_recs])),
                    "lambda_pre_update": lam.value}
        ok, why = update_phase(stack, buffer, lam, it, iter_log)
        if not ok:
            with open(iter_log_path, "a", buffering=1) as f:
                log_line(f, iter_log)
            stop(why)
            break
        realized = iter_log["train_cost_mean"]
        lam.update(realized)
        lam_hist.append(lam.value)
        iter_log["lambda"] = lam.value
        iter_log["realized_cost_mean"] = realized
        iter_log["elapsed_s"] = round(time.time() - t0, 1)
        # 停止条件：λ
        if lam.value > 100:
            stops.append(f"lambda_gt_100({lam.value:.1f})")
        if len(lam_hist) >= 10 and all(lam_hist[i+1] > lam_hist[i] for i in range(len(lam_hist)-10, len(lam_hist)-1)):
            stops.append("lambda_monotone_up_10iters")
        # 停止条件：residual 饱和
        if iter_log["steering_sat_rate_iter"] > 0.8:
            sat_bad_streak += 1
        else:
            sat_bad_streak = 0
        if sat_bad_streak >= 5:
            stops.append(f"residual_sat_gt_0.8_x5(iter{it})")
        # 停止条件：critic val 正样本 MAE（iter≥3 起，连续 3 次差于全零基线）
        if it >= 3 and iter_log.get("critic_val_pos_mae") is not None and iter_log.get("critic_val_zero_pos_mae") is not None:
            if iter_log["critic_val_pos_mae"] >= iter_log["critic_val_zero_pos_mae"]:
                val_bad_streak += 1
            else:
                val_bad_streak = 0
            if val_bad_streak >= 3:
                stops.append(f"critic_val_pos_mae_worse_than_zero_x3(iter{it})")
        # 停止条件：paired（mid-eval）
        if it in MID_ITERS and time.time() - t0 < SOFT_MIDEVAL_SKIP_S:
            mid_rows = paired_eval(stack, MID_EVAL_SEEDS, f"mid_eval_iter_{it:02d}", lam, it, OUTDIR)
            check_paired_stops(pre_rows, mid_rows, f"mid{it}", stops, iter_log)
            ms = eval_stats(mid_rows)
            iter_log[f"mid{it}_stats"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in ms.items()}
        with open(iter_log_path, "a", buffering=1) as f:
            log_line(f, iter_log)
        # checkpoint（仅断点恢复用；只评估 final）
        torch.save({"iter": it, "steering": stack["steering"].state_dict(),
                    "cost_critic": stack["cost_critic"].state_dict(),
                    "lam": lam.value, "lam_hist": lam_hist,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": (torch.cuda.get_rng_state() if torch.cuda.is_available() else None)},
                   f"{OUTDIR}/pilot_state.pt")
        print(f"[iter {it}] succ={iter_log['train_success']:.3f} cost={realized:.4f} "
              f"lam={lam.value:.3f} sat={iter_log['steering_sat_rate_iter']:.3f} "
              f"elapsed={iter_log['elapsed_s']:.0f}s", flush=True)
        if stops:
            stop("; ".join(stops), {"iter": it})
            break
        if time.time() - t0 > TIME_CAP_S:
            stop(f"time_hard_cap({TIME_CAP_S}s)")
            break

    # ---- post-eval（final checkpoint 参数；loss 非有限停止或时间不足时跳过） ----
    elapsed = time.time() - t0
    skip_post = any(str(s).startswith("loss_non_finite") for s in stops) or elapsed > TIME_CAP_S - 1500
    if skip_post:
        print(f"[post-eval] skipped (stops={stops}, elapsed={elapsed:.0f}s)", flush=True)
    else:
        post_rows = paired_eval(stack, EVAL_SEEDS, "post_eval", lam, N_ITERS, OUTDIR)
        post_stats = eval_stats(post_rows)
        d = paired_diff(pre_rows, post_rows)
        n_iters_done = sum(1 for _ in open(iter_log_path))
        final = {"type": "final", "pre": pre_stats, "post": post_stats, "paired": d,
                 "iters_completed": n_iters_done, "lambda_final": lam.value,
                 "elapsed_s": round(elapsed, 1)}
        json.dump(final, open(f"{OUTDIR}/final_summary.json", "w"), ensure_ascii=False, indent=2)
        print(f"[post-eval] n={post_stats['n']} success={post_stats['success']:.3f} "
              f"(Δ{d['d_success']:+.3f}) oe_ms_peak={post_stats['oe_ms_peak']:.2f} "
              f"(Δ{d['d_oe_ms_peak']:+.2f}) oe_fti={post_stats['oe_fti']:.2f} (Δ{d['d_oe_fti']:+.2f})",
              flush=True)
    stack["env"].close()
    print(f"[PILOT DONE] elapsed={time.time()-t0:.0f}s stops={stops or 'none'}", flush=True)


if __name__ == "__main__":
    main()
