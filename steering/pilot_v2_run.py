#!/usr/bin/env python3
"""Steering Pilot v2 执行单（预注册锁定版）— remaining-FTI 约束重构。

与 v1 的差异（D1 批准的主重构）：
1. 精确标签：rollout 缓冲记录逐底层步 obj×peg oe_sum；CostCritic 标签 = 当前 chunk 至
   episode 结束的 remaining oe_fti = 0.05 × Σ oe_sum（与冻结指标 object_env_fti 同口径聚合）；
   禁止 D1 的代理标签。
2. 防泄漏：CostCritic 输入 = (obs, base_noise+Δ) 共 51 维；remaining FTI 只作监督标签；
   episode 级 80/20（ep_seed % 5 == 0 → val）。
3. CostCritic 普通 MSE（弃用 w_pos=16.2）；naive 基线 = 预测训练集全局均值 remaining FTI；
   val 必须优于 naive，连续 3 次失败 → 停。
4. λ 对 realized episode oe_fti 对偶更新：λ ← max(0, λ + 0.01·(iter 实测 oe_fti 均值 − 3.61))。
5. 新停止条件：
   a. iter>3 起，realized oe_fti > 1.05×3.61 持续 3 iter 且 λ 同期完全不升 → 约束实现失效，停；
   b. critic val MAE ≥ naive 全局均值基线，连续 3 次 → 停；
   c. （mid/post paired）λ 正常上升 且 residual 饱和率>0.8 且 paired success<0 且 paired oe_fti>0 → 停。
6. paired 规则用 D1 修复版（共同 ep_seed 精确配对，非子集拒绝比较）。

PILOT_V2_SMOKE=1 仅用于启动前无训练冒烟（≤3 eps，0 更新）；正式运行不设此变量。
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
from steering.pilot_run import check_paired_stops, paired_diff, eval_stats  # D1 修复版配对规则

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
DT = 0.05
OVER_T = [1.0, 2.0, 5.0, 10.0]
DX, NUT_ADR = 0.01, 9

# ================= 预注册锁定常数（v2） =================
if os.environ.get("PILOT_V2_SMOKE") == "1":
    OUTDIR = "steering_pilot_v2_smoke"
    N_ITERS, TRAIN_EPS = 1, 1
    EVAL_SEEDS = [60000]
    MID_EVAL_SEEDS, MID_ITERS = [], set()
    CRITIC_UPDATES, STEERING_UPDATES = 0, 0     # 无训练冒烟
    TIME_CAP_S = 3600
else:
    OUTDIR = "steering_pilot_v2_2026-12-04"
    N_ITERS, TRAIN_EPS = 20, 50
    EVAL_SEEDS = [60000 + i for i in range(100)]
    MID_EVAL_SEEDS = [60000 + i for i in range(25)]
    MID_ITERS = {5, 10, 15}
    CRITIC_UPDATES, STEERING_UPDATES = 200, 100
    TIME_CAP_S = 3.5 * 3600
TRUST_REGION = 0.5
COST_TARGET = 3.61            # realized episode oe_fti 目标（pre 基线，预注册冻结）
LAM_LR, LAM_INIT = 0.01, 1.0  # 沿用 v1，不新造超参
LAM_UNRESP_EPS = 1e-9         # "λ 完全不升" 判定阈值
FTI_VIOLATE = 1.05 * COST_TARGET
LR_CRITIC = LR_STEERING = 3e-4
TORCH_SEED = 0
TRAIN_SEED_BASE = 70000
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
    oe = np.concatenate([c["oe_sum_steps"] for c in ep_chunks])   # (400,)
    rem = oe[::-1].cumsum()[::-1] * DT                            # 逐底层步 remaining
    return rem.reshape(len(ep_chunks), -1)[:, 0]                  # chunk 起点处取值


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
        # 在线不变量：chunk0 的 remaining 标签必须等于 episode oe_fti（同口径聚合验证）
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
    return [json.loads(l) for l in open(path)]


def pack_episodes(eps_list, device):
    """打包 episode chunk 为 critic 输入与标签。
    输入 = (obs, base_noise+delta_used) 共 51 维；oe_sum_steps/c_chunk 等力字段只用于标签，
    未来力序列不进入输入（tests/run_pilot_v2_tests.py::test_no_label_leakage 回归保证）。"""
    obs = np.stack([c["obs"] for e in eps_list for c in e])
    nu = np.stack([c["base_noise"] + c["delta_used"] for e in eps_list for c in e])
    lb = np.concatenate([remaining_fti_labels(e) for e in eps_list])
    return (torch.tensor(obs, dtype=torch.float32, device=device),
            torch.tensor(nu, dtype=torch.float32, device=device),
            torch.tensor(lb.astype(np.float32), device=device))


def update_phase(stack, buffer, lam, iter_no, iter_log):
    """v2：普通 MSE + naive 均值基线对照；λ 在 rollout 侧更新（见 main），此处只训 critic/steering。"""
    steering, cost_critic = stack["steering"], stack["cost_critic"]
    critic_noise = stack["model"].critic_noise
    device = next(steering.parameters()).device
    tr_eps = [e for e in buffer if e[0]["ep_seed"] % 5 != 0]
    va_eps = [e for e in buffer if e[0]["ep_seed"] % 5 == 0]
    if CRITIC_UPDATES == 0 and STEERING_UPDATES == 0:
        # 无训练冒烟：仅校验标签可算、有限、episode 划分非空
        labels_all = np.concatenate([remaining_fti_labels(e) for e in buffer])
        assert np.all(np.isfinite(labels_all)), "labels non-finite"
        assert len(tr_eps) > 0, "smoke: empty train split"
        iter_log.update({"smoke_labels_finite": True,
                         "smoke_label_mean": round(float(labels_all.mean()), 6),
                         "smoke_label_chunk0": round(float(remaining_fti_labels(buffer[0])[0]), 6)})
        return True, None

    obs_t, nu_t, lb_t = pack_episodes(tr_eps, device)
    obs_v, nu_v, lb_v = pack_episodes(va_eps, device)
    naive_val_mae = float(torch.abs(lb_v - lb_t.mean()).mean())   # naive：预测全局均值

    opt_c = torch.optim.Adam(cost_critic.parameters(), lr=LR_CRITIC)
    opt_s = torch.optim.Adam(steering.parameters(), lr=LR_STEERING)
    loss_c = None
    for _ in range(CRITIC_UPDATES):
        pred = cost_critic(obs_t, nu_t)
        loss_c = torch.nn.functional.mse_loss(pred, lb_t)          # 普通 MSE（弃用 w_pos）
        opt_c.zero_grad(); loss_c.backward(); opt_c.step()
    if loss_c is not None and not torch.isfinite(loss_c):
        return False, "loss_non_finite(critic)"
    if loss_c is not None:
        iter_log["critic_train_loss"] = round(float(loss_c.detach().cpu()), 6)
    with torch.no_grad():
        pv = cost_critic(obs_v, nu_v)
        val_mae = float((pv - lb_v).abs().mean())
    iter_log.update({"critic_val_mae": round(val_mae, 6),
                     "critic_val_naive_mae": round(naive_val_mae, 6),
                     "critic_val_beats_naive": bool(val_mae < naive_val_mae)})

    bn_t = torch.tensor(np.stack([c["base_noise"] for e in tr_eps for c in e]),
                        dtype=torch.float32, device=device)
    steering.reset_stats()
    loss_s = None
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
    lam = AdaptiveLagrangian(init=LAM_INIT, lr=LAM_LR, target=COST_TARGET)
    t0 = time.time()
    header = {"type": "run_header", "spec": "steering pilot v2 (locked)",
              "label": "remaining episode oe_fti (exact, per-substep oe_sum)",
              "trust_region": TRUST_REGION, "cost_target": COST_TARGET, "lam_lr": LAM_LR,
              "critic_loss": "plain_mse", "val_baseline": "global_mean_remaining_fti",
              "n_iters": N_ITERS, "train_eps": TRAIN_EPS,
              "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]], "train_seed_base": TRAIN_SEED_BASE,
              "critic_updates": CRITIC_UPDATES, "steering_updates": STEERING_UPDATES,
              "lr_critic": LR_CRITIC, "lr_steering": LR_STEERING,
              "torch_seed": TORCH_SEED, "ckpt": CKPT, "dx": DX,
              "smoke": os.environ.get("PILOT_V2_SMOKE") == "1"}
    hdr_path = f"{OUTDIR}/run_header.json"
    if not os.path.exists(hdr_path):
        json.dump(header, open(hdr_path, "w"), ensure_ascii=False, indent=2)

    iter_log_path = f"{OUTDIR}/iter_log.jsonl"
    stop_path = f"{OUTDIR}/STOP.json"

    def stop(reason, extra=None):
        rec = {"stop_reason": reason, "elapsed_s": round(time.time() - t0, 1), **(extra or {})}
        json.dump(rec, open(stop_path, "w"), ensure_ascii=False, indent=2)
        print(f"[STOP] {reason}", flush=True)

    pre_rows = paired_eval(stack, EVAL_SEEDS, "pre_eval", lam, 0, OUTDIR)
    pre_stats = eval_stats(pre_rows)
    print(f"[pre-eval] n={pre_stats['n']} success={pre_stats['success']:.3f} "
          f"oe_ms_peak={pre_stats['oe_ms_peak']:.2f} oe_fti={pre_stats['oe_fti']:.2f}", flush=True)

    buffer = []
    lam_hist, val_bad_streak = [], 0
    fti_violate_streak, lam_unresp_streak = 0, 0
    stops = []
    done_iters = set()
    if os.path.exists(iter_log_path):
        for line in open(iter_log_path):
            try:
                done_iters.add(json.loads(line)["iter"])
            except Exception:
                pass
    for it in sorted(done_iters):   # 崩溃续跑：恢复缓冲
        p = f"{OUTDIR}/buffer_iter_{it:02d}.npz"
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            for ep in meta:
                sel = (z["ep_seeds"] == ep["ep_seed"])
                eps_chunks = [{"obs": o, "base_noise": b, "delta_used": d,
                               "oe_sum_steps": s, "c_chunk": float(cc), "ep_seed": int(ep["ep_seed"])}
                              for o, b, d, s, cc in zip(z["obs"][sel], z["base_noise"][sel],
                                                        z["delta_used"][sel], z["oe_sum_steps"][sel],
                                                        z["c_chunk"][sel])]
                buffer.append(eps_chunks)

    prev_eval_lam = lam.value
    for it in range(1, N_ITERS + 1):
        if it in done_iters:
            continue
        if time.time() - t0 > SOFT_ITER_SKIP_S:
            stop(f"time_soft_cap_before_iter_{it}")
            break
        seeds = [TRAIN_SEED_BASE + (it - 1) * TRAIN_EPS + j for j in range(TRAIN_EPS)]
        if os.environ.get("PILOT_V2_SMOKE") == "1":
            seeds = [70001]   # 70000 % 5 == 0 会使 smoke 的 train 子集为空，避开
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
        # npz 部分恢复合并：若上次崩溃在 iter 中途，旧 npz 中已完成 episode 的 chunk 需并入
        buf_npz = f"{OUTDIR}/buffer_iter_{it:02d}.npz"
        all_eps_chunks = list(iter_chunks)
        if os.path.exists(buf_npz) and len(iter_chunks) < TRAIN_EPS:
            z = np.load(buf_npz, allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            have = {e[0]["ep_seed"] for e in iter_chunks}
            for ep in meta:
                if ep["ep_seed"] in have:
                    continue
                sel = (z["ep_seeds"] == ep["ep_seed"])
                all_eps_chunks.append([{"obs": o, "base_noise": b, "delta_used": d,
                                        "oe_sum_steps": s, "c_chunk": float(cc),
                                        "ep_seed": int(ep["ep_seed"])}
                                       for o, b, d, s, cc in zip(z["obs"][sel], z["base_noise"][sel],
                                                                 z["delta_used"][sel], z["oe_sum_steps"][sel],
                                                                 z["c_chunk"][sel])])
        np.savez(buf_npz,
                 obs=np.stack([c["obs"] for e in all_eps_chunks for c in e]),
                 base_noise=np.stack([c["base_noise"] for e in all_eps_chunks for c in e]),
                 delta_used=np.stack([c["delta_used"] for e in all_eps_chunks for c in e]),
                 oe_sum_steps=np.stack([c["oe_sum_steps"] for e in all_eps_chunks for c in e]),
                 c_chunk=np.array([c["c_chunk"] for e in all_eps_chunks for c in e], dtype=np.float64),
                 ep_seeds=np.array([c["ep_seed"] for e in all_eps_chunks for c in e], dtype=np.int64),
                 meta=json.dumps([{"ep_seed": e[0]["ep_seed"]} for e in all_eps_chunks]))
        buffer.extend(all_eps_chunks)
        all_recs = [json.loads(l) for l in open(ep_path)]
        realized_fti = float(np.mean([r["oe_fti"] for r in all_recs]))
        iter_log = {"iter": it, "n_buffer_eps": len(buffer),
                    "train_success": float(np.mean([r["success_native"] for r in all_recs])),
                    "train_oe_ms_peak": float(np.mean([r["oe_ms_peak"] for r in all_recs])),
                    "train_oe_fti": realized_fti,
                    "train_q_mean": float(np.mean([r["q_mean"] for r in all_recs])),
                    "lambda_pre_update": lam.value}
        ok, why = update_phase(stack, buffer, lam, it, iter_log)
        if not ok:
            with open(iter_log_path, "a", buffering=1) as f:
                log_line(f, iter_log)
            stop(why)
            break
        # λ 对 realized episode oe_fti 对偶更新
        lam_prev = lam.value
        lam.update(realized_fti)
        lam_hist.append(lam.value)
        iter_log["lambda"] = lam.value
        iter_log["realized_fti"] = realized_fti
        iter_log["elapsed_s"] = round(time.time() - t0, 1)
        # 停止：λ 发散
        if lam.value > 100:
            stops.append(f"lambda_gt_100({lam.value:.1f})")
        if len(lam_hist) >= 10 and all(lam_hist[i+1] > lam_hist[i] for i in range(len(lam_hist)-10, len(lam_hist)-1)):
            stops.append("lambda_monotone_up_10iters")
        # 停止（新 a）：约束违规持续 3 iter 且 λ 完全不升 → 约束实现失效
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
        # 停止（新 b）：critic val 连续 3 次不优于 naive 均值基线
        if iter_log.get("critic_val_beats_naive") is False:
            val_bad_streak += 1
        else:
            val_bad_streak = 0
        if val_bad_streak >= 3:
            stops.append(f"critic_val_worse_than_naive_x3(iter{it})")
        # mid-eval paired 检查（含新 c）
        if it in MID_ITERS and time.time() - t0 < SOFT_MIDEVAL_SKIP_S:
            mid_rows = paired_eval(stack, MID_EVAL_SEEDS, f"mid_eval_iter_{it:02d}", lam, it, OUTDIR)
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
        torch.save({"iter": it, "steering": stack["steering"].state_dict(),
                    "cost_critic": stack["cost_critic"].state_dict(),
                    "lam": lam.value, "lam_hist": lam_hist},
                   f"{OUTDIR}/pilot_state.pt")
        print(f"[iter {it}] succ={iter_log['train_success']:.3f} fti={realized_fti:.3f} "
              f"lam={lam.value:.4f} sat={iter_log.get('steering_sat_rate_iter', 0):.3f} "
              f"val_mae={iter_log.get('critic_val_mae')} naive={iter_log.get('critic_val_naive_mae')} "
              f"elapsed={iter_log['elapsed_s']:.0f}s", flush=True)
        if stops:
            stop("; ".join(stops), {"iter": it})
            break
        if time.time() - t0 > TIME_CAP_S:
            stop(f"time_hard_cap({TIME_CAP_S}s)")
            break

    # post-eval（final 参数；loss 非有限或时间不足时跳过）
    elapsed = time.time() - t0
    skip_post = any(str(s).startswith("loss_non_finite") for s in stops) or elapsed > TIME_CAP_S - 1500
    if skip_post:
        print(f"[post-eval] skipped (stops={stops}, elapsed={elapsed:.0f}s)", flush=True)
    else:
        post_rows = paired_eval(stack, EVAL_SEEDS, "post_eval", lam, N_ITERS, OUTDIR)
        post_stats = eval_stats(post_rows)
        d = paired_diff(pre_rows, post_rows)
        check_paired_stops(pre_rows, post_rows, "post", [], {})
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
    print(f"[PILOT v2 DONE] elapsed={time.time()-t0:.0f}s stops={stops or 'none'}", flush=True)


if __name__ == "__main__":
    main()
