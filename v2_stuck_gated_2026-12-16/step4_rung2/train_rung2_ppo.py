#!/usr/bin/env python3
"""Step 4 (v2, 2026-12-23)：Rung-2 力螺旋记忆球面高斯 PPO 训练器。

依据 docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16 §2.2/§2.3/§4.5 与
`数据更新记录_2026-12-18.md` §7「明天 Step 4 开工清单」执行：

- 题库：step2_snapshot/stuck_snapshots_merged.pkl（260 快照，训练段 760000-760999）；
- tier 分层用 disp 重推标签（tier_rederive_disp.jsonl，CL-001 副作用处置）；
- C 档走丢型（hist max|F|<1N，22 个）采样降权 ×0.25；
- 每快照 episode 显式 seed = sha256("v2_rung2_recovery:{derived_seed}:{visit}")（DeepSeek 契约②）；
- 策略：SphericalGaussianLatentActorCritic（63D->28D，末层零初始化 => Epoch-0 = N(0,I_28) 先验）；
- 损失 = PPO-clip + 0.5*MSE(value) - 0.005*entropy + 0.02*KL(pi||N(0,I))（执行书 §4.5 逐字）；
- 规模 ≥3000 个 ≤25-chunk 快照回合；单卡 V100 预算 3-5h，默认 4.5h 硬顶；
- 严禁触碰 81000-81199 封箱段（本脚本只用题库快照，不做全局长局评估）。

用法：
  # Epoch-0 先验冒烟（零初始化网络，不更新，验证管线 + 先验恢复率量级）
  python train_rung2_ppo.py --smoke_prior 60
  # 正式训练（断点自动续跑）
  python train_rung2_ppo.py --total_episodes 3200 --episodes_per_iter 64
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

import numpy as np
import torch

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)

from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from utils import load_base_policy
from src.steer_comply import (EnvForceExtractor, NormalAdmittance, WrenchExtractor6D,
                              EpisodeRNGSync)
from src.steer_comply.recovery_env import (StuckSnapshotRecoveryEnv, LATENT_DIM,
                                           OBS_DIM, ACT)
from src.steer_comply.wrench_ppo import SphericalGaussianLatentActorCritic

OUTDIR = "v2_stuck_gated_2026-12-16/step4_rung2"
SNAP_PKL = "v2_stuck_gated_2026-12-16/step2_snapshot/stuck_snapshots_merged.pkl"
TIER_JSONL = "v2_stuck_gated_2026-12-16/step2_snapshot/tier_rederive_disp.jsonl"
CFG_PATH = "cfg/robomimic/dsrl_square.yaml"
RECOVERY_SALT = "v2_rung2_recovery"
LOST_WEIGHT = 0.25                      # C 档走丢型降权
GAMMA, LAM = 0.99, 0.95
CLIP_EPS = 0.2
LR = 3e-4
EPOCHS = 4
MINIBATCH = 512
VF_COEF = 0.5
ENT_COEF = 0.005
KL_COEF = 0.02
MAX_GRAD_NORM = 0.5
DEVICE = "cuda"


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def ep_action_seed(derived_seed: int, visit: int) -> int:
    raw = f"{RECOVERY_SALT}:{derived_seed}:{visit}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], byteorder="little")


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_env_and_bank():
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim = e.sim
    rob = e.robots[0]
    fx = EnvForceExtractor(sim)
    wrench = WrenchExtractor6D(sim, eef_site_id=rob.eef_site_id)
    base_policy = load_base_policy(cfg)
    flt = NormalAdmittance(f_th=15.0)

    with open(SNAP_PKL, "rb") as f:
        snapshots = pickle.load(f)
    tier_map = {}
    with open(TIER_JSONL) as f:
        for line in f:
            r = json.loads(line)
            tier_map[int(r["ep_seed"])] = r["disp_tier_at_latch"]
    renv = StuckSnapshotRecoveryEnv(env, e, sim, rob, fx, wrench, flt, base_policy,
                                    snapshots, max_chunks=25, device=DEVICE)
    # 采样权重：C 档走丢型降权
    weights = np.ones(len(snapshots), dtype=np.float64)
    n_lost = 0
    for i, s in enumerate(snapshots):
        if StuckSnapshotRecoveryEnv.lost_type(s):
            weights[i] = LOST_WEIGHT
            n_lost += 1
    weights /= weights.sum()
    return renv, snapshots, tier_map, weights, n_lost


def run_episode(renv, model, snap_idx, gen, greedy=False):
    """跑一个 ≤25-chunk 快照回合；返回 (transitions, summary, infos)。"""
    obs = renv.reset(snap_idx)
    trans = []
    infos = []
    w_norms = []
    done = False
    while not done:
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            if greedy:
                w_t, val = model.act_deterministic(obs_t)
                logp = torch.zeros(1, device=DEVICE)
            else:
                w_t, logp, val = model.sample_seeded(obs_t, gen)
        w = w_t[0].detach().cpu().numpy()
        w_norms.append(float(np.linalg.norm(w)))
        obs_next, reward, done, info = renv.step(w)
        trans.append(dict(obs=obs, act=w.astype(np.float32),
                          logp=float(logp[0]), val=float(val[0]),
                          rew=float(reward), done=bool(done)))
        infos.append(info)
        obs = obs_next
    summ = renv.episode_summary()
    summ["w_norm_mean"] = round(float(np.mean(w_norms)), 4)
    return trans, summ, infos


def gae_episode(trans):
    T = len(trans)
    adv = np.zeros(T, dtype=np.float64)
    lastgae = 0.0
    for t in reversed(range(T)):
        nextval = trans[t + 1]["val"] if t + 1 < T else 0.0
        nnt = 0.0 if trans[t]["done"] else 1.0
        delta = trans[t]["rew"] + GAMMA * nextval * nnt - trans[t]["val"]
        lastgae = delta + GAMMA * LAM * nnt * lastgae
        adv[t] = lastgae
    ret = adv + np.array([tr["val"] for tr in trans], dtype=np.float64)
    return adv, ret


def ppo_update(model, opt, batch, sampler_rng):
    obs = torch.as_tensor(batch["obs"], device=DEVICE)
    act = torch.as_tensor(batch["act"], device=DEVICE)
    old_logp = torch.as_tensor(batch["logp"], device=DEVICE)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=DEVICE)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=DEVICE)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = obs.shape[0]
    idxs = np.arange(n)
    agg = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, kl=0.0, clipfrac=0.0, n_upd=0)
    for _ in range(EPOCHS):
        sampler_rng.shuffle(idxs)
        for s0 in range(0, n, MINIBATCH):
            mb = torch.as_tensor(idxs[s0:s0 + MINIBATCH], device=DEVICE, dtype=torch.long)
            dist, val = model(obs[mb])
            logp = dist.log_prob(act[mb]).sum(dim=-1)
            ratio = torch.exp(logp - old_logp[mb])
            surr1 = ratio * adv[mb]
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv[mb]
            policy_loss = -torch.min(surr1, surr2).mean()
            value_mse = (ret[mb] - val).pow(2).mean()
            entropy = dist.entropy().sum(dim=-1).mean()
            kl = SphericalGaussianLatentActorCritic.kl_to_standard_normal(dist)
            loss = policy_loss + VF_COEF * value_mse - ENT_COEF * entropy + KL_COEF * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            agg["policy_loss"] += float(policy_loss)
            agg["value_loss"] += float(value_mse)
            agg["entropy"] += float(entropy)
            agg["kl"] += float(kl)
            agg["clipfrac"] += float(((ratio - 1.0).abs() > CLIP_EPS).float().mean())
            agg["n_upd"] += 1
    for k in ("policy_loss", "value_loss", "entropy", "kl", "clipfrac"):
        agg[k] /= max(agg["n_upd"], 1)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total_episodes", type=int, default=3200)
    ap.add_argument("--episodes_per_iter", type=int, default=64)
    ap.add_argument("--max_hours", type=float, default=4.5,
                    help="训练时间硬顶（小时）；<=0 表示不限时跑满 total_episodes")
    ap.add_argument("--outdir", default=OUTDIR,
                    help="本 run 独立输出目录；代码修复后必须换新目录全新起跑（append-only）")
    ap.add_argument("--allow-code-change-resume", action="store_true",
                    help="显式允许跨代码哈希断点续跑（默认拒绝，防混跑）")
    ap.add_argument("--smoke_prior", type=int, default=0,
                    help=">0：用零初始化先验跑 N 回合（不更新），验证管线后退出")
    args = ap.parse_args()

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    ep_log_path = os.path.join(outdir, "step4_episodes.jsonl")
    it_log_path = os.path.join(outdir, "step4_iters.jsonl")
    ckpt_latest = os.path.join(outdir, "ckpt_latest.pt")
    meta_path = os.path.join(outdir, "step4_run_meta.json")

    cur_code_hashes = dict(
        train_py=sha256_16(__file__),
        wrench_ppo_py=sha256_16("src/steer_comply/wrench_ppo.py"),
        recovery_env_py=sha256_16("src/steer_comply/recovery_env.py"),
    )

    renv, snapshots, tier_map, weights, n_lost = build_env_and_bank()
    tiers = {}
    for s in snapshots:
        t = tier_map.get(int(s["meta"]["ep_seed"]), "unknown")
        tiers[t] = tiers.get(t, 0) + 1
    print(f"bank: {len(snapshots)} snaps, lost-type={n_lost} (weight x{LOST_WEIGHT}), "
          f"disp tiers={tiers}", flush=True)

    model = SphericalGaussianLatentActorCritic(obs_dim=OBS_DIM, act_dim=LATENT_DIM).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    sampler_seed = EpisodeRNGSync.derive_seed(0, 0, "v2_rung2_sampler")
    sampler_rng = np.random.default_rng(sampler_seed)

    start_time = time.time()
    episodes_done = 0
    iter_idx = 0
    visit_counts = {}

    # ---------------- run meta（DeepSeek 契约：cfg/normalization/ckpt 哈希） ----------------
    if not os.path.exists(meta_path):
        meta = dict(
            created=time.strftime("%Y-%m-%d %H:%M:%S"),
            script=__file__,
            spec="docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md",
            code_fix="CL-002: _bounded_mu origin Jacobian=I (was 0, locking zero-init mu_head)",
            hyper=dict(total_episodes=args.total_episodes,
                       episodes_per_iter=args.episodes_per_iter,
                       max_hours=args.max_hours,
                       max_chunks=25, gamma=GAMMA, lam=LAM, clip=CLIP_EPS, lr=LR,
                       epochs=EPOCHS, minibatch=MINIBATCH, vf_coef=VF_COEF,
                       ent_coef=ENT_COEF, kl_coef=KL_COEF,
                       max_grad_norm=MAX_GRAD_NORM, lost_weight=LOST_WEIGHT,
                       r_max=model.r_max, obs_dim=OBS_DIM, act_dim=LATENT_DIM),
            hashes=dict(cfg_yaml=sha256_16(CFG_PATH),
                        normalization_npz=sha256_16(cfg.normalization_path),
                        base_policy_ckpt=sha256_16(cfg.base_policy_path),
                        snapshot_pkl=sha256_16(SNAP_PKL),
                        tier_jsonl=sha256_16(TIER_JSONL),
                        **cur_code_hashes),
            sampler_seed=int(sampler_seed),
            recovery_salt=RECOVERY_SALT,
            sealed_segment="81000-81199 UNTOUCHED",
        )
        with open(meta_path + ".tmp", "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        os.replace(meta_path + ".tmp", meta_path)
        print(f"meta written: {meta_path}", flush=True)

    # ---------------- 冒烟模式：Epoch-0 先验 ----------------
    if args.smoke_prior > 0:
        smoke_path = os.path.join(outdir, "step4_smoke_prior.jsonl")
        with open(smoke_path, "a") as fout:
            n_succ = 0
            per_tier = {}
            for i in range(args.smoke_prior):
                idx = int(sampler_rng.choice(len(snapshots), p=weights))
                meta_s = snapshots[idx]["meta"]
                seed_i = ep_action_seed(int(meta_s["derived_seed"]), 0)
                gen = torch.Generator().manual_seed(seed_i)
                t0 = time.time()
                trans, summ, _ = run_episode(renv, model, idx, gen)
                tier = tier_map.get(summ["ep_seed"], "unknown")
                summ.update(mode="smoke_prior", visit=0, ep_rng_seed=seed_i,
                            tier_disp=tier, lost=bool(weights[idx] < 1.0),
                            elapsed_s=round(time.time() - t0, 2))
                fout.write(json.dumps(summ) + "\n")
                fout.flush()
                n_succ += int(summ["success"])
                st = per_tier.setdefault(tier, [0, 0])
                st[0] += int(summ["success"])
                st[1] += 1
                print(f"[smoke {i + 1}/{args.smoke_prior}] snap={summ['ep_seed']} "
                      f"tier={tier} succ={summ['success']} chunks={summ['n_chunks']} "
                      f"w|mean|={summ['w_norm_mean']} ({summ['elapsed_s']}s)", flush=True)
        rate = n_succ / args.smoke_prior
        print(f"SMOKE_DONE prior_recovery={rate:.3f} ({n_succ}/{args.smoke_prior}) "
              f"per_tier={per_tier}", flush=True)
        return

    # ---------------- 续跑（默认要求代码哈希与 meta 一致，防跨版本混跑） ----------------
    if os.path.exists(ckpt_latest):
        if not args.allow_code_change_resume:
            prev_meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
            prev_code = {k: prev_meta.get("hashes", {}).get(k) for k in cur_code_hashes}
            if prev_code != cur_code_hashes:
                raise RuntimeError(
                    f"Refuse resume: code hashes changed ({prev_code} -> {cur_code_hashes}); "
                    "use a fresh --outdir for a clean run")
        ck = torch.load(ckpt_latest, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        iter_idx = ck["iter_idx"]
        episodes_done = ck["episodes_done"]
        visit_counts = {int(k): int(v) for k, v in ck["visit_counts"].items()}
        sampler_rng.bit_generator.state = ck["sampler_rng_state"]
        print(f"resume: iter={iter_idx} episodes_done={episodes_done}", flush=True)

    f_ep = open(ep_log_path, "a")
    f_it = open(it_log_path, "a")
    succ_window = []
    def time_up():
        return args.max_hours > 0 and (time.time() - start_time > args.max_hours * 3600)

    while episodes_done < args.total_episodes:
        if time_up():
            print(f"TIME_BUDGET reached at iter={iter_idx} episodes={episodes_done}", flush=True)
            break
        iter_idx += 1
        batch_trans = []
        iter_succ = 0
        iter_chunks = []
        t_iter = time.time()
        for _ in range(args.episodes_per_iter):
            if episodes_done >= args.total_episodes:
                break
            if time_up():
                break
            idx = int(sampler_rng.choice(len(snapshots), p=weights))
            ep_seed = int(snapshots[idx]["meta"]["ep_seed"])
            derived = int(snapshots[idx]["meta"]["derived_seed"])
            visit = visit_counts.get(ep_seed, 0)
            visit_counts[ep_seed] = visit + 1
            gen = torch.Generator().manual_seed(ep_action_seed(derived, visit))
            trans, summ, _ = run_episode(renv, model, idx, gen)
            adv, ret = gae_episode(trans)
            for t, tr in enumerate(trans):
                tr["adv"] = adv[t]
                tr["ret"] = ret[t]
            batch_trans.extend(trans)
            episodes_done += 1
            iter_succ += int(summ["success"])
            iter_chunks.append(summ["n_chunks"])
            succ_window.append(int(summ["success"]))
            if len(succ_window) > 200:
                succ_window = succ_window[-200:]
            tier = tier_map.get(summ["ep_seed"], "unknown")
            summ.update(iter=iter_idx, ep_global=episodes_done, visit=visit,
                        ep_rng_seed=ep_action_seed(derived, visit),
                        tier_disp=tier, lost=bool(weights[idx] < 1.0))
            f_ep.write(json.dumps(summ) + "\n")
        f_ep.flush()

        if len(batch_trans) == 0:
            break
        batch = dict(
            obs=np.stack([tr["obs"] for tr in batch_trans]).astype(np.float32),
            act=np.stack([tr["act"] for tr in batch_trans]).astype(np.float32),
            logp=np.array([tr["logp"] for tr in batch_trans], dtype=np.float32),
            adv=np.array([tr["adv"] for tr in batch_trans], dtype=np.float32),
            ret=np.array([tr["ret"] for tr in batch_trans], dtype=np.float32),
        )
        stats = ppo_update(model, opt, batch, sampler_rng)
        ck_name = f"ckpt_iter{iter_idx:04d}.pt" if iter_idx % 10 == 0 else None
        atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(),
                               iter_idx=iter_idx, episodes_done=episodes_done,
                               visit_counts=visit_counts,
                               sampler_rng_state=sampler_rng.bit_generator.state),
                          ckpt_latest)
        if ck_name:
            atomic_torch_save(dict(model=model.state_dict(), iter_idx=iter_idx,
                                   episodes_done=episodes_done),
                              os.path.join(outdir, ck_name))
        rec = dict(iter=iter_idx, episodes_done=episodes_done,
                   iter_succ_rate=round(iter_succ / max(len(iter_chunks), 1), 4),
                   succ_rate_last200=round(float(np.mean(succ_window)), 4),
                   mean_chunks=round(float(np.mean(iter_chunks)), 2),
                   **{k: round(v, 6) for k, v in stats.items() if k != "n_upd"},
                   iter_s=round(time.time() - t_iter, 1),
                   total_s=round(time.time() - start_time, 1),
                   ckpt=ck_name or "ckpt_latest.pt")
        f_it.write(json.dumps(rec) + "\n")
        f_it.flush()
        print(f"[iter {iter_idx}] eps={episodes_done}/{args.total_episodes} "
              f"succ_it={rec['iter_succ_rate']} succ200={rec['succ_rate_last200']} "
              f"chunks={rec['mean_chunks']} piL={stats['policy_loss']:.4f} "
              f"kl={stats['kl']:.4f} ent={stats['entropy']:.2f} "
              f"({rec['iter_s']}s it, {rec['total_s']}s tot)", flush=True)

    f_ep.close()
    f_it.close()
    print(f"TRAIN_DONE episodes={episodes_done} iters={iter_idx} "
          f"total_s={round(time.time() - start_time, 1)}", flush=True)


if __name__ == "__main__":
    main()
