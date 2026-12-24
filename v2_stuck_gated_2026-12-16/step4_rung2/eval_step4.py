#!/usr/bin/env python3
"""Step 4 (v2, 2026-12-23)：验证段 rung2 臂评估——力螺旋记忆 PPO 闭环恢复。

段纪律：79500–79599 开发验证段（100 局），**严禁触碰 81000–81199 封箱段**。
协议与 eval_step3.py 逐位对齐：+10mm 螺母偏移、ACT=4、MAX_CHUNKS=100、
ps 1–5 轮转 (ep_seed-seed0)%5、同一 SALT `v2_dev_eval_v1` 逐位配对
（与 step3 四臂 jsonl 同 ep_seed 可比）。

rung2 臂：
  adm15 标称相与检测器与 step3 完全一致；锁存后由训练好的
  SphericalGaussianLatentActorCritic（63D = obs23 + 4×10D hist）每 chunk
  输出 w（默认确定性 mu，--sampled 可切采样口径），注入底座 DP 的 DDIM 初始噪声。
  hist 口径与题库采集/训练环境一致（F̄/25N、τ̄/1.5N·m、Δp/0.02m、c_act）。

用法：python eval_step4.py --ckpt v2_stuck_gated_2026-12-16/step4_rung2/ckpt_latest.pt
断点续跑：按 jsonl 已有 ep_seed 去重。原子 append+flush。
"""
import argparse
import json
import math
import os
import sys
import time
import hashlib
import warnings
from collections import deque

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
from stable_baselines3.dsrl.dsrl import DSRL
from src.steer_comply import (EpisodeRNGSync, EnvForceExtractor, NormalAdmittance,
                              StuckDetector, WrenchExtractor6D)
from src.steer_comply.wrench_ppo import SphericalGaussianLatentActorCritic

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
OUTDIR = "v2_stuck_gated_2026-12-16/step4_rung2"
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
DT = 0.05
SALT = "v2_dev_eval_v1"
POLICY_SEEDS = [1, 2, 3, 4, 5]
HIST_LEN = 4


def run_episode(env, sim, rob, fx, wrench, flt, models, base_policy, actor,
                ep_seed, ps, sampled, rng_act):
    model = models[ps]
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
    obs = env.step(np.zeros(7))[0]
    flt.reset()
    det = StuckDetector()
    hist = deque(maxlen=HIST_LEN)

    succeeded = False
    first_succ_chunk = None
    latch_chunk, latch_tier = None, None
    n_w_inject = 0
    oe_fti = 0.0
    oe_ms_peak = 0.0
    contact_steps = 0
    dp_intervened_steps = 0
    w_norms = []
    chunks_log = []

    for ci in range(MAX_CHUNKS):
        if det.latched and not succeeded:
            # ---- rung2：PPO actor 闭环选 w ----
            entries = list(hist)
            if len(entries) < HIST_LEN:
                entries = [np.zeros(10)] * (HIST_LEN - len(entries)) + entries
            obs63 = np.concatenate([np.asarray(obs, dtype=np.float64)] +
                                   [np.asarray(e2, dtype=np.float64) for e2 in entries]).astype(np.float32)
            obs_t = torch.as_tensor(obs63[None, :], dtype=torch.float32, device="cuda")
            with torch.no_grad():
                if sampled:
                    w_t, _lp, _v = actor.sample_seeded(obs_t, rng_act)
                else:
                    w_t, _v = actor.act_deterministic(obs_t)
            w = w_t[0].detach().cpu().numpy()
            w_norms.append(float(np.linalg.norm(w)))
            n_w_inject += 1
            w_in = torch.as_tensor(w.reshape(1, ACT, 7), dtype=torch.float32, device="cuda")
            obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :],
                                    dtype=torch.float32, device="cuda")
            a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])
        else:
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a

        f_sum = 0.0
        w_sum = np.zeros(6, dtype=np.float64)
        n_iv = 0
        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        for si in range(ACT):
            fr_pre = fx.read()
            a_use, finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            f_sum += float(fr_post["oe_sum_pegenv"])
            oe_fti += float(fr_post["oe_sum_pegenv"]) * DT
            oe_ms_peak = max(oe_ms_peak, float(fr_post["oe_ms"]))
            contact_steps += int(float(fr_post["oe_sum_pegenv"]) > 0)
            w_sum += wrench.get_wrench_world()
            n_iv += int(bool(finfo.get("intervened", False)))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci
        dp_intervened_steps += n_iv
        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        eef_z = float(p_end[2])
        disp_step = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        f_mean = f_sum / ACT
        w_mean = w_sum / ACT
        hist.append(np.concatenate([w_mean[:3] / 25.0, w_mean[3:6] / 1.5,
                                    (p_end - p_start) / 0.02, [n_iv / ACT]]))
        if det.update(ci, p_end, f_mean, succeeded=succeeded) and latch_chunk is None:
            latch_chunk, latch_tier = ci, det.latch_tier
        chunks_log.append([ci, round(eef_z, 6), round(disp_step, 4), round(f_mean, 4),
                           bool(succeeded)])
        if succeeded:
            break
    return dict(ep_seed=int(ep_seed), policy_seed=ps, arm="rung2",
                derived_seed=int(derived), salt=SALT,
                outcome="success" if succeeded else "fail",
                first_succ_chunk=first_succ_chunk, n_chunks=len(chunks_log),
                latch_chunk=latch_chunk, latch_tier=latch_tier,
                n_w_inject=n_w_inject,
                w_norm_mean=round(float(np.mean(w_norms)), 4) if w_norms else None,
                oe_fti=round(oe_fti, 3), oe_ms_peak=round(oe_ms_peak, 3),
                contact_steps=contact_steps,
                dp_intervened_steps=dp_intervened_steps,
                macro_intervened_steps=0,
                chunks=chunks_log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed0", type=int, default=79500)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--sampled", action="store_true",
                    help="采样口径（默认确定性 mu）；采样时每局独立流 v2_rung2_eval_v1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--outdir", default="",
                    help="输出目录（默认取 ckpt 所在目录，避免污染旧 run 数据）")
    ap.add_argument("--allow-sealed", action="store_true",
                    help="显式允许评测 81000-81199 封箱段（必须另行报批后方可使用）")
    args = ap.parse_args()

    seed_lo, seed_hi = args.seed0, args.seed0 + args.n - 1
    if not args.allow_sealed and max(seed_lo, 81000) <= min(seed_hi, 81199):
        raise SystemExit(f"SEALED SEGMENT GUARD: seed range [{seed_lo},{seed_hi}] overlaps "
                         "81000-81199; separate approval + --allow-sealed required")

    outdir = args.outdir or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(outdir, exist_ok=True)
    arm_name = "rung2" + ("_sampled" if args.sampled else "") + args.tag
    log_path = os.path.join(outdir, f"step4_{arm_name}.jsonl")
    ck_sha = hashlib.sha256(open(args.ckpt, "rb").read()).hexdigest()[:16]
    print(f"eval output: {log_path} ckpt_sha256_16={ck_sha}", flush=True)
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
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda",
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    flt = NormalAdmittance(f_th=15.0)

    actor = SphericalGaussianLatentActorCritic().to("cuda")
    ck = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    actor.load_state_dict(ck["model"])
    actor.eval()
    print(f"actor loaded: {args.ckpt} (iter={ck.get('iter_idx')}, "
          f"episodes={ck.get('episodes_done')})", flush=True)

    done = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["ep_seed"])
                except Exception:
                    pass
    print(f"arm={arm_name} resume: {len(done)} eps done", flush=True)

    fout = open(log_path, "a")
    for ep_seed in range(args.seed0, args.seed0 + args.n):
        if ep_seed in done:
            continue
        ps = POLICY_SEEDS[(ep_seed - args.seed0) % len(POLICY_SEEDS)]
        rng_act = torch.Generator().manual_seed(
            EpisodeRNGSync.derive_seed(ps, ep_seed, "v2_rung2_eval_v1")) if args.sampled else None
        t0 = time.time()
        rec = run_episode(env, sim, rob, fx, wrench, flt, models, base_policy,
                          actor, ep_seed, ps, args.sampled, rng_act)
        rec["elapsed_s"] = round(time.time() - t0, 1)
        rec["ckpt_sha256_16"] = ck_sha
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        print(f"[{arm_name} {ep_seed}] ps={ps} {rec['outcome']} chunks={rec['n_chunks']} "
              f"latch={rec['latch_tier']}@{rec['latch_chunk']} w_inj={rec['n_w_inject']} "
              f"({rec['elapsed_s']}s)", flush=True)
    fout.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
