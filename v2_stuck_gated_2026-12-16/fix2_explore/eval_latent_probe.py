#!/usr/bin/env python3
"""fix2 前期机制探针（零训练，开发验证段专用，非正式门裁决）。

复用 Step 4 eval_step4.py 的环境/策略/导纳/记账口径，只改变潜向量注入规则，
与冻结 Step 3 四臂（79500-79599, +10mm, SALT=v2_dev_eval_v1）按 ep_seed 配对比较。
严禁触碰封箱段 81000-81199（硬守卫）。

模式：
  fresh_from0 : 从 chunk 0 起每个 chunk 都重新采样 w~N(0,I_28) 用 base_policy(obs,w)
                生成动作（复现 M1c full_gaussian 逐 chunk 随机注入协议在 v2 dev 的表现），
                adm15 导纳全程开启（与 Step3 adm15/rung2 口径一致）。
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque

BASE_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step4_rung2"
sys.path.insert(0, BASE_DIR)
import eval_step4 as s4  # noqa: E402  (importing reuses exact cfg/env/model setup; main not run)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from collections import deque as _deque  # noqa: E402
from src.steer_comply import EpisodeRNGSync, NormalAdmittance, StuckDetector  # noqa: E402
from stable_baselines3.dsrl.dsrl import DSRL  # noqa: E402
from utils import load_base_policy  # noqa: E402
from env_utils import ObservationWrapperRobomimic, make_robomimic_env  # noqa: E402

W_SALT = "v2_fix2_probe_fresh0_w"
OUTDIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/fix2_explore"


def run_episode_fresh_from0(env, sim, rob, fx, wrench, flt, base_policy, ep_seed, ps):
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, s4.SALT)
    q = sim.data.qpos.copy()
    q[s4.NUT_ADR] += s4.OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]
    flt.reset()
    det = StuckDetector()

    w_seed = EpisodeRNGSync.derive_seed(ps, ep_seed, W_SALT)
    gen = torch.Generator(device="cpu").manual_seed(w_seed)

    succeeded = False
    first_succ_chunk = None
    latch_chunk, latch_tier = None, None
    oe_fti, oe_ms_peak, contact_steps, n_iv_tot = 0.0, 0.0, 0, 0
    w_norms = []
    n_chunks = 0

    for ci in range(s4.MAX_CHUNKS):
        w = torch.randn(28, generator=gen, dtype=torch.float32)
        w_norms.append(float(w.norm()))
        w_in = w.reshape(1, s4.ACT, 7).to("cuda")
        obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :],
                                dtype=torch.float32, device="cuda")
        a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])

        f_sum = 0.0
        for si in range(s4.ACT):
            fr_pre = fx.read()
            a_use, finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            f_sum += float(fr_post["oe_sum_pegenv"])
            oe_fti += float(fr_post["oe_sum_pegenv"]) * s4.DT
            oe_ms_peak = max(oe_ms_peak, float(fr_post["oe_ms"]))
            contact_steps += int(float(fr_post["oe_sum_pegenv"]) > 0)
            n_iv_tot += int(bool(finfo.get("intervened", False)))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        if det.update(ci, p_end, f_sum / s4.ACT, succeeded=succeeded) and latch_chunk is None:
            latch_chunk, latch_tier = ci, det.latch_tier
        n_chunks = ci + 1
        if succeeded:
            break

    return dict(ep_seed=int(ep_seed), policy_seed=int(ps), mode="fresh_from0",
                derived_seed=int(derived), salt=s4.SALT, w_salt=W_SALT,
                outcome="success" if succeeded else "fail",
                first_succ_chunk=first_succ_chunk, n_chunks=n_chunks,
                latch_chunk=latch_chunk, latch_tier=latch_tier,
                n_w_inject=len(w_norms), w_norm_mean=round(float(np.mean(w_norms)), 4),
                oe_fti=round(oe_fti, 3), oe_ms_peak=round(oe_ms_peak, 3),
                contact_steps=int(contact_steps), dp_intervened_steps=int(n_iv_tot))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fresh_from0", choices=["fresh_from0"])
    ap.add_argument("--seed0", type=int, default=79500)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--allow-sealed", action="store_true")
    args = ap.parse_args()
    seed_lo, seed_hi = args.seed0, args.seed0 + args.n - 1
    if not args.allow_sealed and max(seed_lo, 81000) <= min(seed_hi, 81199):
        raise SystemExit("SEALED SEGMENT GUARD: 81000-81199 untouched")

    os.makedirs(OUTDIR, exist_ok=True)
    log_path = os.path.join(OUTDIR, f"{args.mode}.jsonl")
    env = make_robomimic_env(env=s4.cfg.env_name, normalization_path=s4.cfg.normalization_path,
                             low_dim_keys=s4.cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=s4.cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=s4.cfg.env.reward_offset)
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = s4.EnvForceExtractor(sim)
    wrench = s4.WrenchExtractor6D(sim, eef_site_id=rob.eef_site_id)
    base_policy = load_base_policy(s4.cfg)
    flt = NormalAdmittance(f_th=15.0)

    done = set()
    if os.path.exists(log_path):
        for line in open(log_path):
            try:
                done.add(json.loads(line)["ep_seed"])
            except Exception:
                pass
    fout = open(log_path, "a")
    for ep_seed in range(args.seed0, args.seed0 + args.n):
        if ep_seed in done:
            continue
        ps = s4.POLICY_SEEDS[(ep_seed - args.seed0) % len(s4.POLICY_SEEDS)]
        t0 = time.time()
        rec = run_episode_fresh_from0(env, sim, rob, fx, wrench, flt, base_policy, ep_seed, ps)
        rec["elapsed_s"] = round(time.time() - t0, 1)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        print(f"[{args.mode} {ep_seed}] {rec['outcome']} chunks={rec['n_chunks']} "
              f"latent_latch={rec['latch_tier']}@{rec['latch_chunk']} ({rec['elapsed_s']}s)", flush=True)
    fout.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
