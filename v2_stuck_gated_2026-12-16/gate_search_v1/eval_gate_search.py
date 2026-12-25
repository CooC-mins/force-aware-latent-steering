#!/usr/bin/env python3
"""GateSearch v1 冻结臂验证段评测（默认验证段 79500-79599，100 局配对）。

冻结规则（与 PREREG_GATE_SEARCH_V1.md 一致）：
- 前 K 个 chunk：完全走 Step3 baseline 路径（predict_diffused(deterministic=False)，无导纳滤波）；
- 完成第 K 个 chunk（ci=K-1）且未成功时：纯 NumPy 分类器算 P(fail)；
  - P(fail) < tau（不标记）：本局后续永久走 baseline 路径（与 baseline 逐位同轨迹同结局）；
  - P(fail) >= tau（标记）：从下一个 chunk（ci=K）起永久切到随机潜搜索：每 chunk 重新从独立
    torch.Generator 采 w~N(0,I_28)，用 base_policy(obs,w) 生成动作并加 adm15 导纳（flt.reset() 后启用）；
- w 的随机流与全局 torch 流隔离，保证未标记局的全局 torch RNG 消耗与 baseline 完全一致；
- 严禁触碰 81000-81199（硬守卫）；默认只允许验证段 79500-79599。
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
OUTDIR = os.path.dirname(os.path.abspath(__file__))
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
sys.path.insert(0, OUTDIR)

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
                              StuckDetector)

from gate_features import extract_features, FEATURE_DIM
from train_gate_clf import predict_proba

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
DT = 0.05
SALT = "v2_dev_eval_v1"
W_SALT = "v2_gate_search_v1_w"
POLICY_SEEDS = [1, 2, 3, 4, 5]


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def run_episode_gate_search(env, models, base_policy, sim, rob, fx, clf, K, tau,
                            ep_seed, ps, force_flag=None, max_chunks=MAX_CHUNKS):
    model = models[ps]
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]
    flt = NormalAdmittance(f_th=15.0)
    flt.reset()
    det = StuckDetector()

    w_gen = torch.Generator(device="cpu").manual_seed(EpisodeRNGSync.derive_seed(ps, ep_seed, W_SALT))
    succeeded = False
    first_succ_chunk = None
    latch_chunk, latch_tier = None, None
    oe_fti, oe_ms_peak, contact_steps, dp_iv = 0.0, 0.0, 0, 0
    mode = "pre"
    flagged = False
    p_fail = None
    feat_chunks = []
    w_norms = []
    n_w_inject = 0
    chunks_log = []

    for ci in range(max_chunks):
        use_search = (mode == "search")
        if use_search:
            w = torch.randn(28, generator=w_gen, dtype=torch.float32)
            w_norms.append(float(w.norm()))
            w_in = w.reshape(1, ACT, 7).to("cuda")
            obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :],
                                    dtype=torch.float32, device="cuda")
            a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])
            n_w_inject += 1
        else:
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a

        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum, f_max = 0.0, 0.0
        n_iv = 0
        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            if use_search:
                a_use, finfo = flt.apply(a_raw, fx.read())
                n_iv += int(bool(finfo.get("intervened", False)))
            else:
                a_use = a_raw
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            f_max = max(f_max, oe_step)
            oe_fti += oe_step * DT
            oe_ms_peak = max(oe_ms_peak, float(fr_post["oe_ms"]))
            contact_steps += int(oe_step > 0)
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci
        dp_iv += n_iv

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        f_mean = f_sum / ACT
        disp_mm = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        if ci < K:
            feat_chunks.append(dict(
                obs23=np.asarray(obs, dtype=np.float64).tolist(),
                eef_z=float(p_end[2]), f_mean=float(f_mean), f_max=float(f_max),
                disp_mm=disp_mm,
            ))
        if det.update(ci, p_end, f_mean, succeeded=succeeded) and latch_chunk is None:
            latch_chunk, latch_tier = ci, det.latch_tier
        chunks_log.append([ci, round(float(p_end[2]), 6), round(disp_mm, 4), round(f_mean, 4),
                           bool(succeeded)])

        # Gate decision exactly after completing K-th chunk (ci == K-1) without success
        if ci == K - 1 and not succeeded and mode == "pre":
            if force_flag is None:
                vec = extract_features(feat_chunks, K)
                p_fail = float(predict_proba(clf, vec[None, :])[0])
                flagged = bool(p_fail >= tau)
            else:
                flagged = bool(force_flag)
                p_fail = 1.0 if flagged else 0.0
            mode = "search" if flagged else "baseline"
            if flagged:
                flt.reset()

        if succeeded:
            break

    return dict(ep_seed=int(ep_seed), policy_seed=int(ps), derived_seed=int(derived), salt=SALT,
                outcome="success" if succeeded else "fail",
                first_succ_chunk=first_succ_chunk, n_chunks=len(chunks_log),
                K=K, tau=tau, p_fail=(round(p_fail, 6) if p_fail is not None else None),
                flagged=flagged, gate_mode=(mode if mode != "pre" else "untriggered_already_success"),
                latch_chunk=latch_chunk, latch_tier=latch_tier,
                n_w_inject=n_w_inject, w_norm_mean=round(float(np.mean(w_norms)), 4) if w_norms else None,
                oe_fti=round(oe_fti, 3), oe_ms_peak=round(oe_ms_peak, 3),
                contact_steps=contact_steps, dp_intervened_steps=dp_iv, chunks=chunks_log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=79500)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--allow-partial", action="store_true",
                    help="仅允许在训练段 smoke 或显式诊断时使用，正式 run 默认拒绝 partial")
    ap.add_argument("--smoke-train-seed", type=int, default=0,
                    help=">0：在指定训练段 seed 上跑 --n 局冒烟（force_flag=1），用虚拟分类器，不写正式文件")
    args = ap.parse_args()

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)

    if args.smoke_train_seed > 0:
        assert 760000 <= args.smoke_train_seed <= 760999, "smoke must be on training segment"
        models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda",
                                custom_objects={"diffusion_policy": base_policy})
                  for ps in POLICY_SEEDS}
        for i in range(args.n):
            es = args.smoke_train_seed + i
            ps = POLICY_SEEDS[i % 5]
            rec = run_episode_gate_search(env, models, base_policy, sim, rob, fx,
                                          None, K=20, tau=0.5, ep_seed=es, ps=ps,
                                          force_flag=(i % 2 == 0), max_chunks=60)
            print(f"[SMOKE train {es}] outcome={rec['outcome']} n_chunks={rec['n_chunks']} "
                  f"flagged={rec['flagged']} w_norm={rec['w_norm_mean']} n_w={rec['n_w_inject']}", flush=True)
        print("SMOKE_EVAL_DONE", flush=True)
        return

    seed_lo, seed_hi = args.seed0, args.seed0 + args.n - 1
    if max(seed_lo, 81000) <= min(seed_hi, 81199):
        raise SystemExit("SEALED SEGMENT GUARD: 81000-81199 untouched")
    if not (seed_lo >= 79500 and seed_hi <= 79599):
        raise SystemExit("DEV GUARD: official eval only on 79500-79599")
    if args.n != 100 and not args.allow_partial:
        raise SystemExit("Refuse partial dev eval without --allow-partial")

    cfg_path = os.path.join(OUTDIR, "clf_config.json")
    clf_cfg = json.load(open(cfg_path))
    npz = np.load(os.path.join(OUTDIR, "gate_clf.npz"))
    clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}
    assert sha256_16(os.path.join(OUTDIR, "gate_clf.npz")) == clf_cfg["gate_clf_sha256_16"], "clf hash mismatch"
    assert sha256_16(os.path.join(OUTDIR, "gate_features.py")) == clf_cfg["gate_features_sha256_16"], "feat hash mismatch"
    K, tau = int(clf_cfg["K"]), float(clf_cfg["tau"])

    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda",
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    log_path = os.path.join(OUTDIR, "dev_gate_search_v1.jsonl")
    done = set()
    if os.path.exists(log_path):
        for line in open(log_path):
            try:
                r = json.loads(line)
                if r.get("K") == K and r.get("tau") == tau:
                    done.add(r["ep_seed"])
            except Exception:
                pass

    fout = open(log_path, "a")
    for ep_seed in range(args.seed0, args.seed0 + args.n):
        if ep_seed in done:
            continue
        ps = POLICY_SEEDS[(ep_seed - args.seed0) % len(POLICY_SEEDS)]
        t0 = time.time()
        rec = run_episode_gate_search(env, models, base_policy, sim, rob, fx,
                                      clf, K, tau, ep_seed, ps)
        rec["clf_sha256_16"] = clf_cfg["gate_clf_sha256_16"]
        rec["elapsed_s"] = round(time.time() - t0, 1)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        print(f"[gate_search {ep_seed}] {rec['outcome']} p_fail={rec['p_fail']} flagged={rec['flagged']} "
              f"chunks={rec['n_chunks']} w_inj={rec['n_w_inject']} ({rec['elapsed_s']}s)", flush=True)
    fout.close()
    print("DEV_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
