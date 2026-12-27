#!/usr/bin/env python3
"""Progress-Timeout Handoff 4 臂直接闭环仿真（100-chunk 不早停，全新纯训练种子 763000–763199，零 dev/sealed）。

四臂（同进程串行、每臂开头独立 seed_all_for_episode 重置 env 与全部 RNG、共享同一 base_policy 实例）：
  baseline（无导纳）、adm15（t=0 全程 adm15）、V1（K 后切 CBF 原生）、V4（前 K adm15 标称，K 后切 CBF 原生）。
100 chunks 跑满不早停（不检查 _d / succeeded break），success 为全程 is_success 累计锁存。
"""
import os
import sys
import time
import math
import json
import hashlib
import argparse
import warnings

warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance

from pt_core import (K, ACT, DT, MAX_CHUNKS, OFFSET_DX, SALT, POLICY_SEEDS,
                     PT_SEED0, PT_N, PT_BLOCK, ARMS, CANDIDATES, UNSwitched_REF_ARM,
                     assert_pt_seed, expected_ps, controller_for_chunk)

NUT_ADR = 9
MANIFEST_1202 = "/data/coding/dsrl/formal_reeval_96w_2026-12-02/manifest.json"
PREREG_PATH = os.path.join(HERE, "PREREG_PT_HANDOFF.md")

R = "logs/robomimic-dsrl"
CKPTS_BASE = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}


def sha256_full(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sha16(p):
    return sha256_full(p)[:16]


def run_arm_episode(env, sim, rob, fx, model_base, model_cbf, arm, ep_seed, ps, K_gate):
    assert arm in ARMS
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    flt = NormalAdmittance(f_th=15.0)
    flt.reset()
    succeeded = False
    first_succ_chunk = None
    switched = False
    oe_fti, oe_ms_peak = 0.0, 0.0
    preK_fti, preK_ms = 0.0, 0.0
    postK_fti, postK_ms = 0.0, 0.0
    n_steps, n_chunks = 0, 0
    nan_free = True

    for ci in range(MAX_CHUNKS):
        if ci == K_gate and arm in CANDIDATES:
            switched = not succeeded
        use_cbf, use_adm = controller_for_chunk(arm, ci, switched, K_gate)
        model = model_cbf if use_cbf else model_base

        obs_b = obs[None, :] if np.ndim(obs) == 1 else obs
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a

        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            a_use = np.asarray(flt.apply(a_raw, fx.read())[0], dtype=np.float64) if use_adm else a_raw
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            ms_step = float(fr_post["oe_ms"])
            oe_fti += oe_step * DT
            oe_ms_peak = max(oe_ms_peak, ms_step)
            if ci < K_gate:
                preK_fti += oe_step * DT
                preK_ms = max(preK_ms, ms_step)
            else:
                postK_fti += oe_step * DT
                postK_ms = max(postK_ms, ms_step)
            if not (math.isfinite(oe_fti) and math.isfinite(oe_ms_peak) and np.all(np.isfinite(a_use))):
                nan_free = False
            if bool(info_i.get("is_success", False)):
                if not succeeded:
                    first_succ_chunk = ci
                succeeded = True
            n_steps += 1
        n_chunks += 1

    return dict(arm=arm, success=bool(succeeded), first_succ_chunk=first_succ_chunk,
                switched_at_K=(bool(switched) if arm in CANDIDATES else None),
                n_chunks=int(n_chunks), n_steps=int(n_steps), nan_free=bool(nan_free),
                oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                preK_fti=round(preK_fti, 4), preK_ms=round(preK_ms, 4),
                postK_fti=round(postK_fti, 4), postK_ms=round(postK_ms, 4))


def run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, ep_seed, ps, block, K_gate):
    arms_out = {}
    for arm in ARMS:
        arms_out[arm] = run_arm_episode(env, sim, rob, fx, models_base[ps], models_cbf[ps],
                                       arm, ep_seed, ps, K_gate)
    return dict(ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=OFFSET_DX,
                K=int(K_gate), max_chunks=MAX_CHUNKS, early_stop=False,
                script_sha256_16=script_sha, arms=arms_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha16(os.path.abspath(__file__))
    core_sha = sha16(os.path.join(HERE, "pt_core.py"))
    analyze_sha = sha16(os.path.join(HERE, "analyze_pt_handoff.py"))

    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
        assert os.path.exists(PREREG_PATH), "PREREG_PT_HANDOFF.md missing before formal run"
        assert not os.path.exists(os.path.join(HERE, "pt_analysis.json")), "analysis exists; refuse rerun"
    torch.use_deterministic_algorithms(True)

    man = json.load(open(MANIFEST_1202))
    cbf_paths, cbf_sha_full = {}, {}
    for ps in POLICY_SEEDS:
        info = man["checkpoints"][f"fixed_force_penalty_seed{ps}"]
        p = info["path"] if os.path.isabs(info["path"]) else os.path.join("/data/coding/dsrl", info["path"])
        h = sha256_full(p)
        assert h == info["sha256"]
        cbf_paths[ps] = p
        cbf_sha_full[f"fixed_force_penalty_seed{ps}"] = h

    out_path = os.path.join(HERE, "smoke_records.jsonl") if args.smoke else os.path.join(HERE, "pt_episodes.jsonl")
    meta_path = os.path.join(HERE, "smoke_meta.json") if args.smoke else os.path.join(HERE, "pt_meta.json")
    done = set()
    if not args.smoke:
        prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            assert prev["script_sha256_16"] == script_sha and prev["core_sha256_16"] == core_sha
            assert prev["analyze_sha256_16"] == analyze_sha
            assert abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) < 1e-3, "PREREG modified"
        else:
            assert not os.path.exists(out_path)
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                               prereg_mtime_epoch=prereg_mtime_epoch, script_sha256_16=script_sha,
                               core_sha256_16=core_sha, analyze_sha256_16=analyze_sha,
                               K=K, MAX_CHUNKS=MAX_CHUNKS, early_stop=False, offset_dx=OFFSET_DX,
                               seed0=PT_SEED0, n=PT_N, block=PT_BLOCK, arms=ARMS,
                               cbf_ckpt_sha256_full=cbf_sha_full,
                               base_dp_ckpt_sha256=sha256_full(cfg.base_policy_path),
                               cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG")), f, indent=2)
        if os.path.exists(out_path):
            for l in open(out_path):
                try:
                    done.add(json.loads(l)["ep_seed"])
                except Exception:
                    pass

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
    models_base = {ps: DSRL.load(CKPTS_BASE[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
                   for ps in POLICY_SEEDS}
    models_cbf = {ps: DSRL.load(cbf_paths[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
                  for ps in POLICY_SEEDS}
    shared_base_ok = all(models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy for ps in POLICY_SEEDS)
    assert shared_base_ok, "base diffusion object not shared"

    if args.smoke:
        specs = [("smoke_seed1", 760001, 2), ("smoke_seed2", 760900, 1)]
        rows = []
        with open(out_path, "w") as fout:
            for bname, seed, ps in specs:
                r = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, seed, ps, "SMOKE_PT", K)
                a = r["arms"]
                for arm in ARMS:
                    assert a[arm]["n_steps"] == 400 and a[arm]["n_chunks"] == 100, "non-stop horizon violated"
                    assert a[arm]["nan_free"], f"non-finite value in {arm}"
                assert a["V1"]["preK_fti"] == a["baseline"]["preK_fti"] and a["V1"]["preK_ms"] == a["baseline"]["preK_ms"]
                assert a["V4"]["preK_fti"] == a["adm15"]["preK_fti"] and a["V4"]["preK_ms"] == a["adm15"]["preK_ms"]
                for v in CANDIDATES:
                    if not a[v]["switched_at_K"]:
                        ref = a[UNSwitched_REF_ARM[v]]
                        assert a[v]["oe_fti"] == ref["oe_fti"] and a[v]["oe_ms_peak"] == ref["oe_ms_peak"]
                        assert a[v]["success"] == ref["success"]
                rows.append(r)
                fout.write(json.dumps(r) + "\n")
                fout.flush()
                print(f"[PT SMOKE {bname} seed={seed}] " + " ".join(
                    f"{arm}:s={int(a[arm]['success'])},sw={a[arm]['switched_at_K']}" for arm in ARMS), flush=True)
        assert rows[0]["arms"]["V1"]["switched_at_K"] is True, "expected seed 760001 baseline not succeeded by K"
        # 非空覆盖未切换 I=0 路径：用 rows[1] 实测首次成功 chunk 决定更大的 K，保证 ci==K 前已成功
        fc1 = rows[1]["arms"]["baseline"]["first_succ_chunk"]
        assert fc1 is not None and int(fc1) < 95, f"smoke seed2 expected early success, got {fc1}"
        k_unsw = int(fc1) + 1
        r_unsw = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, 760900, 1, "SMOKE_UNSW", k_unsw)
        assert r_unsw["arms"]["V1"]["switched_at_K"] is False
        assert r_unsw["arms"]["V1"]["oe_fti"] == r_unsw["arms"]["baseline"]["oe_fti"]
        assert r_unsw["arms"]["V1"]["oe_ms_peak"] == r_unsw["arms"]["baseline"]["oe_ms_peak"]
        # 单臂独立重跑断言逐字段完全一致（arm 返回 dict 不含时间字段，直接整 dict 比较）
        r1_V1 = run_arm_episode(env, sim, rob, fx, models_base[2], models_cbf[2], "V1", 760001, 2, K)
        r1_V4 = run_arm_episode(env, sim, rob, fx, models_base[2], models_cbf[2], "V4", 760001, 2, K)
        assert r1_V1 == rows[0]["arms"]["V1"], "V1 arm not bitwise repeatable"
        assert r1_V4 == rows[0]["arms"]["V4"], "V4 arm not bitwise repeatable"
        print("PT_SMOKE_PASS (nonstop_400_steps=True, preK_identity=True, unswitched_I0=True, repeatable=True)", flush=True)
        return

    fout = open(out_path, "a")
    t_start = time.time()
    n_new = 0
    for i in range(PT_N):
        ep_seed = PT_SEED0 + i
        assert_pt_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps(ep_seed)
        row = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, ep_seed, ps, PT_BLOCK, K)
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        n_new += 1
        if n_new % 5 == 0 or i == 0:
            el = time.time() - t_start
            eta_s = el / max(n_new, 1) * (PT_N - (len(done) + n_new))
            a = row["arms"]
            print(f"[PT {len(done)+n_new}/{PT_N}] seed={ep_seed} base={int(a['baseline']['success'])} "
                  f"adm={int(a['adm15']['success'])} V1={int(a['V1']['success'])}/{int(a['V1']['switched_at_K'])} "
                  f"V4={int(a['V4']['success'])}/{int(a['V4']['switched_at_K'])} "
                  f"wall={el/60:.1f}m eta={eta_s/60:.1f}m", flush=True)
    fout.close()
    print("PT_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
