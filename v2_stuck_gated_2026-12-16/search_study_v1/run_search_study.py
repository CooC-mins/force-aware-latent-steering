#!/usr/bin/env python3
"""Stage 1：纯训练段搜索策略分叉研究（只在 760000-760499 训练状态上做快照分叉）。

- 状态来源：GateSearch v1 已采训练数据 train_episodes.jsonl 中的标签（base_success）；
  选全部 133 个 hard 状态 + 固定随机抽 60 个 easy 状态（抽样种子 20261224，先于运行固定）；
- K=20 固定：每局用精确 baseline 协议重放前 K=20 chunks（断言与已存 eef_z 逐位误差 <1e-9），
  在 chunk K 边界用 capture_stuck_snapshot 保存内存快照，之后 restore 分叉跑 3 个 hold∈{1,2,4} 策略；
- 每个分支最多跑 100-K=80 个搜索 chunk（总物理回合预算 ≤100，提前成功即停），外加 pre-K 的力统计合并成整局；
- OOF p_fail：在全部 500 训练回合上用 leave-one-policy-seed-out + (K=20, reg=0.01) 计算；另训练全量模型供 Stage 2 推理；
- --smoke：只用前 2 个 hard 状态测试分叉恢复确定性（同快照同分支跑两遍验证结果逐位一致），不写正式分支文件。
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
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

HERE = os.path.dirname(os.path.abspath(__file__))
GS_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
sys.path.insert(0, GS_DIR)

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
                              capture_stuck_snapshot, restore_stuck_snapshot)

from gate_features import extract_features, FEATURE_DIM
from train_gate_clf import fit_logreg, predict_proba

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
POLICY_SEEDS = [1, 2, 3, 4, 5]
K_STUDY = 20
REG_STUDY = 0.01
HOLD_GRID = [1, 2, 4]
N_EASY_SAMPLE = 60
EASY_SAMPLE_SEED = 20261224


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def run_branch_search(env, e, sim, rob, fx, base_policy, snap, ep_seed, ps, hold, max_search_chunks):
    obs = restore_stuck_snapshot(e, sim, rob, None, snap)
    flt = NormalAdmittance(f_th=15.0)
    flt.reset()
    gen_w = torch.Generator(device="cpu").manual_seed(
        EpisodeRNGSync.derive_seed(ps, ep_seed, f"v2_study_w_hold{hold}"))
    w_np = None
    w_norms = []
    succeeded = False
    first_succ_branch = None
    oe_fti = 0.0
    oe_ms_peak = 0.0
    n_search = 0

    for bci in range(max_search_chunks):
        if w_np is None or (bci % hold == 0):
            w_np = torch.randn(28, generator=gen_w, dtype=torch.float32).numpy()
        w_norms.append(float(np.linalg.norm(w_np)))
        w_in = torch.as_tensor(w_np.reshape(1, ACT, 7), dtype=torch.float32, device="cuda")
        obs_b = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :], dtype=torch.float32, device="cuda")
        a_chunk = np.asarray(base_policy(obs_b, w_in, return_numpy=True)[0])
        for si in range(ACT):
            fr_pre = fx.read()
            a_use, finfo = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            oe_fti += oe_step * DT
            oe_ms_peak = max(oe_ms_peak, float(fr_post["oe_ms"]))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_branch is None:
                first_succ_branch = bci
        n_search = bci + 1
        if succeeded:
            break

    return dict(outcome="success" if succeeded else "fail", success=bool(succeeded),
                first_succ_branch_chunk=first_succ_branch, n_search_chunks=n_search,
                oe_fti_branch=round(oe_fti, 4), oe_ms_peak_branch=round(oe_ms_peak, 4),
                w_norm_mean=round(float(np.mean(w_norms)), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    train_path = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1/train_episodes.jsonl"
    rows = [json.loads(l) for l in open(train_path)]
    assert len(rows) == 500
    assert all(760000 <= r["ep_seed"] <= 760999 for r in rows)
    assert all(r["n_chunks"] > K_STUDY for r in rows), "some train episodes ended before K"

    # OOF p_fail at fixed (K=20, reg=0.01)
    pop = rows
    X = np.stack([extract_features(r["chunks"], K_STUDY) for r in pop])
    y = np.array([0.0 if r["base_success"] else 1.0 for r in pop])
    p_oof = np.zeros(len(pop), dtype=np.float64)
    for fold_ps in [1, 2, 3, 4, 5]:
        tr = np.array([r["policy_seed"] != fold_ps for r in pop])
        va = ~tr
        m = fit_logreg(X[tr], y[tr], REG_STUDY)
        p_oof[va] = predict_proba(m, X[va])
    oof_map = {int(r["ep_seed"]): float(p_oof[i]) for i, r in enumerate(pop)}

    if args.smoke:
        hard = [r for r in rows if not r["base_success"]][:2]
        targets = [(r, [1]) for r in hard]  # each hold=1 branch run twice inside loop below
        holds = [1]
    else:
        hard = [r for r in rows if not r["base_success"]]
        easy_all = sorted([r for r in rows if r["base_success"]], key=lambda r: r["ep_seed"])
        rng = np.random.default_rng(EASY_SAMPLE_SEED)
        pick_idx = rng.choice(len(easy_all), size=N_EASY_SAMPLE, replace=False)
        easy_sel = [easy_all[i] for i in sorted(pick_idx)]
        selected = hard + easy_sel
        targets = [(r, HOLD_GRID) for r in selected]
        holds = HOLD_GRID

    os.makedirs(HERE, exist_ok=True)
    out_name = "smoke_stdout_only.jsonl" if args.smoke else "search_study_branches.jsonl"
    out_path = os.path.join(HERE, out_name)
    meta_path = os.path.join(HERE, "study_run_meta.json")
    script_hash = sha256_16(os.path.abspath(__file__))

    if not args.smoke:
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            if prev["script_sha256_16"] != script_hash:
                raise SystemExit("script hash mismatch on resume")
        else:
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), script_sha256_16=script_hash,
                               K=K_STUDY, reg=REG_STUDY, hold_grid=HOLD_GRID,
                               n_easy_sample=N_EASY_SAMPLE, easy_sample_seed=EASY_SAMPLE_SEED,
                               seed_segment="760000-760499 training ONLY"), f, indent=2)

    done = set()
    if not args.smoke and os.path.exists(out_path):
        for line in open(out_path):
            try:
                d = json.loads(line)
                done.add((d["ep_seed"], d["hold"]))
            except Exception:
                pass

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    lowdim = env.env
    env_rs = lowdim.env
    e = env
    while hasattr(e, "env"):
        e = e.env
    assert env_rs.env is e
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda",
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    flt_pre = NormalAdmittance(f_th=15.0)  # unused in baseline pre-K

    def current_obs():
        raw = env_rs.get_observation()
        return lowdim.get_observation(raw)["state"].flatten()

    fout = None if args.smoke else open(out_path, "a")
    t_start = time.time()
    n_states_done = 0
    max_replay_diff = 0.0

    for r, hlist in targets:
        ep_seed, ps = int(r["ep_seed"]), int(r["policy_seed"])
        # Pre-K exact baseline replay
        obs, _ = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
        q = sim.data.qpos.copy()
        q[NUT_ADR] += OFFSET_DX
        sim.data.qpos[:] = q
        sim.forward()
        obs = env.step(np.zeros(7))[0]
        flt_pre.reset()
        pre_fti, pre_ms = 0.0, 0.0
        for ci in range(K_STUDY):
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            with torch.no_grad():
                act, _ = models[ps].predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
            for si in range(ACT):
                obs, _r, _d, info_i = env.step(np.asarray(a_chunk[si], dtype=np.float64))
                fr_post = fx.read()
                pre_fti += float(fr_post["oe_sum_pegenv"]) * DT
                pre_ms = max(pre_ms, float(fr_post["oe_ms"]))
            p_end = sim.data.site_xpos[rob.eef_site_id].copy()
            ref_z = r["chunks"][ci]["eef_z"]
            max_replay_diff = max(max_replay_diff, abs(float(p_end[2]) - float(ref_z)))

        snap = capture_stuck_snapshot(e, sim, rob, None, dict(ep_seed=ep_seed, K=K_STUDY), obs_fn=current_obs)

        if args.smoke:
            res1 = run_branch_search(env, e, sim, rob, fx, base_policy, snap, ep_seed, ps, 1, 100 - K_STUDY)
            res2 = run_branch_search(env, e, sim, rob, fx, base_policy, snap, ep_seed, ps, 1, 100 - K_STUDY)
            same = (res1["outcome"] == res2["outcome"] and res1["n_search_chunks"] == res2["n_search_chunks"]
                    and abs(res1["oe_fti_branch"] - res2["oe_fti_branch"]) < 1e-6)
            print(f"[SMOKE {ep_seed}] run1={res1['outcome']}@{res1['n_search_chunks']} run2={res2['outcome']}@{res2['n_search_chunks']} "
                  f"repeatable={same} pre_z_maxdiff_so_far={max_replay_diff:.2e}", flush=True)
            assert same, "branch replay not deterministic!"
            continue

        for hold in hlist:
            if (ep_seed, hold) in done:
                continue
            t0 = time.time()
            br = run_branch_search(env, e, sim, rob, fx, base_policy, snap, ep_seed, ps, hold, MAX_CHUNKS - K_STUDY)
            rec = dict(ep_seed=ep_seed, policy_seed=ps, hold=hold,
                       base_success=bool(r["base_success"]), label_hard=not bool(r["base_success"]),
                       p_fail_oof=round(oof_map[ep_seed], 6), K=K_STUDY,
                       success=br["success"], outcome=br["outcome"],
                       n_total_chunks=int(K_STUDY + br["n_search_chunks"]),
                       first_succ_total_chunk=(int(K_STUDY + br["first_succ_branch_chunk"]) if br["first_succ_branch_chunk"] is not None else None),
                       oe_fti_total=round(pre_fti + br["oe_fti_branch"], 3),
                       oe_ms_peak_total=round(max(pre_ms, br["oe_ms_peak_branch"]), 3),
                       w_norm_mean=br["w_norm_mean"],
                       pre_oe_fti=round(pre_fti, 3), pre_oe_ms_peak=round(pre_ms, 3),
                       baseline_oe_fti=float(r["oe_fti"]), baseline_oe_ms_peak=float(r["oe_ms_peak"]),
                       elapsed_s=round(time.time() - t0, 2))
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
        n_states_done += 1
        if n_states_done % 5 == 0 or n_states_done <= 2:
            print(f"[study states {n_states_done}/{len(targets)}] seed={ep_seed} "
                  f"label_hard={not r['base_success']} p_oof={oof_map[ep_seed]:.3f} "
                  f"elapsed={time.time()-t_start:.0f}s max_replay_zdiff={max_replay_diff:.2e}", flush=True)

    if fout is not None:
        fout.close()

    if args.smoke:
        assert max_replay_diff < 1e-9, f"pre-K baseline replay mismatch {max_replay_diff}"
        print("STUDY_SMOKE_PASS", flush=True)
    else:
        assert max_replay_diff < 1e-9, f"pre-K baseline replay mismatch {max_replay_diff}"
        # Train full classifier on all 500 training pop for Stage 2 inference
        full_m = fit_logreg(X, y, REG_STUDY)
        tmp = os.path.join(HERE, "study_clf.npz.tmp.npz")
        np.savez(tmp, w=full_m["w"], b=full_m["b"], mu_x=full_m["mu_x"], sd_x=full_m["sd_x"])
        os.replace(tmp, os.path.join(HERE, "study_clf.npz"))
        with open(os.path.join(HERE, "study_clf_meta.json"), "w") as f:
            json.dump(dict(K=K_STUDY, reg=REG_STUDY,
                           study_clf_sha256_16=sha256_16(os.path.join(HERE, "study_clf.npz")),
                           feature_sha256_16=sha256_16(os.path.join(GS_DIR, "gate_features.py")),
                           max_preK_replay_z_diff=float(max_replay_diff)), f, indent=2)
        print("SEARCH_STUDY_DONE", flush=True)


if __name__ == "__main__":
    main()
