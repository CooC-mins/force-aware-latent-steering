#!/usr/bin/env python3
"""AdmitGate（选择性导纳门控，无随机 w）vs GateSearch（门控+随机 w）vs Baseline 三臂配对消融评测。

三臂执行模式（唯一差异来源明确）：
- System-Baseline (exec_mode='baseline')：全程 model.predict_diffused，无滤波、无门控；
- System-AdmitGate (exec_mode='admit_only')：动作生成全程只用 model.predict_diffused（从不调 base_policy(w)），
  前 K 无滤波；第 K 末同一冻结分类器判 p_fail>=tau，未标记永久 baseline 原路，标记后 flt.reset() 并仅开启 NormalAdmittance(f_th=15)（n_w_inject 恒为 0）；
- System-GS (exec_mode='gs_random_w')：原冻结 GateSearch（标记后用独立 w_gen 采 w~N(0,I) 调 base_policy(obs,w) 并加同一导纳）。
所有臂同一进程固定顺序串行、强制 CUBLAS 确定性锁；力指标均由 corrected EnvForceExtractor 采集。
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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance, StuckDetector
import importlib.util

from admitgate_core import (K, ACT, DT, MAX_CHUNKS, OFFSET_DX, SALT, W_SALT, POLICY_SEEDS, SEED0, N_EPISODES,
                            BLOCK_NAME, ARMS, EXEC_MODES, assert_legal_seed, expected_ps,
                            CLF_SHA16_EXPECTED, FEAT_SHA16_EXPECTED)

NUT_ADR = 9
GS_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
PREREG_PATH = os.path.join(HERE, "PREREG_ADMITGATE.md")

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}


def sha256_16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def load_py_func(name, path, func_name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return getattr(m, func_name)


def run_episode(env, sim, rob, fx, base_policy, model, exec_mode, clf, K_gate, tau_gate,
                      extract_features, predict_proba, ep_seed, ps, force_flag=None):
    assert exec_mode in ("baseline", "admit_only", "gs_random_w")
    use_gate = (exec_mode != "baseline")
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
    oe_fti, oe_ms_peak, oe_ms_postK_peak = 0.0, 0.0, 0.0
    decided = False
    post_mode = "baseline"
    flagged = False
    p_fail = None
    feat_chunks = []
    chunks_log = []
    z_preK_raw = []
    n_w_inject = 0

    for ci in range(MAX_CHUNKS):
        use_flt = use_gate and flagged and (post_mode != "baseline")
        use_w_search = (exec_mode == "gs_random_w" and flagged and post_mode == "search")
        if use_w_search:
            w = torch.randn(28, generator=w_gen, dtype=torch.float32)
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
        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            a_use = flt.apply(a_raw, fx.read())[0] if use_flt else a_raw
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            f_max = max(f_max, oe_step)
            oe_fti += oe_step * DT
            oe_ms = float(fr_post["oe_ms"])
            oe_ms_peak = max(oe_ms_peak, oe_ms)
            if ci >= K:
                oe_ms_postK_peak = max(oe_ms_postK_peak, oe_ms)
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        f_mean = f_sum / ACT
        disp_mm = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        if ci < K_gate:
            z_preK_raw.append(float(p_end[2]))
            feat_chunks.append(dict(obs23=np.asarray(obs, dtype=np.float64).tolist(),
                                    eef_z=float(p_end[2]), f_mean=float(f_mean), f_max=float(f_max),
                                    disp_mm=disp_mm))
        det.update(ci, p_end, f_mean, succeeded=succeeded)
        chunks_log.append([ci, round(float(p_end[2]), 6), round(disp_mm, 4), round(f_mean, 4), bool(succeeded)])

        if ci == K_gate - 1 and not succeeded and (not decided):
            decided = True
            if use_gate:
                if force_flag is not None:
                    flagged = bool(force_flag)
                    p_fail = 1.0 if flagged else 0.0
                else:
                    vec = extract_features(feat_chunks, K_gate)
                    p_fail = float(predict_proba(clf, vec[None, :])[0])
                    flagged = bool(p_fail >= tau_gate)
                if flagged:
                    post_mode = "admit" if exec_mode == "admit_only" else "search"
                    flt.reset()

        if succeeded:
            break

    return dict(outcome="success" if succeeded else "fail", success=bool(succeeded),
                first_succ_chunk=first_succ_chunk, n_chunks=len(chunks_log),
                exec_mode=exec_mode, flagged=bool(flagged), p_fail=p_fail, gate_mode=post_mode,
                n_w_inject=int(n_w_inject),
                oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                oe_ms_postK_peak=round(oe_ms_postK_peak, 4), z_preK_raw=z_preK_raw, chunks=chunks_log)




def make_row(env, sim, rob, fx, base_policy, models, clf, predict_proba, extract_features, K_gate, tau_gate, script_sha,
             ep_seed, ps, block, force_flag=None):
    t0 = time.time()
    res = {}
    # 修复门控未决标志：单独用 decided 集合传入 run_episode 外部不可见，因此 run_episode 内部改用 mode_flag_decided
    for arm in ARMS:
        res[arm] = run_episode(env, sim, rob, fx, base_policy, models[ps], EXEC_MODES[arm], clf, K_gate, tau_gate,
                                     extract_features, predict_proba, ep_seed, ps, force_flag=force_flag)
    b = res["System-Baseline"]
    a = res["System-AdmitGate"]
    g = res["System-GS"]
    pre_d_admit = max([abs(b["z_preK_raw"][i] - a["z_preK_raw"][i]) for i in range(min(len(b["z_preK_raw"]), len(a["z_preK_raw"])))] + [0.0])
    pre_d_gs = max([abs(b["z_preK_raw"][i] - g["z_preK_raw"][i]) for i in range(min(len(b["z_preK_raw"]), len(g["z_preK_raw"])))] + [0.0])
    unflag_a = (bool(a["chunks"] == b["chunks"] and abs(a["oe_fti"] - b["oe_fti"]) < 1e-9) if not a["flagged"] else None)
    unflag_g = (bool(g["chunks"] == b["chunks"] and abs(g["oe_fti"] - b["oe_fti"]) < 1e-9) if not g["flagged"] else None)
    return dict(
        ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=OFFSET_DX,
        K=K_gate, tau=tau_gate, script_sha256_16=script_sha, clf_sha256_16=CLF_SHA16_EXPECTED,
        admit_flagged=a["flagged"], gs_flagged=g["flagged"], flag_decision_same=bool(a["flagged"] == g["flagged"]),
        unflag_admit_bitwise_equal=unflag_a, unflag_gs_bitwise_equal=unflag_g,
        preK_max_z_diff=max(pre_d_admit, pre_d_gs),
        n_w_inject_baseline=b["n_w_inject"], n_w_inject_admit=a["n_w_inject"], n_w_inject_gs=g["n_w_inject"],
        elapsed_s=round(time.time() - t0, 2),
        **{k: res[k] for k in ARMS},
    )




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha256_16(os.path.abspath(__file__))
    core_sha = sha256_16(os.path.join(HERE, "admitgate_core.py"))
    analyze_sha = sha256_16(os.path.join(HERE, "analyze_admitgate.py"))
    feat_path = os.path.join(GS_DIR, "gate_features.py")
    train_clf_path = os.path.join(GS_DIR, "train_gate_clf.py")
    sys.path.insert(0, GS_DIR)
    assert sha256_16(feat_path) == FEAT_SHA16_EXPECTED
    assert sha256_16(os.path.join(GS_DIR, "gate_clf.npz")) == CLF_SHA16_EXPECTED
    clf_cfg = json.load(open(os.path.join(GS_DIR, "clf_config.json")))
    assert sha256_16(train_clf_path) == clf_cfg["train_clf_sha256_16"]
    K_gate, tau_gate = int(clf_cfg["K"]), float(clf_cfg["tau"])
    extract_features = load_py_func("ag_feat", feat_path, "extract_features")
    predict_proba = load_py_func("ag_tclf", train_clf_path, "predict_proba")

    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
        assert os.path.exists(PREREG_PATH)
    torch.use_deterministic_algorithms(True)

    out_path = os.path.join(HERE, "smoke_records.jsonl") if args.smoke else os.path.join(HERE, "admitgate_episodes.jsonl")
    meta_path = os.path.join(HERE, "smoke_meta.json") if args.smoke else os.path.join(HERE, "admitgate_meta.json")
    done = set()
    if not args.smoke:
        prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            assert prev["script_sha256_16"] == script_sha and prev["core_sha256_16"] == core_sha
            assert abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) < 1e-3, "PREREG modified"
        else:
            assert not os.path.exists(out_path)
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                               prereg_mtime_epoch=prereg_mtime_epoch, script_sha256_16=script_sha,
                               core_sha256_16=core_sha, analyze_sha256_16=analyze_sha,
                               gate_clf_sha256_16=CLF_SHA16_EXPECTED, K=K_gate, tau=tau_gate,
                               offset_dx=OFFSET_DX, seed0=SEED0, n=N_EPISODES, block=BLOCK_NAME,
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
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    npz = np.load(os.path.join(GS_DIR, "gate_clf.npz"))
    clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}

    fout = open(out_path, "w" if args.smoke else "a")
    t_start = time.time()
    if args.smoke:
        for bname, seed, ps, ff in [("SMOKE_real_a", 760900, 1, None), ("SMOKE_real_b", 760901, 2, None),
                                    ("SMOKE_unflag", 760903, 1, False), ("SMOKE_forced_flag", 760902, 1, True)]:
            row = make_row(env, sim, rob, fx, base_policy, models, clf, predict_proba, extract_features,
                           K_gate, tau_gate, script_sha, seed, ps, bname, force_flag=ff)
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            print(f"[AG SMOKE {bname}] base={int(row['System-Baseline']['success'])} "
                  f"admit(f={int(row['admit_flagged'])},s={int(row['System-AdmitGate']['success'])},w={row['n_w_inject_admit']}) "
                  f"gs(f={int(row['gs_flagged'])},s={int(row['System-GS']['success'])},w={row['n_w_inject_gs']}) "
                  f"preK={row['preK_max_z_diff']}", flush=True)
        fout.close()
        rows = [json.loads(l) for l in open(out_path)]
        assert len(rows) == 4
        for r in rows:
            assert r["n_w_inject_admit"] == 0 and r["n_w_inject_baseline"] == 0, "AdmitGate injected latent w!"
            assert r["preK_max_z_diff"] == 0.0 and r["flag_decision_same"]
            if r["unflag_admit_bitwise_equal"] is not None:
                assert r["unflag_admit_bitwise_equal"] and r["unflag_gs_bitwise_equal"]
        assert rows[-1]["n_w_inject_gs"] > 0, "forced GS smoke did not exercise w branch"
        print("AG_SMOKE_PASS", flush=True)
        return

    n_new = 0
    for i in range(N_EPISODES):
        ep_seed = SEED0 + i
        assert_legal_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps(ep_seed)
        row = make_row(env, sim, rob, fx, base_policy, models, clf, predict_proba, extract_features,
                       K_gate, tau_gate, script_sha, ep_seed, ps, BLOCK_NAME, force_flag=None)
        assert row["n_w_inject_admit"] == 0, "STOP-LOSS INTEGRITY: AdmitGate injected w!"
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        n_new += 1
        if n_new % 10 == 0 or i == 0:
            print(f"[AG {i+1}/{N_EPISODES}] seed={ep_seed} base={int(row['System-Baseline']['success'])} "
                  f"admit(s={int(row['System-AdmitGate']['success'])},f={int(row['admit_flagged'])}) "
                  f"gs(s={int(row['System-GS']['success'])}) elapsed={time.time()-t_start:.0f}s", flush=True)
    fout.close()
    print("AG_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
