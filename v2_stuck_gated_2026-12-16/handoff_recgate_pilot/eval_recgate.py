#!/usr/bin/env python3
"""Recoverability-Gate Handoff 可恢复性门控快照分支仿真（全新纯训练种子 760702–760851，零 dev/sealed）。

协议：
1) 跑 baseline 全程记录 base 结局与 pre-K 特征/力积分/峰值；若 ci==K-1 未成功则捕获快照（branch_executed）。
   注：门控在新协议中对“到 K 未成功者”评估 `p_fail <= t_v`；K 前已成功者线上早已结束，恒等 baseline。
2) 每个有快照的种子从同一快照分叉跑 3 条 raw 分支（共享同一 branch_seed 扩散随机流）：
   - `CBF`：CBF actor `predict_diffused` 原生动作；
   - `CBF_ADM`：同 CBF actor 动作 + `NormalAdmittance(f_th=15)`；
   - `B_ADM_K`：baseline actor `predict_diffused` + `NormalAdmittance(f_th=15)`（G1 adm15 参照）。
3) 反事实组装：R_CBF 用 flag_cbf 组装 CBF raw 分支，R_CBF_ADM 用 flag_adm 组装 CBF_ADM raw 分支；
   另存无门控全交接 `cf_U_CBF` 与无门控 `cf_U_ADM_K`（供预注册描述对照，不占主检验族 M）。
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
from src.steer_comply import (EpisodeRNGSync, EnvForceExtractor, NormalAdmittance,
                              capture_stuck_snapshot, restore_stuck_snapshot)
import importlib.util

from recgate_core import (K, ACT, DT, MAX_CHUNKS, OFFSET_DX, SALT, RECGATE_BRANCH_SALT, POLICY_SEEDS,
                          REC_SEED0, REC_N, REC_BLOCK,
                          GATE_PARAMS_SHA16, CLF_SHA16_EXPECTED, FEAT_SHA16_EXPECTED,
                          assert_rec_seed, expected_ps, compute_flags, assemble_counterfactual)

NUT_ADR = 9
GS_DIR = "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
MANIFEST_1202 = "/data/coding/dsrl/formal_reeval_96w_2026-12-02/manifest.json"
PREREG_PATH = os.path.join(HERE, "PREREG_RECGATE_FEAS.md")
GATE_JSON_PATH = os.path.join(HERE, "gate_thresholds.json")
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


def load_py_func(name, path, func_name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return getattr(m, func_name)


def run_baseline_capture(env, e, sim, rob, fx, model, K_gate, extract_features, predict_proba,
                         clf, ep_seed, ps):
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    oe_fti, oe_ms_peak = 0.0, 0.0
    succeeded = False
    first_succ_chunk = None
    feat_chunks = []
    snap = None
    p_fail = None
    pre_fti, pre_ms = round(oe_fti, 4), round(oe_ms_peak, 4)

    for ci in range(MAX_CHUNKS):
        obs_b = obs[None, :] if np.ndim(obs) == 1 else obs
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum, f_max = 0.0, 0.0
        for si in range(ACT):
            obs, _r, _d, info_i = env.step(np.asarray(a_chunk[si], dtype=np.float64))
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            f_sum += oe_step
            f_max = max(f_max, oe_step)
            oe_fti += oe_step * DT
            oe_ms_peak = max(oe_ms_peak, float(fr_post["oe_ms"]))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci

        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        f_mean = f_sum / ACT
        disp_mm = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        if ci < K_gate:
            feat_chunks.append(dict(obs23=np.asarray(obs, dtype=np.float64).tolist(),
                                    eef_z=float(p_end[2]), f_mean=float(f_mean), f_max=float(f_max),
                                    disp_mm=disp_mm))
        if ci == K_gate - 1:
            pre_fti, pre_ms = round(oe_fti, 4), round(oe_ms_peak, 4)
            if not succeeded:
                vec = extract_features(feat_chunks, K_gate)
                p_fail = float(predict_proba(clf, vec[None, :])[0])
                snap = capture_stuck_snapshot(e, sim, rob, None, dict(ep_seed=int(ep_seed), K=K_gate),
                                              obs_fn=lambda: np.array(obs, dtype=np.float64, copy=True))

        if succeeded:
            break

    return dict(base=dict(success=bool(succeeded), oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                          n_chunks=ci + 1, first_succ_chunk=first_succ_chunk),
                p_fail=p_fail, snap=snap, pre_fti=pre_fti, pre_ms=pre_ms)


def run_branch_from_snap(env, e, sim, rob, fx, model, snap, branch_tag, branch_seed, pre_fti, pre_ms):
    """branch_tag ∈ {'CBF','CBF_ADM','B_ADM_K'}；e 为底层未包装 robosuite env。"""
    assert branch_tag in ("CBF", "CBF_ADM", "B_ADM_K")
    obs = restore_stuck_snapshot(e, sim, rob, None, snap)
    obs = np.asarray(obs, dtype=np.float32)
    torch.manual_seed(int(branch_seed))
    flt = NormalAdmittance(f_th=15.0)
    flt.reset()
    use_flt = branch_tag in ("CBF_ADM", "B_ADM_K")

    b_fti, b_ms = 0.0, 0.0
    succeeded = False
    first_ci = None
    n_b = 0
    for ci in range(K, MAX_CHUNKS):
        obs_b = obs[None, :] if obs.ndim == 1 else obs
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
        for sj in range(ACT):
            a_raw = np.asarray(a_chunk[sj], dtype=np.float64)
            a_use = flt.apply(a_raw, fx.read())[0] if use_flt else a_raw
            obs, _r, _d, info_i = env.step(a_use)
            obs = np.asarray(obs, dtype=np.float32)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            b_fti += oe_step * DT
            b_ms = max(b_ms, float(fr_post["oe_ms"]))
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_ci is None:
                first_ci = ci
        n_b = ci - K + 1
        if succeeded:
            break
    return dict(success=bool(succeeded), pre_fti=pre_fti, pre_ms=pre_ms,
                branch_fti=round(b_fti, 4), branch_ms=round(b_ms, 4),
                first_succ_total_chunk=first_ci, n_branch_chunks=n_b)


def make_row(env, e, sim, rob, fx, models_base, models_cbf, clf, predict_proba, extract_features,
             K_gate, t_cbf, t_adm, script_sha, ep_seed, ps, block, force_pfail=None):
    t0 = time.time()
    bc = run_baseline_capture(env, e, sim, rob, fx, models_base[ps], K_gate,
                              extract_features, predict_proba, clf, ep_seed, ps)
    base = bc["base"]
    executed = bc["snap"] is not None
    p_gate = (float(force_pfail) if force_pfail is not None else bc["p_fail"]) if executed else None
    fl_cbf, fl_adm = compute_flags(p_gate, t_cbf, t_adm)
    branch_seed = EpisodeRNGSync.derive_seed(ps, ep_seed, RECGATE_BRANCH_SALT)
    row = dict(ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=OFFSET_DX,
               K=K_gate, t_cbf=float(t_cbf), t_adm=float(t_adm), script_sha256_16=script_sha,
               clf_sha256_16=CLF_SHA16_EXPECTED, base=base, p_fail=bc["p_fail"], gate_p_fail=p_gate,
               flagged_R_CBF=bool(fl_cbf and executed), flagged_R_CBF_ADM=bool(fl_adm and executed),
               branch_executed=bool(executed), branch_seed=int(branch_seed), elapsed_s=0.0)
    dummy = dict(success=False, pre_fti=bc["pre_fti"], pre_ms=bc["pre_ms"], branch_fti=0.0, branch_ms=0.0)
    if executed:
        br_map = {
            "CBF": run_branch_from_snap(env, e, sim, rob, fx, models_cbf[ps], bc["snap"], "CBF",
                                        branch_seed, bc["pre_fti"], bc["pre_ms"]),
            "CBF_ADM": run_branch_from_snap(env, e, sim, rob, fx, models_cbf[ps], bc["snap"], "CBF_ADM",
                                            branch_seed, bc["pre_fti"], bc["pre_ms"]),
            "B_ADM_K": run_branch_from_snap(env, e, sim, rob, fx, models_base[ps], bc["snap"], "B_ADM_K",
                                            branch_seed, bc["pre_fti"], bc["pre_ms"]),
        }
        row["branch_CBF_raw"] = br_map["CBF"]
        row["branch_CBF_ADM_raw"] = br_map["CBF_ADM"]
        row["branch_B_ADM_K_raw"] = br_map["B_ADM_K"]
        row["handoff_R_CBF"] = assemble_counterfactual(base, row["flagged_R_CBF"], br_map["CBF"], K_gate)
        row["handoff_R_CBF_ADM"] = assemble_counterfactual(base, row["flagged_R_CBF_ADM"], br_map["CBF_ADM"], K_gate)
        row["cf_U_CBF"] = assemble_counterfactual(base, True, br_map["CBF"], K_gate)
        row["cf_U_ADM_K"] = assemble_counterfactual(base, True, br_map["B_ADM_K"], K_gate)
    else:
        for k_raw in ("branch_CBF_raw", "branch_CBF_ADM_raw", "branch_B_ADM_K_raw"):
            row[k_raw] = None
        row["handoff_R_CBF"] = assemble_counterfactual(base, False, dummy, K_gate)
        row["handoff_R_CBF_ADM"] = assemble_counterfactual(base, False, dummy, K_gate)
        row["cf_U_CBF"] = dict(success=bool(base["success"]), oe_fti=base["oe_fti"], oe_ms_peak=base["oe_ms_peak"])
        row["cf_U_ADM_K"] = dict(success=bool(base["success"]), oe_fti=base["oe_fti"], oe_ms_peak=base["oe_ms_peak"])
    row["elapsed_s"] = round(time.time() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha16(os.path.abspath(__file__))
    core_sha = sha16(os.path.join(HERE, "recgate_core.py"))
    analyze_sha = sha16(os.path.join(HERE, "analyze_recgate.py"))
    gate_sha = sha16(GATE_JSON_PATH)
    assert gate_sha == GATE_PARAMS_SHA16, f"gate params sha mismatch: {gate_sha}"
    gate_obj = json.load(open(GATE_JSON_PATH))
    t_cbf = float(gate_obj["thresholds"]["t_cbf"])
    t_adm = float(gate_obj["thresholds"]["t_adm"])

    feat_path = os.path.join(GS_DIR, "gate_features.py")
    train_clf_path = os.path.join(GS_DIR, "train_gate_clf.py")
    sys.path.insert(0, GS_DIR)
    assert sha16(feat_path) == FEAT_SHA16_EXPECTED
    assert sha16(os.path.join(GS_DIR, "gate_clf.npz")) == CLF_SHA16_EXPECTED
    clf_cfg = json.load(open(os.path.join(GS_DIR, "clf_config.json")))
    assert sha16(train_clf_path) == clf_cfg["train_clf_sha256_16"]
    K_gate = int(clf_cfg["K"])
    assert K_gate == K == 20
    extract_features = load_py_func("rg_feat", feat_path, "extract_features")
    predict_proba = load_py_func("rg_tclf", train_clf_path, "predict_proba")
    npz = np.load(os.path.join(GS_DIR, "gate_clf.npz"))
    clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}

    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
        assert os.path.exists(PREREG_PATH), "PREREG_RECGATE_FEAS.md missing before formal run"
        assert not os.path.exists(os.path.join(HERE, "recgate_feas_analysis.json")), "analysis already exists; refuse rerun"
    torch.use_deterministic_algorithms(True)

    man = json.load(open(MANIFEST_1202))
    cbf_paths = {}
    cbf_sha_full = {}
    for ps in POLICY_SEEDS:
        info = man["checkpoints"][f"fixed_force_penalty_seed{ps}"]
        p = info["path"] if os.path.isabs(info["path"]) else os.path.join("/data/coding/dsrl", info["path"])
        h = sha256_full(p)
        assert h == info["sha256"]
        cbf_paths[ps] = p
        cbf_sha_full[f"fixed_force_penalty_seed{ps}"] = h

    out_path = os.path.join(HERE, "smoke_records.jsonl") if args.smoke else os.path.join(HERE, "recgate_branches.jsonl")
    meta_path = os.path.join(HERE, "smoke_meta.json") if args.smoke else os.path.join(HERE, "recgate_meta.json")
    done = set()
    if not args.smoke:
        prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            assert prev["script_sha256_16"] == script_sha and prev["core_sha256_16"] == core_sha
            assert prev["analyze_sha256_16"] == analyze_sha
            assert prev["gate_params_sha256_16"] == gate_sha
            assert abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) < 1e-3, "PREREG modified"
        else:
            assert not os.path.exists(out_path)
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                               prereg_mtime_epoch=prereg_mtime_epoch, script_sha256_16=script_sha,
                               core_sha256_16=core_sha, analyze_sha256_16=analyze_sha,
                               gate_params_sha256_16=gate_sha, t_cbf=t_cbf, t_adm=t_adm,
                               gate_clf_sha256_16=CLF_SHA16_EXPECTED, K=K_gate,
                               offset_dx=OFFSET_DX, seed0=REC_SEED0, n=REC_N, block=REC_BLOCK,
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
        # 覆盖三种门控组合：两变体均未标记（有快照）、仅 R_CBF_ADM 标记（若 t_cbf<t_adm）、两变体均标记
        p_mid = 0.5 * (t_cbf + t_adm) if t_cbf != t_adm else t_cbf
        specs = [("smoke_none_flagged", 760001, 2, 0.99),
                 ("smoke_mid_gate", 760001, 2, round(p_mid, 6)),
                 ("smoke_all_flagged", 760900, 1, 0.01)]
        rows = []
        with open(out_path, "w") as fout:
            for bname, seed, ps, fpf in specs:
                r = make_row(env, e, sim, rob, fx, models_base, models_cbf, clf, predict_proba,
                             extract_features, K_gate, t_cbf, t_adm, script_sha, seed, ps, "SMOKE", force_pfail=fpf)
                assert r["branch_executed"], f"smoke expected snapshot branch at seed {seed}"
                exp_c, exp_a = compute_flags(fpf, t_cbf, t_adm)
                assert (r["flagged_R_CBF"], r["flagged_R_CBF_ADM"]) == (exp_c, exp_a), "flag assembly mismatch"
                if not exp_c and not exp_a:
                    assert r["handoff_R_CBF"] == dict(success=r["base"]["success"], oe_fti=r["base"]["oe_fti"], oe_ms_peak=r["base"]["oe_ms_peak"])
                    assert r["handoff_R_CBF_ADM"] == dict(success=r["base"]["success"], oe_fti=r["base"]["oe_fti"], oe_ms_peak=r["base"]["oe_ms_peak"])
                rows.append(r)
                fout.write(json.dumps(r) + "\n")
                fout.flush()
                print(f"[RG SMOKE {bname} seed={seed}] base_succ={r['base']['success']} p_fail={r['p_fail']:.4f} "
                      f"fl_c={r['flagged_R_CBF']} fl_a={r['flagged_R_CBF_ADM']} "
                      f"RC={r['handoff_R_CBF']['success']} RCA={r['handoff_R_CBF_ADM']['success']}", flush=True)
        if t_cbf < t_adm:
            assert rows[1]["flagged_R_CBF"] is False and rows[1]["flagged_R_CBF_ADM"] is True, "divergent flag case not exercised"
        # 端到端复现性核验：完整重跑第 2 行（分叉标志不同的组合行），除 elapsed_s 外逐字段完全一致
        r_repeat = make_row(env, e, sim, rob, fx, models_base, models_cbf, clf, predict_proba,
                            extract_features, K_gate, t_cbf, t_adm, script_sha, specs[1][1], specs[1][2], "SMOKE",
                            force_pfail=specs[1][3])
        a_clean = {k: v for k, v in rows[1].items() if k != "elapsed_s"}
        b_clean = {k: v for k, v in r_repeat.items() if k != "elapsed_s"}
        assert a_clean == b_clean, "make_row not bitwise repeatable across full dict"
        print("RECGATE_SMOKE_PASS (repeatable=True, shared_base_diffusion=True, flag_cases=3)", flush=True)
        return

    fout = open(out_path, "a")
    t_start = time.time()
    n_new = 0
    for i in range(REC_N):
        ep_seed = REC_SEED0 + i
        assert_rec_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps(ep_seed)
        row = make_row(env, e, sim, rob, fx, models_base, models_cbf, clf, predict_proba,
                       extract_features, K_gate, t_cbf, t_adm, script_sha, ep_seed, ps, REC_BLOCK, force_pfail=None)
        assert row["p_fail"] is not None or not row["branch_executed"]
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        n_new += 1
        if n_new % 10 == 0 or i == 0:
            print(f"[RG feas {i+1}/{REC_N}] seed={ep_seed} base={int(row['base']['success'])} "
                  f"flC={int(row['flagged_R_CBF'])} flA={int(row['flagged_R_CBF_ADM'])} "
                  f"RC={int(row['handoff_R_CBF']['success'])} RCA={int(row['handoff_R_CBF_ADM']['success'])} "
                  f"wall={time.time()-t_start:.0f}s", flush=True)
    fout.close()
    print("RECGATE_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
