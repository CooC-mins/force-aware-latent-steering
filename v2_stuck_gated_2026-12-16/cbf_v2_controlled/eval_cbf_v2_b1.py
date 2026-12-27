#!/usr/bin/env python3
"""Controlled-OE-DSRL B1 4 臂直接闭环仿真（ps=1 固定配对，+10mm，100-chunk 400 步不早停）。

四臂（同进程串行、共享同一 base_policy 实例、均 raw predict_diffused 无 adm15）：
  baseline    ：全程 models_base[1]
  CBF_v2_t0   ：全程新暖启动 CBF_v2（从头 t=0 跑新专家，固定顺序第 1 优先确证候选）
  Route_v2    ：前段 baseline，Route_v2 物理门触发后锁存切新 CBF_v2（固定顺序第 2 候选，仅前者不过才确证检验）
  CBF_old_t0  ：全程旧 fixed_force_penalty 权重（Q11/Q12 勘误后仅作独立盆地参照臂，非候选）
"""
import os
import sys
import time
import math
import json
import hashlib
import argparse
import warnings

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor

from cv2_core import (ACT, DT, MAX_CHUNKS, SALT, NUT_ADR, B1_PS, B1_N, B1_R1_SEED0, B1_R1_BLOCK, B1_OFFSET_DX,
                     ARMS, assert_b1_eval_seed, expected_b1_ps, update_switched, model_kind_for_arm)
from train_cbf_v2_warm import CKPTS_BASE  # 仅共享 ckpt 路径字典（train_cbf_v2_warm 顶层不启动训练）

PREREG_PATH = os.path.join(HERE, "PREREG_CBF_V2_B1.md")
META_PATH = os.path.join(HERE, "b1_meta.json")
TRAIN_DONE_PATH = os.path.join(HERE, "b1_train_done.json")
SMOKE_SUM_PATH = os.path.join(HERE, "smoke_train_summary.json")


def sha256_full(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sha16(p):
    return sha256_full(p)[:16]


def traj_payload(d):
    return {k: v for k, v in d.items() if k not in ("arm", "switched", "ckpt_role")}


def run_arm_episode(env, sim, rob, fx, model_base, model_new, model_old, arm, ep_seed, ps, gate_opts=None):
    assert arm in ARMS
    obs, _derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += B1_OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    succeeded = False
    first_succ_chunk = None
    switched = False
    switch_ci = None
    n_cbf_chunks = 0          # 记录切到目标新 CBF 的 chunk 数（Route_v2 语义：切给 new_cbf 的 chunk 数）
    oe_fti, oe_ms_peak = 0.0, 0.0
    n_steps, n_chunks = 0, 0
    nan_free = True
    chunks_log = []

    for ci in range(MAX_CHUNKS):
        switched = update_switched(arm, ci, chunks_log, switched, gate_opts)
        if arm == "Route_v2" and switch_ci is None and switched:
            switch_ci = ci
        kind = model_kind_for_arm(arm, switched)
        if kind == "new_cbf":
            n_cbf_chunks += 1
        model = model_base if kind == "base" else (model_new if kind == "new_cbf" else model_old)

        obs_b = obs[None, :] if np.ndim(obs) == 1 else obs
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a

        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        f_sum = 0.0
        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            obs, _r, _d, info_i = env.step(a_raw)
            fr_post = fx.read()
            oe_step = float(fr_post["oe_sum_pegenv"])
            ms_step = float(fr_post["oe_ms"])
            f_sum += oe_step
            oe_fti += oe_step * DT
            oe_ms_peak = max(oe_ms_peak, ms_step)
            if not (math.isfinite(oe_fti) and math.isfinite(oe_ms_peak) and np.all(np.isfinite(a_raw))):
                nan_free = False
            if bool(info_i.get("is_success", False)):
                if not succeeded:
                    first_succ_chunk = ci
                succeeded = True
            n_steps += 1
        n_chunks += 1
        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        f_mean = f_sum / ACT
        disp_mm = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        chunks_log.append([ci, round(float(p_end[2]), 6), round(disp_mm, 4), round(f_mean, 4), bool(succeeded)])

    is_ref_nonswitch = arm in ("baseline", "CBF_v2_t0", "CBF_old_t0")
    return dict(arm=arm, success=bool(succeeded), first_succ_chunk=first_succ_chunk,
                switched=(None if is_ref_nonswitch else bool(switched)),
                switch_ci=(None if is_ref_nonswitch else (int(switch_ci) if switch_ci is not None else None)),
                n_cbf_chunks=(int(n_cbf_chunks) if arm == "Route_v2" else (100 if arm in ("CBF_v2_t0", "CBF_old_t0") else 0)),
                n_chunks=int(n_chunks), n_steps=int(n_steps),
                nan_free=bool(nan_free), oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                chunks=chunks_log)


def run_seed_row(env, sim, rob, fx, models, script_sha, ep_seed, ps, block, gate_opts=None):
    arms_out = {}
    for arm in ARMS:
        arms_out[arm] = run_arm_episode(env, sim, rob, fx, models["base"], models["new"], models["old"],
                                       arm, ep_seed, ps, gate_opts=gate_opts)
    return dict(ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=B1_OFFSET_DX,
                max_chunks=MAX_CHUNKS, early_stop=False, script_sha256_16=script_sha, arms=arms_out)


def check_row_integrity(r, expected_block=None):
    assert r["early_stop"] is False and r["max_chunks"] == MAX_CHUNKS and r["offset_dx"] == B1_OFFSET_DX
    if expected_block is not None:
        assert r["block"] == expected_block
    assert sorted(r["arms"].keys()) == sorted(ARMS)
    b = r["arms"]["baseline"]
    for arm in ARMS:
        a = r["arms"][arm]
        assert a["n_steps"] == 400 and a["n_chunks"] == 100 and a["nan_free"] and len(a["chunks"]) == 100
        assert np.isfinite(a["oe_fti"]) and np.isfinite(a["oe_ms_peak"])
    # 非候选固定臂的元字段与从 t=0 语义核验（CBF_v2_t0/CBF_old_t0 前 0 chunk 切换语义由 model_kind 保证）
    for arm in ("baseline", "CBF_v2_t0", "CBF_old_t0"):
        a = r["arms"][arm]
        assert a["switched"] is None and a["switch_ci"] is None
        assert a["n_cbf_chunks"] == (100 if arm in ("CBF_v2_t0", "CBF_old_t0") else 0)

    a = r["arms"]["Route_v2"]
    sc = a["switch_ci"]
    assert isinstance(a["switched"], bool) and (a["switched"] is False) == (sc is None)
    if sc is None:
        assert a["n_cbf_chunks"] == 0
        assert traj_payload(a) == traj_payload(b), "Route_v2 unswitched I=0 violated"
    else:
        assert a["switched"] is True and isinstance(sc, int) and 0 <= sc < MAX_CHUNKS
        assert a["n_cbf_chunks"] == MAX_CHUNKS - sc
        assert a["chunks"][:sc] == b["chunks"][:sc], "Route_v2 pre-switch chunk mismatch"


def ensure_clean_tail(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    data = open(path, "rb").read()
    if data.endswith(b"\n"):
        return
    last_nl = data.rfind(b"\n")
    with open(path, "r+b") as f:
        f.truncate(last_nl + 1)
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha16(os.path.abspath(__file__))
    core_sha = sha16(os.path.join(HERE, "cv2_core.py"))
    analyze_sha = sha16(os.path.join(HERE, "analyze_cbf_v2_b1.py"))
    wrapper_sha = sha16(os.path.join(HERE, "oe_penalty_wrapper.py"))
    train_sha = sha16(os.path.join(HERE, "train_cbf_v2_warm.py"))

    torch.use_deterministic_algorithms(True)

    ps = B1_PS
    if args.smoke:
        assert os.path.exists(SMOKE_SUM_PATH), "run train --smoke before eval --smoke"
        st_sum = json.load(open(SMOKE_SUM_PATH))
        new_ckpt = st_sum["ckpt_path"]
        assert sha256_full(new_ckpt) == st_sum["ckpt_sha256"]
        out_path = os.path.join(HERE, "smoke_records.jsonl")
        block_name = "SMOKE_B1"
        seed_pairs = [(760001, 1), (760900, 1)]
    else:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG required")
        assert os.path.exists(PREREG_PATH) and os.path.exists(META_PATH) and os.path.exists(TRAIN_DONE_PATH)
        assert not os.path.exists(os.path.join(HERE, "b1_analysis.json")), "b1_analysis.json exists; refuse rerun"
        meta = json.load(open(META_PATH))
        assert abs(os.path.getmtime(PREREG_PATH) - float(meta["prereg_mtime_epoch"])) < 1e-3, "PREREG mtime changed"
        cur_map = dict(meta["locked_sha16_map"])
        cur_map["eval"] = script_sha
        cur_map["core"] = core_sha
        cur_map["analyze"] = analyze_sha
        cur_map["wrapper"] = wrapper_sha
        cur_map["train"] = train_sha
        cur_map["run_sh"] = sha16(os.path.join(HERE, "run_b1_formal.sh"))
        assert cur_map == meta["locked_sha16_map"], "code sha16 mismatch vs b1_meta.json"
        st_sum = json.load(open(TRAIN_DONE_PATH))
        new_ckpt = st_sum["ckpt_path"]
        assert sha256_full(new_ckpt) == st_sum["ckpt_sha256"], "trained ckpt sha mismatch"
        assert st_sum["locked_sha16_map"] == meta["locked_sha16_map"]
        assert abs(st_sum["prereg_mtime_epoch"] - float(meta["prereg_mtime_epoch"])) < 1e-3
        out_path = os.path.join(HERE, "b1_episodes.jsonl")
        block_name = B1_R1_BLOCK
        seed_pairs = None

    # 加载共享底座与三组策略（base/new/old 都注入同一个 base_policy）
    man = json.load(open("/data/coding/dsrl/formal_reeval_96w_2026-12-02/manifest.json"))
    cbf_old_info = man["checkpoints"][f"fixed_force_penalty_seed{ps}"]
    cbf_old_path = cbf_old_info["path"] if os.path.isabs(cbf_old_info["path"]) else os.path.join("/data/coding/dsrl", cbf_old_info["path"])
    assert sha256_full(cbf_old_path) == cbf_old_info["sha256"]
    if not args.smoke:
        assert sha256_full(CKPTS_BASE[ps]) == meta["base_ckpt_sha256"][str(ps)]
        assert sha256_full(cbf_old_path) == meta["cbf_old_ckpt_sha256"][f"fixed_force_penalty_seed{ps}"]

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
    models = dict(
        base=DSRL.load(CKPTS_BASE[ps], env=None, device="cuda", custom_objects={"diffusion_policy": base_policy}),
        new=DSRL.load(new_ckpt, env=None, device="cuda", custom_objects={"diffusion_policy": base_policy}),
        old=DSRL.load(cbf_old_path, env=None, device="cuda", custom_objects={"diffusion_policy": base_policy}),
    )
    assert all(m.diffusion_policy is base_policy for m in models.values())

    if args.smoke:
        rows = []
        with open(out_path, "w") as fout:
            for seed, sps in seed_pairs:
                r = run_seed_row(env, sim, rob, fx, models, script_sha, seed, sps, block_name)
                check_row_integrity(r, block_name)
                rows.append(r)
                fout.write(json.dumps(r) + "\n")
                fout.flush()
                a = r["arms"]
                print(f"[B1 SMOKE seed={seed}] " + " ".join(
                    f"{arm}:s={int(a[arm]['success'])},sw={a[arm]['switch_ci']}" for arm in ARMS), flush=True)
        r_off = run_seed_row(env, sim, rob, fx, models, script_sha, 760001, 1, "SMOKE_B1_OFF", gate_opts={"disable_switch": True})
        check_row_integrity(r_off, "SMOKE_B1_OFF")
        assert r_off["arms"]["Route_v2"]["switch_ci"] is None
        r_f5 = run_seed_row(env, sim, rob, fx, models, script_sha, 760001, 1, "SMOKE_B1_F5", gate_opts={"force_trigger_ci": 5})
        check_row_integrity(r_f5, "SMOKE_B1_F5")
        assert r_f5["arms"]["Route_v2"]["switch_ci"] == 5 and r_f5["arms"]["Route_v2"]["n_cbf_chunks"] == 95
        assert r_f5["arms"]["Route_v2"]["chunks"][:5] == r_f5["arms"]["baseline"]["chunks"][:5]
        # 单臂重跑逐字段相等
        r_ps = run_arm_episode(env, sim, rob, fx, models["base"], models["new"], models["old"], "Route_v2", 760001, 1)
        r_nv = run_arm_episode(env, sim, rob, fx, models["base"], models["new"], models["old"], "CBF_v2_t0", 760001, 1)
        assert r_ps == rows[0]["arms"]["Route_v2"] and r_nv == rows[0]["arms"]["CBF_v2_t0"]
        print("B1_SMOKE_PASS (nonstop_400_steps=True, pre_switch_traj_identity=True, unswitched_I0_smoke=True, forced_switch_path=True, shared_base_dp=True, repeatable=True)", flush=True)
        return

    # 正式循环（支持按已完成 seed 断点续跑）
    done = set()
    if os.path.exists(META_PATH) and os.path.exists(out_path):
        ensure_clean_tail(out_path)
        for l in open(out_path):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            assert_b1_eval_seed(r["ep_seed"])
            assert r["policy_seed"] == expected_b1_ps(r["ep_seed"]) and r["policy_seed"] == ps
            assert r["script_sha256_16"] == script_sha
            assert r.get("new_cbf_ckpt_sha16") == st_sum["ckpt_sha16"]
            check_row_integrity(r, B1_R1_BLOCK)
            assert r["ep_seed"] not in done
            done.add(int(r["ep_seed"]))
        print(f"B1 Resume: {len(done)} complete rows loaded", flush=True)

    fout = open(out_path, "a")
    t_start = time.time()
    n_new = 0
    for i in range(B1_N):
        ep_seed = B1_R1_SEED0 + i
        assert_b1_eval_seed(ep_seed)
        if ep_seed in done:
            continue
        ps_i = expected_b1_ps(ep_seed)
        row = run_seed_row(env, sim, rob, fx, models, script_sha, ep_seed, ps_i, B1_R1_BLOCK)
        check_row_integrity(row, B1_R1_BLOCK)
        row["new_cbf_ckpt_sha16"] = st_sum["ckpt_sha16"]
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        os.fsync(fout.fileno())
        n_new += 1
        if n_new % 5 == 0 or i == 0:
            el = time.time() - t_start
            eta_s = el / max(n_new, 1) * (B1_N - (len(done) + n_new))
            a = row["arms"]
            print(f"[B1 {len(done)+n_new}/{B1_N}] seed={ep_seed} base={int(a['baseline']['success'])} "
                  f"NEW={int(a['CBF_v2_t0']['success'])} Route={int(a['Route_v2']['success'])}/{a['Route_v2']['switch_ci']} "
                  f"OLD={int(a['CBF_old_t0']['success'])} wall={el/60:.1f}m eta={eta_s/60:.1f}m", flush=True)
    fout.close()
    print("B1_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
