#!/usr/bin/env python3
"""Sparse Phase-Stall Physical Gate 4 臂直接闭环仿真。

协议：100 chunks（400 env steps）不早停，success 全程 OR 锁存，offset +10mm，全新零暴露种子 763400–763599。
四臂（同进程串行，每臂开头独立 seed_all_for_episode 重置全部 RNG，共享同一 base_policy 扩散底座，均不加 adm）：
  baseline       ：全程 baseline actor
  CBF_t0         ：t=0 起全程 CBF actor（同协议不早停头对头参照臂，非候选）
  PhaseStallGate ：唯一确证候选，前段 baseline，力-高度区间停滞物理条件满足后自下一 chunk 起点锁存切 CBF（无超时兜底）
  Timer20        ：预注册描述性定时参照臂（非确证候选），前 20 chunk baseline，ci>=20 起锁存切 CBF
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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor

from sg_core import (ACT, DT, MAX_CHUNKS, OFFSET_DX, SALT, POLICY_SEEDS,
                     SG_SEED0, SG_N, SG_BLOCK, ARMS, CANDIDATES, REF_SWITCH_ARMS, GATE_CONSTANTS,
                     assert_sg_seed, expected_ps, update_switched, use_cbf_for_arm)

NUT_ADR = 9
MANIFEST_1202 = "/data/coding/dsrl/formal_reeval_96w_2026-12-02/manifest.json"
PREREG_PATH = os.path.join(HERE, "PREREG_SG.md")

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


def traj_payload(d):
    """去掉臂名 'arm' 与门状态标志 'switched' 的轨迹载荷（baseline.switched 为 None，未切换候选为 False，二者本就不等；switch_ci 均为 None、n_cbf_chunks 均为 0 仍保留校验）。"""
    return {k: v for k, v in d.items() if k not in ("arm", "switched")}


def run_arm_episode(env, sim, rob, fx, model_base, model_cbf, arm, ep_seed, ps, gate_opts=None):
    assert arm in ARMS
    obs, _derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy()
    q[NUT_ADR] += OFFSET_DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]

    succeeded = False
    first_succ_chunk = None
    switched = False
    switch_ci = None
    n_cbf_chunks = 0
    oe_fti, oe_ms_peak = 0.0, 0.0
    n_steps, n_chunks = 0, 0
    nan_free = True
    chunks_log = []

    for ci in range(MAX_CHUNKS):
        # 门触发判定发生在本 chunk 动作生成之前，只读取已完成 chunks_log（0..ci-1）
        switched = update_switched(arm, ci, chunks_log, switched, gate_opts)
        if arm not in ("baseline", "CBF_t0") and switch_ci is None and switched:
            switch_ci = ci
        use_cbf = use_cbf_for_arm(arm, switched)
        if use_cbf:
            n_cbf_chunks += 1
        model = model_cbf if use_cbf else model_base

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

    return dict(arm=arm, success=bool(succeeded), first_succ_chunk=first_succ_chunk,
                switched=(bool(switched) if arm not in ("baseline", "CBF_t0") else None),
                switch_ci=(int(switch_ci) if switch_ci is not None else None),
                n_cbf_chunks=int(n_cbf_chunks), n_chunks=int(n_chunks), n_steps=int(n_steps),
                nan_free=bool(nan_free), oe_fti=round(oe_fti, 4), oe_ms_peak=round(oe_ms_peak, 4),
                chunks=chunks_log)


def run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, ep_seed, ps, block, gate_opts=None):
    arms_out = {}
    for arm in ARMS:
        arms_out[arm] = run_arm_episode(env, sim, rob, fx, models_base[ps], models_cbf[ps],
                                       arm, ep_seed, ps, gate_opts=gate_opts)
    return dict(ep_seed=int(ep_seed), policy_seed=int(ps), block=block, offset_dx=OFFSET_DX,
                max_chunks=MAX_CHUNKS, early_stop=False, script_sha256_16=script_sha, arms=arms_out)


def check_row_integrity(r, expected_block=None):
    assert r["early_stop"] is False and r["max_chunks"] == MAX_CHUNKS and r["offset_dx"] == OFFSET_DX
    if expected_block is not None:
        assert r["block"] == expected_block
    assert sorted(r["arms"].keys()) == sorted(ARMS)
    b = r["arms"]["baseline"]
    for arm in ARMS:
        a = r["arms"][arm]
        assert a["n_steps"] == 400 and a["n_chunks"] == 100 and a["nan_free"] and len(a["chunks"]) == 100
        assert np.isfinite(a["oe_fti"]) and np.isfinite(a["oe_ms_peak"])
    for v in CANDIDATES:
        a = r["arms"][v]
        sc = a["switch_ci"]
        assert isinstance(a["switched"], bool)
        assert (a["switched"] is False) == (sc is None)
        if sc is None:
            assert a["n_cbf_chunks"] == 0
            assert traj_payload(a) == traj_payload(b), f"unswitched I=0 violated: {v}"
        else:
            assert a["switched"] is True and isinstance(sc, int) and 0 <= sc < MAX_CHUNKS
            assert a["n_cbf_chunks"] == MAX_CHUNKS - sc
            assert a["chunks"][:sc] == b["chunks"][:sc], f"pre-switch chunk trajectory mismatch: {v}"
    for v in REF_SWITCH_ARMS:
        # Timer20 参照臂：无 gate_opts 覆盖（含冒烟 override 用例也恒按 TIMER_K=20 切换）
        a = r["arms"][v]
        k_ref = int(GATE_CONSTANTS["TIMER_K"])
        assert a["switched"] is True and a["switch_ci"] == k_ref, f"Timer20 switch_ci mismatch: {a['switch_ci']}"
        assert a["n_cbf_chunks"] == MAX_CHUNKS - k_ref
        assert a["chunks"][:k_ref] == b["chunks"][:k_ref], f"Timer20 pre-switch trajectory mismatch: {v}"


def ensure_clean_tail(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    data = open(path, "rb").read()
    if data.endswith(b"\n"):
        return
    last_nl = data.rfind(b"\n")
    cut = last_nl + 1
    with open(path, "r+b") as f:
        f.truncate(cut)
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    script_sha = sha16(os.path.abspath(__file__))
    core_sha = sha16(os.path.join(HERE, "sg_core.py"))
    analyze_sha = sha16(os.path.join(HERE, "analyze_sg_handoff.py"))

    if not args.smoke:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
        assert os.path.exists(PREREG_PATH), "PREREG_SG.md missing before formal run"
        assert not os.path.exists(os.path.join(HERE, "sg_analysis.json")), "sg_analysis.json exists; refuse rerun"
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

    out_path = os.path.join(HERE, "smoke_records.jsonl") if args.smoke else os.path.join(HERE, "sg_episodes.jsonl")
    meta_path = os.path.join(HERE, "smoke_meta.json") if args.smoke else os.path.join(HERE, "sg_meta.json")
    done = set()
    if not args.smoke:
        prereg_mtime_epoch = os.path.getmtime(PREREG_PATH)
        if os.path.exists(meta_path):
            prev = json.load(open(meta_path))
            assert prev["script_sha256_16"] == script_sha and prev["core_sha256_16"] == core_sha
            assert prev["analyze_sha256_16"] == analyze_sha
            assert abs(prev["prereg_mtime_epoch"] - prereg_mtime_epoch) < 1e-3, "PREREG modified"
            assert prev["gate_constants"] == GATE_CONSTANTS
        else:
            assert not os.path.exists(out_path)
            with open(meta_path, "w") as f:
                json.dump(dict(created=time.strftime("%F %T"), created_ts=time.time(),
                               prereg_mtime_epoch=prereg_mtime_epoch, script_sha256_16=script_sha,
                               core_sha256_16=core_sha, analyze_sha256_16=analyze_sha,
                               gate_constants=GATE_CONSTANTS,
                               MAX_CHUNKS=MAX_CHUNKS, early_stop=False, offset_dx=OFFSET_DX,
                               seed0=SG_SEED0, n=SG_N, block=SG_BLOCK, arms=ARMS,
                               cbf_ckpt_sha256_full=cbf_sha_full,
                               base_dp_ckpt_sha256=sha256_full(cfg.base_policy_path),
                               cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG")), f, indent=2)
        ensure_clean_tail(out_path)
        if os.path.exists(out_path):
            for l in open(out_path):
                l = l.strip()
                if not l:
                    continue
                r = json.loads(l)
                assert_sg_seed(r["ep_seed"])
                assert r["policy_seed"] == expected_ps(r["ep_seed"]), f"policy_seed mismatch on resume: {r['ep_seed']}"
                check_row_integrity(r, SG_BLOCK)
                assert r["ep_seed"] not in done, f"duplicate completed seed in jsonl: {r['ep_seed']}"
                done.add(int(r["ep_seed"]))
            print(f"Resume: {len(done)} complete seed rows already in {os.path.basename(out_path)}", flush=True)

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
    assert all(models_cbf[ps].diffusion_policy is models_base[ps].diffusion_policy for ps in POLICY_SEEDS)

    if args.smoke:
        specs = [("smoke_seed1", 760001, 2), ("smoke_seed2", 760900, 1)]
        rows = []
        with open(out_path, "w") as fout:
            for bname, seed, ps in specs:
                r = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, seed, ps, "SMOKE_SG")
                check_row_integrity(r, "SMOKE_SG")
                rows.append(r)
                fout.write(json.dumps(r) + "\n")
                fout.flush()
                a = r["arms"]
                print(f"[SG SMOKE {bname} seed={seed}] " + " ".join(
                    f"{arm}:s={int(a[arm]['success'])},sw_ci={a[arm]['switch_ci']}" for arm in ARMS), flush=True)
        # 非空覆盖纯未切换 I=0（disable_switch 纯软件测试开关，仅作用于候选 PhaseStallGate）
        r_off = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, 760001, 2, "SMOKE_OFF", gate_opts={"disable_switch": True})
        check_row_integrity(r_off, "SMOKE_OFF")
        for v in CANDIDATES:
            assert r_off["arms"][v]["switch_ci"] is None and traj_payload(r_off["arms"][v]) == traj_payload(r_off["arms"]["baseline"])
        # 非空覆盖显式切换路径与触发前恒等（force_trigger_ci=5 纯软件测试开关，仅作用于候选 PhaseStallGate）
        r_f5 = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, 760001, 2, "SMOKE_F5", gate_opts={"force_trigger_ci": 5})
        check_row_integrity(r_f5, "SMOKE_F5")
        for v in CANDIDATES:
            assert r_f5["arms"][v]["switch_ci"] == 5 and r_f5["arms"][v]["n_cbf_chunks"] == 95
            assert r_f5["arms"][v]["chunks"][:5] == r_f5["arms"]["baseline"]["chunks"][:5]
        # 单臂独立重跑逐字段完全相等（arm dict 内无时间字段）
        r1_ps = run_arm_episode(env, sim, rob, fx, models_base[2], models_cbf[2], "PhaseStallGate", 760001, 2)
        r1_tm = run_arm_episode(env, sim, rob, fx, models_base[2], models_cbf[2], "Timer20", 760001, 2)
        assert r1_ps == rows[0]["arms"]["PhaseStallGate"], "PhaseStallGate arm not bitwise repeatable"
        assert r1_tm == rows[0]["arms"]["Timer20"], "Timer20 arm not bitwise repeatable"
        print("SG_SMOKE_PASS (nonstop_400_steps=True, pre_switch_traj_identity=True, unswitched_I0_smoke_nonempty=True, forced_switch_path=True, timer20_ref=True, repeatable=True)", flush=True)
        return

    fout = open(out_path, "a")
    t_start = time.time()
    n_new = 0
    for i in range(SG_N):
        ep_seed = SG_SEED0 + i
        assert_sg_seed(ep_seed)
        if ep_seed in done:
            continue
        ps = expected_ps(ep_seed)
        row = run_seed_row(env, sim, rob, fx, models_base, models_cbf, script_sha, ep_seed, ps, SG_BLOCK)
        check_row_integrity(row, SG_BLOCK)
        line = json.dumps(row) + "\n"
        fout.write(line)
        fout.flush()
        os.fsync(fout.fileno())
        n_new += 1
        if n_new % 5 == 0 or i == 0:
            el = time.time() - t_start
            eta_s = el / max(n_new, 1) * (SG_N - (len(done) + n_new))
            a = row["arms"]
            print(f"[SG {len(done)+n_new}/{SG_N}] seed={ep_seed} base={int(a['baseline']['success'])} "
                  f"cbf={int(a['CBF_t0']['success'])} PSG={int(a['PhaseStallGate']['success'])}/{a['PhaseStallGate']['switch_ci']} "
                  f"TM={int(a['Timer20']['success'])} "
                  f"wall={el/60:.1f}m eta={eta_s/60:.1f}m", flush=True)
    fout.close()
    print("SG_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
