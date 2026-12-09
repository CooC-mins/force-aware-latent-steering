#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_m2_hard.py — M2 必过硬测试（执行书 C5；任一失败禁止训练/正式评估）。

覆盖：T1 bulk frame 正交/det/范数保持/非法矩阵检测；T2 下压反力符号；T3 过载 dot(dp_active,F)≥-1e-7；
T4 切向保持；T5 I=0 恒等（复用 test_rng_identity.py）；T6 31D 维度/零记忆/一步延迟/无泄漏；
T7 直接噪声动作维度/clip 语义/同种子复现；T8 奖励分项/episode 惩罚上界/无 NaN；
T9 优化前后 DP 逐位不变且 SAC 参数更新；T10 reset/action scaling/100 chunk 终止/日志字段。
用法：/data/miniconda/envs/dsrl/bin/python m2_steer_comply_2026-12-09/test_m2_hard.py
"""
import os, sys, json, time, math, hashlib, subprocess, traceback, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl/m2_steer_comply_2026-12-09")
sys.path.append("./dppo")
import numpy as np
import torch

from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from utils import load_base_policy
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance
from m2_chunk_env import M2ChunkEnv
from m2_sac import M2SAC

RESULTS = []
STACK = {}


def report(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def get_stack(arm="steer_comply"):
    if arm not in STACK:
        env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                                 low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                                 dppo_path=cfg.dppo_path)
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        e = env
        while hasattr(e, 'env'):
            e = e.env
        sim, rob = e.sim, e.robots[0]
        fx = EnvForceExtractor(sim)
        bp = load_base_policy(cfg)
        for p in bp.base_policy.parameters():
            p.requires_grad_(False)
        adm = NormalAdmittance(f_th=15.0) if arm == "steer_comply" else None
        m2env = M2ChunkEnv(arm, env, sim, rob, fx, bp, admittance=adm, train_mode=False)
        STACK[arm] = (env, m2env, bp, sim, fx)
    return STACK[arm]


def t1_bulk_frame():
    env, m2env, bp, sim, fx = get_stack()
    m2env.reset(ep_seed=79000, rng_sync=EpisodeRNGSync.seed_all_for_episode)
    n_checked = 0
    for _ in range(40):
        m2env.step(np.zeros(28))
        contact = sim.data.contact
        frames = np.asarray(contact.frame)
        for i in range(contact.dim.shape[0] if hasattr(contact, 'dim') else 0):
            pass
        n_con = sim.data.ncon
        for i in range(n_con):
            R = frames[i].reshape(3, 3).astype(np.float64)
            ortho = np.allclose(R @ R.T, np.eye(3), atol=1e-4)
            det = abs(np.linalg.det(R) - 1.0) < 1e-3
            if not (ortho and det):
                report("T1 bulk frame 正交/det", False, f"contact {i}: ortho={ortho} det={np.linalg.det(R):.4f}")
                return
            n_checked += 1
    # 非法矩阵检测（同一判据必须能拒绝）
    bad = np.array([[1.0, 0.5, 0.0], [0, 1, 0], [0, 0, 1]])
    illegal_detected = not np.allclose(bad @ bad.T, np.eye(3), atol=1e-4)
    report("T1 bulk frame 正交/det/非法检测", illegal_detected and n_checked > 0,
           f"checked {n_checked} contact frames, illegal matrix rejected={illegal_detected}")


def t2_force_sign():
    env, m2env, bp, sim, fx = get_stack()
    m2env.reset(ep_seed=79001, rng_sync=EpisodeRNGSync.seed_all_for_episode)
    pos = 0
    for _ in range(60):
        m2env.step(np.zeros(28))
        fr = fx.read()
        if fr["f_ctl_norm"] > 1.0:
            if fr["f_ctl_vec"][2] > 0:
                pos += 1
            else:
                report("T2 下压反力符号", False, f"F_ctl[2]={fr['f_ctl_vec'][2]:.3f} <= 0")
                return
    report("T2 下压反力符号", pos > 0, f"{pos} 个接触步 F_ctl[2]>0")


def t3_admittance_sign():
    flt = NormalAdmittance(f_th=15.0)
    rng = np.random.default_rng(0)
    n_trig = 0
    for _ in range(200):
        f_vec = rng.normal(size=3)
        f_vec[2] = abs(f_vec[2])
        f_vec = f_vec / np.linalg.norm(f_vec) * rng.uniform(15.5, 40.0)
        fr = {"f_ctl_vec": f_vec, "f_ctl_norm": float(np.linalg.norm(f_vec)), "cancel_ratio": 1.0}
        # |a[:3]|≤0.6 → |dp_exec| ≤ 0.6*0.05 + d_max(0.015) = 0.045 < output_max(0.05)，
        # 出口 clip 永不介入，(a2-a)*0.05 才能逐位还原 wrapper 内部未截断的 dp_yield；
        # 截断效应属动作空间饱和，由 clip_loss_tangential 日志另行覆盖（wrapper 冻结不可改）。
        a = np.zeros(7); a[:3] = rng.uniform(-0.6, 0.6, 3)
        y_old = flt.y_state.copy()
        a2, info = flt.apply(a, fr)
        if info["triggered"] and info["intervened"]:
            dp_yield = (a2[:3] - a[:3]) * 0.05
            dp_active = dp_yield - flt.beta_adm * y_old
            if float(np.dot(dp_active, f_vec)) < -1e-7:
                report("T3 过载 dot(dp_active,F)≥-1e-7", False, f"dot={np.dot(dp_active, f_vec)}")
                return
            n_trig += 1
    report("T3 过载 dot(dp_active,F)≥-1e-7", n_trig > 0, f"{n_trig}/200 触发步全部满足")


def t4_tangential_preservation():
    flt = NormalAdmittance(f_th=15.0)
    f_vec = np.array([0.0, 0.0, 30.0])   # 过载，法向 +z
    fr = {"f_ctl_vec": f_vec, "f_ctl_norm": 30.0, "cancel_ratio": 1.0}
    a = np.zeros(7); a[:3] = [0.6, -0.4, -0.5]  # 有切向 + 向内法向分量
    a2, info = flt.apply(a, fr)
    dp_in = a[:3] * 0.05; dp_out = a2[:3] * 0.05
    n_hat = np.array([0.0, 0.0, 1.0])
    t_in = dp_in - np.dot(dp_in, n_hat) * n_hat
    t_out = dp_out - np.dot(dp_out, n_hat) * n_hat
    # y_state 沿 n̂（首步 y_old=0，退让只沿法向）→ 切向必须逐位保持
    ok = info["intervened"] and np.allclose(t_in, t_out, atol=1e-9)
    report("T4 过载切向保持", ok, f"‖Δt‖={np.linalg.norm(t_in - t_out):.2e}, intervened={info['intervened']}")


def t5_rng_identity():
    r = subprocess.run(["/data/miniconda/envs/dsrl/bin/python", "tests/test_rng_identity.py"],
                       capture_output=True, text=True, cwd="/data/coding/dsrl", timeout=1800)
    ok = r.returncode == 0 and "PASS" in r.stdout
    report("T5 I=0 恒等（复用 test_rng_identity.py）", ok, r.stdout.strip().splitlines()[-1][:120] if r.stdout else r.stderr[-200:])


def t6_memory_31d():
    env, m2env, bp, sim, fx = get_stack()
    obs0 = m2env.reset(ep_seed=79002, rng_sync=EpisodeRNGSync.seed_all_for_episode)
    if obs0.shape != (31,):
        report("T6 31D 维度/零记忆/一步延迟", False, f"obs dim {obs0.shape}")
        return
    zero_mem = np.allclose(obs0[23:], 0.0)
    obs1, _, _, info1 = m2env.step(np.zeros(28))
    h0 = info1["h"]
    delay_ok = np.allclose(obs1[23:], h0, atol=1e-6)          # 一步延迟
    obs2, _, _, info2 = m2env.step(np.zeros(28))
    delay_ok2 = np.allclose(obs2[23:], info2["h"], atol=1e-6)
    finite = np.all(np.isfinite(obs0)) and np.all(np.isfinite(obs1)) and np.all(np.isfinite(obs2))
    report("T6 31D 维度/零记忆/一步延迟/无泄漏",
           zero_mem and delay_ok and delay_ok2 and finite,
           f"dim=31, h_-1=0:{zero_mem}, delay:{delay_ok and delay_ok2}, finite:{finite}")


def t7_action_semantics():
    env, m2env, bp, sim, fx = get_stack()
    captured = {}
    cls = type(bp)                       # 实例属性 __call__ 不生效，必须 patch 类
    orig = cls.__call__
    def spy(self, obs, w, return_numpy=True):
        captured["w"] = w.detach().cpu().numpy().copy()
        return orig(self, obs, w, return_numpy)
    cls.__call__ = spy
    try:
        m2env.reset(ep_seed=79003, rng_sync=EpisodeRNGSync.seed_all_for_episode)
        a_big = np.full(28, 5.0)
        m2env.step(a_big)
        w = captured["w"]
        # w 为 float32：先 cast 到 float64 再算范数，否则 float32 累加舍入(~2e-7) 超出 1e-9 容差
        clip_ok = w.shape == (1, 4, 7) and np.allclose(w, 2.0) and abs(np.linalg.norm(w.astype(np.float64)) - 2.0 * np.sqrt(28)) < 1e-9
        m2env.step(np.full(28, -7.0))
        clip_ok2 = np.allclose(captured["w"], -2.0)
    finally:
        cls.__call__ = orig
    report("T7 直接噪声动作维度/clip 语义", clip_ok and clip_ok2,
           f"w shape (1,4,7), clip→±2.0 exact")


def t7b_reproducibility():
    hashes = []
    for rep in range(2):
        env, m2env, bp, sim, fx = get_stack()
        m2env.reset(ep_seed=79004, rng_sync=EpisodeRNGSync.seed_all_for_episode)
        rng = np.random.default_rng(42)
        hs = []
        for _ in range(5):
            a = rng.uniform(-1, 1, 28)
            obs, r, d, i = m2env.step(a)
            hs.append(hashlib.md5(obs.tobytes()).hexdigest())
        hashes.append("".join(hs))
    report("T7b 同 try_seed 复现", hashes[0] == hashes[1], "2 次运行 obs 轨迹哈希一致" if hashes[0] == hashes[1] else "MISMATCH")


def t8_reward():
    env, m2env, bp, sim, fx = get_stack()
    m2env.reset(ep_seed=79005, rng_sync=EpisodeRNGSync.seed_all_for_episode)
    rng = np.random.default_rng(7)
    pen_sum = 0.0
    for _ in range(100):
        a = rng.uniform(-0.3, 0.3, 28)
        obs, r, d, info = m2env.step(a)
        if not np.isfinite(r):
            report("T8 奖励分项/上界/无 NaN", False, f"non-finite r at chunk")
            return
    el = m2env.ep_log
    pen_sum = el["r_yield_pen_sum"] + el["r_force_pen_sum"]
    bound_ok = pen_sum <= 0.25 + 1e-9
    fields_ok = all(k in el for k in ["r_task_sum", "r_yield_pen_sum", "r_force_pen_sum", "r_total_sum"])
    report("T8 奖励分项/episode 惩罚上界 ≤0.25/无 NaN", bound_ok and fields_ok,
           f"pen_sum={pen_sum:.5f}, fields ok")


def t9_dp_frozen():
    env, m2env, bp, sim, fx = get_stack()
    def dp_hash():
        h = hashlib.sha256()
        for k, v in sorted(bp.base_policy.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    h0 = dp_hash()
    sac = M2SAC(31, 28, device=str(cfg.device), seed=7101)
    p0 = {k: v.clone() for k, v in sac.actor.state_dict().items()}
    buf_obs = torch.randn(256, 31, device=str(cfg.device))
    for _ in range(50):
        batch = (buf_obs, torch.rand(256, 28, device=str(cfg.device)) * 2 - 1,
                 torch.randn(256, 1, device=str(cfg.device)),
                 buf_obs, torch.zeros(256, 1, device=str(cfg.device)))
        sac.update(batch)
    h1 = dp_hash()
    changed = any(not torch.equal(p0[k], sac.actor.state_dict()[k]) for k in p0)
    report("T9 DP 逐位不变 & SAC 参数更新", h0 == h1 and changed,
           f"dp_hash same={h0 == h1}, sac actor changed={changed}")


def t10_episode_protocol():
    env, m2env, bp, sim, fx = get_stack()
    m2env.reset(ep_seed=79006, rng_sync=EpisodeRNGSync.seed_all_for_episode)
    assert m2env._chunk_idx == 0 and np.allclose(m2env._h_prev, 0.0), "reset 未清零"
    # action scaling：Δx=+1 一步的位移 ≈ 0.05 m（OSC output_max 口径，已有 test_action_scaling 佐证）
    e = env
    while hasattr(e, 'env'):
        e = e.env
    rob = e.robots[0]
    p0 = e.sim.data.site_xpos[rob.eef_site_id].copy()
    m2env.step(np.concatenate([[1.0], np.zeros(27)]))
    # 注：step 执行的是 DP 输出动作；此处直接验证底层 action scaling 用既有测试
    r = subprocess.run(["/data/miniconda/envs/dsrl/bin/python", "tests/test_action_scaling.py"],
                       capture_output=True, text=True, cwd="/data/coding/dsrl", timeout=1800)
    scaling_ok = r.returncode == 0 and "PASS" in r.stdout
    # 100 chunk 终止
    m2env.reset(ep_seed=79007, rng_sync=EpisodeRNGSync.seed_all_for_episode)
    done_at = None
    for ci in range(120):
        obs, rr, d, i = m2env.step(np.zeros(28))
        if d:
            done_at = ci + 1
            break
    log_fields = all(k in m2env.ep_log for k in
                     ["ep_seed", "derived_seed", "chunks", "r_task_sum", "success",
                      "oe_fti", "oe_ms_peak", "intervention_steps"])
    report("T10 reset/scaling/100-chunk 终止/日志字段",
           done_at == 100 and scaling_ok and log_fields,
           f"done at chunk {done_at}, scaling test ok={scaling_ok}")


def main():
    t0 = time.time()
    for fn in [t1_bulk_frame, t2_force_sign, t3_admittance_sign, t4_tangential_preservation,
               t5_rng_identity, t6_memory_31d, t7_action_semantics, t7b_reproducibility,
               t8_reward, t9_dp_frozen, t10_episode_protocol]:
        try:
            fn()
        except Exception as ex:
            report(fn.__name__, False, f"EXCEPTION: {ex}")
            traceback.print_exc()
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    summary = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
               "n_pass": n_pass, "n_total": len(RESULTS),
               "all_pass": n_pass == len(RESULTS),
               "results": [{"test": n, "pass": ok, "detail": d} for n, ok, d in RESULTS]}
    out = "/data/coding/dsrl/m2_steer_comply_2026-12-09/test_m2_hard_results.json"
    with open(out, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n{'ALL PASS' if summary['all_pass'] else 'SOME FAILED'} ({n_pass}/{len(RESULTS)}) -> {out}")
    sys.exit(0 if summary["all_pass"] else 1)


if __name__ == "__main__":
    main()
