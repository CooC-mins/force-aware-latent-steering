#!/usr/bin/env python3
"""调试（第 5 轮）：逐字段指纹对比 capture 后 vs restore 后，定位残留状态。

假设：存在某个未被 capture/restore 保存、且 mj_forward 不完全重算的 mjData 字段，
在 REF 续跑 5 chunk 期间被改写，导致 restore 后 forward 的求解结果与 capture 后
相差 ~1e-13（随后被接触混沌放大）。本脚本直接逐字段 diff 找出该字段。

序列严格复刻单测：capture → 指纹A → REF replay 5 chunks → restore → 指纹B → diff。
另做 DP 逐位自检（A/B 两时刻同输入各调一次），排除/坐实策略端非确定性。

用法：DBG_SEED=760009 python debug_field_diff.py
"""
import os, sys, warnings, time, math
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import mujoco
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
from stable_baselines3.dsrl.dsrl import DSRL
from src.steer_comply import (EpisodeRNGSync, EnvForceExtractor, NormalAdmittance,
                              StuckDetector, capture_stuck_snapshot, restore_stuck_snapshot)

R = "logs/robomimic-dsrl"
CKPT1 = f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
NUT_ADR = 9
OFFSET_DX = 0.01
ACT = 4
SEED = int(os.environ.get("DBG_SEED", "760009"))
SALT = "v2_snap_test_v1"

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
lowdim = env.env
e = env
while hasattr(e, 'env'):
    e = e.env
env_rs = lowdim.env
sim = e.sim
rob = e.robots[0]
fx = EnvForceExtractor(sim)
base_policy = load_base_policy(cfg)
model = DSRL.load(CKPT1, env=None, device='cuda', custom_objects={"diffusion_policy": base_policy})
device = next(base_policy.base_policy.parameters()).device
flt = NormalAdmittance(f_th=15.0)
det = StuckDetector()
data = sim.data._data
mdl = sim.model._model


def current_obs():
    raw = env_rs.get_observation()
    return lowdim.get_observation(raw)["state"].flatten()


def fingerprint(tag):
    """采集当前 sim/controller/gripper/admittance/obs 的全字段指纹。"""
    fp = {}
    fp["time"] = np.array([data.time])
    for name in ("qpos", "qvel", "ctrl", "qacc", "qacc_warmstart", "qacc_smooth",
                 "qfrc_constraint", "qfrc_smooth", "qfrc_bias", "qfrc_passive",
                 "qfrc_actuator", "qfrc_applied", "xfrc_applied", "cfrc_ext",
                 "sensordata", "efc_force", "efc_vel", "efc_pos"):
        arr = getattr(data, name, None)
        if arr is not None:
            fp[name] = np.array(arr, dtype=np.float64, copy=True).ravel()
    fp["ncon"] = np.array([int(data.ncon)])
    fp["nefc"] = np.array([int(data.nefc)])
    # 逐接触力（geom 对 + 世界系力 + 位置 + 穿透深度）
    rows = []
    frames = np.asarray(data.contact.frame)
    for i in range(int(data.ncon)):
        c = data.contact[i]
        res = np.zeros(6)
        mujoco.mj_contactForce(mdl, data, i, res)
        rows.append(np.concatenate(([float(c.geom1), float(c.geom2)], res[:6],
                                    np.asarray(c.pos), [float(c.dist)],
                                    np.asarray(frames[i]).ravel())))
    fp["contacts"] = np.concatenate(rows) if rows else np.zeros(1)
    fp["site_eef"] = np.array(data.site_xpos[rob.eef_site_id], copy=True)
    ctrl = rob.controller
    fp["goal_pos"] = np.array(ctrl.goal_pos, dtype=np.float64, copy=True).ravel()
    fp["goal_ori"] = np.array(ctrl.goal_ori, dtype=np.float64, copy=True).ravel()
    fp["grip_current_action"] = np.array(rob.gripper.current_action, dtype=np.float64, copy=True).ravel()
    fp["adm_y_state"] = np.array(flt.y_state, dtype=np.float64, copy=True).ravel()
    fp["obs"] = np.asarray(current_obs(), dtype=np.float64)
    return fp


def diff_fp(A, B):
    keys = sorted(set(A) | set(B))
    bad = []
    for k in keys:
        a, b = A.get(k), B.get(k)
        if a is None or b is None:
            print(f"  {k}: 仅一侧存在 A={a is not None} B={b is not None}")
            bad.append(k)
            continue
        if a.shape != b.shape:
            print(f"  {k}: shape 不同 {a.shape} vs {b.shape}")
            bad.append(k)
            continue
        d = float(np.max(np.abs(a - b))) if a.size else 0.0
        nbits = int(np.sum(np.ascontiguousarray(a).view(np.uint8) !=
                           np.ascontiguousarray(b).view(np.uint8))) if a.dtype == np.float64 else -1
        flag = "  <-- DIFF" if d > 0 else ""
        print(f"  {k:22s} max|d|={d:.3e}  diff_bytes={nbits}{flag}")
        if d > 0:
            bad.append(k)
    return bad


# --- 标称阶段到 stuck ---
obs, derived = EpisodeRNGSync.seed_all_for_episode(env, 1, SEED, SALT)
q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
flt.reset(); det.reset()
succeeded = False
snap = None
for ci in range(100):
    obs_b = obs[None, :]
    with torch.no_grad():
        act, _ = model.predict_diffused(obs_b, deterministic=False)
    a_chunk = act[0].reshape(ACT, -1)
    f_sum = 0.0
    for si in range(ACT):
        fr_pre = fx.read()
        a_use, _ = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
        obs, _r, _d, info_i = env.step(a_use)
        fr_post = fx.read()
        f_sum += float(fr_post["oe_sum_pegenv"])
        succeeded = succeeded or bool(info_i.get('is_success', False))
    eef_z = float(sim.data.site_xpos[rob.eef_site_id][2])
    if det.update(ci, sim.data.site_xpos[rob.eef_site_id], f_sum / ACT, succeeded=succeeded):
        snap = capture_stuck_snapshot(e, sim, rob, flt, dict(chunk_idx=ci), obs_fn=current_obs)
        obs = np.asarray(snap["obs"])
        print(f"latched @ chunk {ci}")
        break
assert snap is not None

rng = np.random.default_rng(20261216)
w_list = []
for _ in range(5):
    z = rng.normal(0.0, 1.0, size=ACT * 7)
    w_list.append(2.0 * z / np.linalg.norm(z))


def dp_call(obs_in, w):
    obs_t = torch.as_tensor(obs_in[None, :], dtype=torch.float32, device=device)
    w_t = torch.as_tensor(w.reshape(1, ACT, 7), dtype=torch.float32, device=device)
    with torch.no_grad():
        return np.asarray(base_policy(obs_t, w_t, return_numpy=True)[0])


print("\n=== 指纹 A（capture 后） ===")
fpA = fingerprint("A")
aA = dp_call(np.asarray(snap["obs"]), w_list[0])

obs_cur = np.asarray(snap["obs"])
for k, w in enumerate(w_list):          # REF replay 5 chunks（与单测一致）
    a_chunk = dp_call(obs_cur, w).reshape(ACT, -1)
    for si in range(ACT):
        fr_pre = fx.read()
        a_use, _f = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
        obs_cur, _r, _d, _i = env.step(a_use)

restore_stuck_snapshot(e, sim, rob, flt, snap)

print("\n=== 指纹 B（restore 后） ===")
fpB = fingerprint("B")
aB = dp_call(np.asarray(snap["obs"]), w_list[0])

print("\n=== 字段 diff（A vs B） ===")
bad = diff_fp(fpA, fpB)
print(f"\nDP 逐位自检 max|aA-aB| = {float(np.max(np.abs(aA - aB))):.3e}")
print(f"\n结论：{'所有字段逐位一致——分叉来自 DP 或时序' if not bad else '残留字段: ' + ', '.join(bad)}")
