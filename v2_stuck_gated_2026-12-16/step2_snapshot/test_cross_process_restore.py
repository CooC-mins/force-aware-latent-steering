#!/usr/bin/env python3
"""跨进程 restore 等价性单测（v2，2026-12-18）——Step 4 开训硬门槛。

动机（DeepSeek 审查阻断级 ②③）：test_snapshot_equivalence.py 只覆盖同进程
capture→restore。Step 4 是全新进程从 pkl 恢复后接 PPO。本单测实证跨进程等价：

  --mode dump   （进程 A）标称策略跑到 stuck → capture → REF 重放 5 个固定 w chunk
                记录 (eef_pos, f_ctl_norm) 序列 + 27 字段指纹 → 落盘 pkl
  --mode verify （进程 B，全新解释器）加载 pkl → 新建 env（不 reset、不 seed！）
                → restore → 冷态指纹 diff + 重放同 w 对比

判据：每 seed 重放序列 max|err| < 1e-6 且 27 字段指纹全 bit-identical。
用法：
  python test_cross_process_restore.py --mode dump   --seeds 760002 760007 760016
  python test_cross_process_restore.py --mode verify --seeds 760002 760007 760016
"""
import os, sys, warnings, time, math, pickle, argparse
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import mujoco
import torch

# 跨进程逐位可比性：固定 cuDNN 算法选择（默认启发式在不同进程可能选不同卷积算法，
# float32 舍入差 ~1e-7，接触分岔处会被混沌放大）。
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
                              StuckDetector, capture_stuck_snapshot, restore_stuck_snapshot)

R = "logs/robomimic-dsrl"
CKPT1 = f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
OUT = "v2_stuck_gated_2026-12-16/step2_snapshot"
REF_PKL = os.path.join(OUT, "cross_process_ref.pkl")
NUT_ADR = 9
OFFSET_DX = 0.01
ACT = 4
N_REPLAY = 5
TOL = 1e-6
SALT = "v2_snap_test_v1"
W_RNG_SEED = 20261216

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
data = sim.data._data
mdl = sim.model._model
fx = EnvForceExtractor(sim)
flt = NormalAdmittance(f_th=15.0)
base_policy = load_base_policy(cfg)
device = next(base_policy.base_policy.parameters()).device


def current_obs():
    raw = env_rs.get_observation()
    return lowdim.get_observation(raw)["state"].flatten()


def fingerprint():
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


def replay(w_list, obs, record_detail=False, rc_log=None):
    eef_seq, f_seq = [], []
    detail = []
    for w in w_list:
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
        w_t = torch.as_tensor(w.reshape(1, ACT, 7), dtype=torch.float32, device=device)
        with torch.no_grad():
            act = base_policy(obs_t, w_t, return_numpy=True)
        a_chunk = np.asarray(act[0]).reshape(ACT, -1)
        for si in range(ACT):
            fr_pre = fx.read()
            a_use, _f = flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
            obs, _r, _d, _i = env.step(a_use)
            fr_post = fx.read()
            eef_seq.append(sim.data.site_xpos[rob.eef_site_id].copy())
            f_seq.append(float(fr_post["f_ctl_norm"]))
            if record_detail:
                detail.append(dict(a_use=a_use.copy(), obs=obs.copy(),
                                   qpos=sim.data.qpos.copy(),
                                   qvel=sim.data.qvel.copy(),
                                   ctrl=sim.data.ctrl.copy(),
                                   fr_pre=float(fr_pre["f_ctl_norm"])))
    return (np.asarray(eef_seq), np.asarray(f_seq), detail) if record_detail \
        else (np.asarray(eef_seq), np.asarray(f_seq))


def wrap_run_controller(rc_log):
    """挂勾 run_controller：记录每次调用的 goal/ee/interpolator/torques（冷热进程对比用）。"""
    c = rob.controller
    if not hasattr(c, "_orig_rc"):
        c._orig_rc = c.run_controller
    orig = c._orig_rc
    def wrapped():
        t = orig()
        rc_log.append(dict(goal_pos=np.array(c.goal_pos, copy=True),
                           goal_ori=np.array(c.goal_ori, copy=True),
                           ee_pos=np.array(c.ee_pos, copy=True),
                           initial_joint=np.array(c.initial_joint, copy=True),
                           interp_pos=c.interpolator_pos is not None,
                           torques=np.array(t, copy=True)))
        return t
    c.run_controller = wrapped


def unwrap_run_controller():
    c = rob.controller
    if hasattr(c, "_orig_rc"):
        c.run_controller = c._orig_rc


def make_w_list():
    rng = np.random.default_rng(W_RNG_SEED)
    wl = []
    for _ in range(N_REPLAY):
        z = rng.normal(0.0, 1.0, size=ACT * 7)
        wl.append(2.0 * z / np.linalg.norm(z))
    return wl


def mode_dump(seeds):
    model = DSRL.load(CKPT1, env=None, device='cuda',
                      custom_objects={"diffusion_policy": base_policy})
    det = StuckDetector()
    records = {}
    for ep_seed in seeds:
        obs, derived = EpisodeRNGSync.seed_all_for_episode(env, 1, ep_seed, SALT)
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
                break
        assert snap is not None, f"seed {ep_seed} 未触发 stuck"
        w_list = make_w_list()
        fpA = fingerprint()
        # 记录 DP 首 chunk 动作：verify 侧据此区分「策略端跨进程不确定」vs「物理端分叉」
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
        w_t = torch.as_tensor(w_list[0].reshape(1, ACT, 7), dtype=torch.float32, device=device)
        with torch.no_grad():
            a0 = np.asarray(base_policy(obs_t, w_t, return_numpy=True)[0]).copy()
        rc_log = []
        wrap_run_controller(rc_log)
        eef_ref, f_ref, detail_ref = replay(w_list, obs, record_detail=True)
        unwrap_run_controller()
        records[ep_seed] = dict(snap=snap, w_list=w_list, fp=fpA, a0=a0, rc_log=rc_log,
                                eef_ref=eef_ref, f_ref=f_ref, detail_ref=detail_ref,
                                latch_chunk=ci, latch_tier=det.latch_tier)
        print(f"[dump] seed {ep_seed} latch@{ci}({det.latch_tier}) REF 已记录", flush=True)
    with open(REF_PKL, "wb") as f:
        pickle.dump(records, f, protocol=4)
    print(f"[dump] -> {REF_PKL}（{len(records)} seeds）", flush=True)


def mode_verify(seeds):
    # 关键：进程 B 不做 env.reset / EpisodeRNGSync / 任何 seed 设定——
    # 直接 restore，检验快照能否覆盖刚构造的冷 env 状态。
    with open(REF_PKL, "rb") as f:
        records = pickle.load(f)
    all_ok = True
    for ep_seed in seeds:
        rec = records[ep_seed]
        snap = rec["snap"]
        obs2 = restore_stuck_snapshot(e, sim, rob, flt, snap)
        assert obs2 is not None
        fpB = fingerprint()
        # DP 首 chunk 动作跨进程对比
        obs_t = torch.as_tensor(np.asarray(obs2)[None, :], dtype=torch.float32, device=device)
        w_t = torch.as_tensor(rec["w_list"][0].reshape(1, ACT, 7), dtype=torch.float32, device=device)
        with torch.no_grad():
            a0B = np.asarray(base_policy(obs_t, w_t, return_numpy=True)[0])
        d_a0 = float(np.max(np.abs(a0B - rec["a0"])))
        bad = []
        for k in rec["fp"]:
            a, b = rec["fp"][k], fpB[k]
            if a.shape != b.shape:
                bad.append(f"{k}:shape{a.shape}!={b.shape}")
                continue
            d = float(np.max(np.abs(a - b))) if a.size else 0.0
            if d > 0:
                bad.append(f"{k}:{d:.2e}")
        rc_log_b = []
        wrap_run_controller(rc_log_b)
        eef_out, f_out, detail_out = replay(rec["w_list"], np.asarray(obs2), record_detail=True)
        # run_controller 钩子对比（前 3 次调用）
        for j, (ra, rb) in enumerate(zip(rec["rc_log"][:3], rc_log_b[:3])):
            print(f"  rc[{j}]: d_goal_pos={np.max(np.abs(ra['goal_pos']-rb['goal_pos'])):.2e} "
                  f"d_goal_ori={np.max(np.abs(ra['goal_ori']-rb['goal_ori'])):.2e} "
                  f"d_ee_pos={np.max(np.abs(ra['ee_pos']-rb['ee_pos'])):.2e} "
                  f"d_init_joint={np.max(np.abs(ra['initial_joint']-rb['initial_joint'])):.2e} "
                  f"interp(A/B)={ra['interp_pos']}/{rb['interp_pos']} "
                  f"d_torque={np.max(np.abs(ra['torques']-rb['torques'])):.2e}", flush=True)
        err_eef = float(np.max(np.abs(eef_out - rec["eef_ref"])))
        err_f = float(np.max(np.abs(f_out - rec["f_ref"])))
        # 逐步分叉定位：前 8 步
        print(f"  [verify] seed {ep_seed} 逐步 diff（REF vs RST）:")
        for si, (dr, do) in enumerate(zip(rec["detail_ref"][:8], detail_out[:8])):
            d_a = float(np.max(np.abs(do["a_use"] - dr["a_use"])))
            d_o = float(np.max(np.abs(do["obs"] - dr["obs"])))
            dq = do["qpos"] - dr["qpos"]
            d_q = float(np.max(np.abs(dq)))
            # 分段：arm(0:7) gripper(7:9) nut_pos(9:12) nut_quat(12:16)
            seg = [float(np.max(np.abs(dq[a:b]))) for a, b in ((0, 7), (7, 9), (9, 12), (12, 16))]
            d_c = float(np.max(np.abs(do["ctrl"] - dr["ctrl"])))
            d_fp = abs(do["fr_pre"] - dr["fr_pre"])
            print(f"    step{si}: d_a_use={d_a:.2e} d_obs={d_o:.2e} d_ctrl={d_c:.2e} "
                  f"d_qpos={d_q:.2e} [arm={seg[0]:.1e} grip={seg[1]:.1e} nutp={seg[2]:.1e} nutq={seg[3]:.1e}] "
                  f"d_frpre={d_fp:.2e}", flush=True)
            d_obs_vec = np.abs(do["obs"] - dr["obs"])
            top = np.argsort(d_obs_vec)[::-1][:4]
            print(f"      obs top-idx: {[(int(i), float(dr['obs'][i]), float(do['obs'][i])) for i in top]}",
                  flush=True)
        ok = (err_eef < TOL) and (err_f < TOL) and not bad
        all_ok = all_ok and ok
        print(f"[verify] seed {ep_seed} (latch@{rec['latch_chunk']} {rec['latch_tier']}) "
              f"err_eef={err_eef:.3e} err_f={err_f:.3e} d_a0_dp={d_a0:.3e} fp_diff={bad if bad else 'none'} "
              f"-> {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"\nVERDICT: {'PASS' if all_ok else 'FAIL'}（跨进程 restore，{len(seeds)} seeds）", flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dump", "verify"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[760002, 760007, 760016])
    args = ap.parse_args()
    if args.mode == "dump":
        mode_dump(args.seeds)
    else:
        mode_verify(args.seeds)
