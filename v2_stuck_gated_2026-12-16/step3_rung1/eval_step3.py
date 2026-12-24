#!/usr/bin/env python3
"""Step 3 (v2, 2026-12-18)：验证段四臂对比评估——Rung-1 零训练排斥切换 pilot。

段纪律：79500–79599 开发验证段（100 局），**严禁触碰 81000–81199 封箱段**。
协议与题库采集一致：+10mm 螺母偏移、ACT=4、MAX_CHUNKS=100、ps 1–5 轮转；
跨臂配对：同一 ep_seed 用同一 SALT 经 EpisodeRNGSync 播种 → 初始状态/策略噪声逐位一致。

四臂：
  baseline : DP（DSRL ft policy）裸跑，无导纳无门控 —— 定义 easy/hard 划分；
  adm15    : 标称导纳（f_th=15N），检测器旁观不干预；
  rung1    : adm15 + 门控：锁存后 Rung1RepulsiveLatentSwitcher 球面(r=2)排斥采样 w
             注入底座 DP 的 DDIM 初始噪声（28D=(4,7)），w-RNG 独立 salt v2_rung1_v1；
             熔断后 SpiralMacro 兜底；unlatch 只跑 None（DeepSeek §3.3 建议）；
  spiral   : adm15 + 门控：锁存后 Comply+SpiralMacro 手写螺旋（经典控制强基线）。

统计口径（DeepSeek §3.2）：pilot 方向性快报，ep_seed 配对 bootstrap B=10000
由 analyze_step3.py 完成；100 局对 Δsucc≈+0.06 欠功效，不冒用 M3 run 级 CI。

DeepSeek STEP3_PREREVIEW 修复落实（2026-12-18）：
  Q1.3 宏下压量级 -5e-5→-2.5e-4 + 过载条件化（见 spiral_macro.py docstring）；
  Q1.4 select_latent 移到 chunk 底部 det.update 之后，switcher 与 det 见同一 z 序列；
  Q1.5 dp_intervened_steps / macro_intervened_steps 分开记；
  Q1.6 ps 轮转改为 (ep_seed-seed0)%5，与断点续跑无关；
  Q1.1 记录 breaker_chunk；Q5.1 cuDNN deterministic。

用法：python eval_step3.py --arm rung1 --seed0 79500 --n 100
断点续跑：按 jsonl 已有 ep_seed 去重。原子 append+flush。
"""
import os, sys, warnings, time, math, json, argparse
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch
torch.backends.cudnn.deterministic = True    # Q5.1：与跨进程单测一致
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
                              StuckDetector, Rung1RepulsiveLatentSwitcher, SpiralMacro)

R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
OUTDIR = "v2_stuck_gated_2026-12-16/step3_rung1"
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
DT = 0.05                      # control_freq=20Hz，与 m2_chunk_env 一致
SALT = "v2_dev_eval_v1"        # 验证段专用 salt，四臂共用（配对）
RUNG1_SALT = "v2_rung1_v1"     # w 采样独立流
POLICY_SEEDS = [1, 2, 3, 4, 5]
ARMS = ["baseline", "adm15", "rung1", "spiral"]


def _arm_ctrl(rob):
    """robosuite 1.4.1：取手臂 OSC 控制器（读 ee_ori_mat 供宏姿态伺服）。"""
    if hasattr(rob, "composite_controller"):
        return rob.composite_controller.part_controllers["arm"]
    return rob.controller


def run_episode(env, sim, rob, fx, flt, models, base_policy, arm, ep_seed, ps):
    model = models[ps]
    obs, derived = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
    q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
    obs = env.step(np.zeros(7))[0]
    flt.reset()
    det = StuckDetector()                 # unlatch_drop_z=None（Step 3 只跑 None）
    switcher = Rung1RepulsiveLatentSwitcher() if arm == "rung1" else None
    rng_w = Rung1RepulsiveLatentSwitcher.make_rng(ps, ep_seed, RUNG1_SALT) if arm == "rung1" else None
    macro = SpiralMacro() if arm in ("rung1", "spiral") else None
    macro_active = False
    w_next = None                         # Q1.4：chunk 底部选出，下一 chunk 顶部使用

    succeeded = False
    first_succ_chunk = None
    latch_chunk, latch_tier = None, None
    n_w_switch = 0
    breaker_chunk = None
    oe_fti = 0.0
    contact_steps = 0
    dp_intervened_steps = 0
    macro_intervened_steps = 0
    chunks_log = []
    f_mean_last = None                    # 宏过载条件化用上一 chunk 均力

    for ci in range(MAX_CHUNKS):
        # ---- 生成本 chunk 的 4 步动作 ----
        macro_chunk = macro_active
        if not macro_chunk:
            if arm == "rung1" and det.latched:
                w = w_next                # 锁存后底部必已选出；缺则逻辑错误
                assert w is not None, "rung1 latched but w_next is None"
                w_t = torch.as_tensor(w.reshape(1, ACT, 7), dtype=torch.float32, device="cuda")
                obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :],
                                        dtype=torch.float32, device="cuda")
                a_chunk = np.asarray(base_policy(obs_t, w_t, return_numpy=True)[0])
            else:
                obs_b = obs[None, :] if obs.ndim == 1 else obs
                with torch.no_grad():
                    act, _ = model.predict_diffused(obs_b, deterministic=False)
                a = act[0] if act.ndim == 2 else act
                a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
        # ---- 执行 4 步 ----
        f_sum = 0.0
        p_start = sim.data.site_xpos[rob.eef_site_id].copy()
        for si in range(ACT):
            fr_pre = fx.read()
            if macro_chunk:
                a_raw = macro.next_action(f_mean=f_mean_last,
                                          ee_ori_mat=_arm_ctrl(rob).ee_ori_mat)
                if a_raw is None:                # 宏预算耗尽 → 位姿零指令但保持姿态伺服
                    a_raw = macro.hold_action(ee_ori_mat=_arm_ctrl(rob).ee_ori_mat)
            else:
                a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            if arm == "baseline":
                a_use, finfo = a_raw, {"intervened": False}
            else:
                a_use, finfo = flt.apply(a_raw, fr_pre)
            obs, _r, _d, info_i = env.step(a_use)
            fr_post = fx.read()
            f_sum += float(fr_post["oe_sum_pegenv"])
            oe_fti += float(fr_post["oe_sum_pegenv"]) * DT
            contact_steps += int(float(fr_post["oe_sum_pegenv"]) > 0)
            if bool(finfo.get("intervened", False)):
                if macro_chunk:
                    macro_intervened_steps += 1
                else:
                    dp_intervened_steps += 1
            succeeded = succeeded or bool(info_i.get("is_success", False))
            if succeeded and first_succ_chunk is None:
                first_succ_chunk = ci
        p_end = sim.data.site_xpos[rob.eef_site_id].copy()
        eef_z = float(p_end[2])
        disp_step = float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0
        f_mean = f_sum / ACT
        f_mean_last = f_mean
        # ---- 检测器：rung1/spiral 主动锁存；baseline/adm15 旁观（disp 口径传 3D 位置） ----
        if det.update(ci, p_end, f_mean, succeeded=succeeded) and latch_chunk is None:
            latch_chunk, latch_tier = ci, det.latch_tier
            if arm == "spiral" and not macro_active:
                macro.start(ee_ori_mat=_arm_ctrl(rob).ee_ori_mat)
                macro_active = True
        # ---- Q1.4：锁存后在 chunk 底部选 w（与 det 见同一 eef_z 序列） ----
        if arm == "rung1" and det.latched and not macro_active and not succeeded:
            w_new = switcher.select_latent(eef_z, rng_w)
            if w_new is None:                    # 熔断 → SpiralMacro 兜底
                breaker_chunk = ci
                macro.start(ee_ori_mat=_arm_ctrl(rob).ee_ori_mat)
                macro_active = True
            else:
                if w_next is not None and not np.array_equal(w_new, w_next):
                    n_w_switch += 1
                w_next = w_new
        chunks_log.append([ci, round(eef_z, 6), round(disp_step, 4), round(f_mean, 4),
                           bool(succeeded)])
        if succeeded:
            break
    return dict(ep_seed=int(ep_seed), policy_seed=ps, arm=arm,
                derived_seed=int(derived), salt=SALT,
                outcome="success" if succeeded else "fail",
                first_succ_chunk=first_succ_chunk, n_chunks=len(chunks_log),
                latch_chunk=latch_chunk, latch_tier=latch_tier,
                n_w_switch=n_w_switch,
                n_fails=switcher.n_fails if switcher else None,
                breaker_fired=bool(switcher.exhausted) if switcher else None,
                breaker_chunk=breaker_chunk,
                macro_used=bool(macro_active),
                oe_fti=round(oe_fti, 3), contact_steps=contact_steps,
                dp_intervened_steps=dp_intervened_steps,
                macro_intervened_steps=macro_intervened_steps,
                chunks=chunks_log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed0", type=int, default=79500)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="")   # 冒烟测试用 _smoke，避免污染正式 jsonl
    args = ap.parse_args()

    log_path = os.path.join(OUTDIR, f"step3_{args.arm}{args.tag}.jsonl")
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim = e.sim
    rob = e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)   # 冻结底座 DP（5 个 DSRL ft 共享同一 DP 对象）
    models = {ps: DSRL.load(CKPTS[ps], env=None, device="cuda",
                            custom_objects={"diffusion_policy": base_policy})
              for ps in POLICY_SEEDS}
    flt = NormalAdmittance(f_th=15.0)

    done = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["ep_seed"])
                except Exception:
                    pass
    print(f"arm={args.arm} resume: {len(done)} eps done", flush=True)

    fout = open(log_path, "a")
    for ep_seed in range(args.seed0, args.seed0 + args.n):
        if ep_seed in done:
            continue
        ps = POLICY_SEEDS[(ep_seed - args.seed0) % len(POLICY_SEEDS)]  # Q1.6
        t0 = time.time()
        rec = run_episode(env, sim, rob, fx, flt, models, base_policy, args.arm, ep_seed, ps)
        rec["elapsed_s"] = round(time.time() - t0, 1)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        print(f"[{args.arm} {ep_seed}] ps={ps} {rec['outcome']} chunks={rec['n_chunks']} "
              f"latch={rec['latch_tier']}@{rec['latch_chunk']} w_sw={rec['n_w_switch']} "
              f"macro={rec['macro_used']} ({rec['elapsed_s']}s)", flush=True)
    fout.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
