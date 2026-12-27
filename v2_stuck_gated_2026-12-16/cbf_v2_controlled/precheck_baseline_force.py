#!/usr/bin/env python3
"""B1 开训前 baseline 接触力标定预检（只在专用训练段种子上跑 baseline，在 PREREG 冻结与任何 CBF_v2 训练之前执行）。

0mm 标称环境跑 ps=1 baseline 48 局（专用训练段种子 760100–760147），逐 env step 记录 oe_sum_pegenv 与内层任务奖励，
随后纯离线对 cv2_core.PRECHECK_CONFIGS 的 A/B 候选做确定性筛选，产出 b1_penalty_frozen.json（append-only，拒绝覆盖）。
若 A/B 均不满足预注册预检区间，输出 selected_penalty=None 并退出码 2（后续正式训练流水线拒绝启动）。
"""
import os
import sys
import json
import time
import hashlib

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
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
import math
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

from cv2_core import (ACT, DT, MAX_CHUNKS, SALT, NUT_ADR, PRECHECK_SEED0, PRECHECK_N,
                      PRECHECK_CONFIGS, PRECHECK_BANDS, assert_precheck_seed, select_penalty_config)

CKPT_BASE_1 = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"


def main():
    torch.use_deterministic_algorithms(True)
    traces_path = os.path.join(HERE, "precheck_traces.json")
    frozen_path = os.path.join(HERE, "b1_penalty_frozen.json")
    if os.path.exists(traces_path) or os.path.exists(frozen_path):
        raise SystemExit("REFUSE overwrite precheck outputs (append-only calibration artifacts)")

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
    model = DSRL.load(CKPT_BASE_1, env=None, device="cuda", custom_objects={"diffusion_policy": base_policy})
    assert model.diffusion_policy is base_policy

    ps = 1  # 与 B1 pilot 所训模型种子一致
    traces = []
    for i in range(PRECHECK_N):
        ep_seed = PRECHECK_SEED0 + i
        assert_precheck_seed(ep_seed)
        obs, _ = EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)
        # 0mm 标称：不加 qpos 偏移；流程与正式初始化一致（sim.forward + 零动作步）
        sim.forward()
        obs = env.step(np.zeros(7))[0]

        fs, rs = [], []
        succeeded = False
        t0 = time.time()
        for ci in range(MAX_CHUNKS):
            obs_b = obs[None, :] if np.ndim(obs) == 1 else obs
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            a = act[0] if act.ndim == 2 else act
            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
            for si in range(ACT):
                a_raw = np.asarray(a_chunk[si], dtype=np.float64)
                obs, r_i, _d, info_i = env.step(a_raw)
                f_step = float(fx.read()["oe_sum_pegenv"])
                assert np.isfinite(f_step) and np.isfinite(r_i)
                fs.append(round(f_step, 6))
                rs.append(round(float(r_i), 6))
                if bool(info_i.get("is_success", False)):
                    succeeded = True
        traces.append(dict(ep_seed=ep_seed, f=fs, r_task=rs, success=bool(succeeded)))
        print(f"[PRECHECK {i+1}/{PRECHECK_N}] seed={ep_seed} succ={int(succeeded)} "
              f"f_mean={np.mean(fs):.3f} f_max={max(fs):.2f} task_r_sum={sum(rs):.1f} "
              f"wall={time.time()-t0:.1f}s", flush=True)

    selected, stats = select_penalty_config(traces, PRECHECK_CONFIGS, PRECHECK_BANDS)
    trace_bytes = json.dumps(traces).encode("utf-8")
    with open(traces_path, "wb") as f:
        f.write(trace_bytes)
        f.flush()
        os.fsync(f.fileno())

    out = dict(
        created=time.strftime("%F %T"),
        caliber="per-env-step EnvForceExtractor oe_sum_pegenv on 0mm baseline ps=1, nonstop 400 steps; r_task from ObservationWrapperRobomimic",
        seed_segment=f"{PRECHECK_SEED0}-{PRECHECK_SEED0 + PRECHECK_N - 1} (dedicated training-segment baseline calibration, NOT formal validation, 0 dev/sealed)",
        candidate_configs=PRECHECK_CONFIGS, selection_stats=stats,
        trace_file="precheck_traces.json", trace_sha256=hashlib.sha256(trace_bytes).hexdigest(),
        selected_penalty=selected,
        status=("PRECHECK_PASS_SELECTED_" + selected["name"]) if selected is not None else "PRECHECK_NO_PASS",
    )
    with open(frozen_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())

    print(json.dumps(dict(status=out["status"], selected=selected), ensure_ascii=False), flush=True)
    print("B1_PRECHECK_DONE", flush=True)
    if selected is None:
        sys.exit(2)


if __name__ == "__main__":
    main()
