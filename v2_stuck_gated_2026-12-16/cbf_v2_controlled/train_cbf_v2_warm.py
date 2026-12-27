#!/usr/bin/env python3
"""Controlled-OE-DSRL B1 暖启动 CBF_v2 训练器（从 baseline 240k 加载 actor+critic，内层 oe 力 Huber 惩罚）。

正式模式：
- 强校验 PREREG mtime/代码 sha 自锁（写 b1_meta.json 一次，正式 eval/analyze 也复核）；强校验 b1_penalty_frozen.json 为
  预检通过且 selected_penalty 非空，且其文件 sha256 写入 PREREG 后不可变（由 PREREG 文本内嵌 sha16 校验）。
- 拒绝覆盖已有 formal_train_ps1 / b1_train_done.json（保证 0 正式训练重跑污染；中断须人工移走残目录另走预注册修订）。
- 流程：DSRL.load(baseline ckpt) -> 重置 Adam 优化器与温和常数 LR -> 原生 _sample_action(learning_starts=0) +
  _store_transition 预填回放池 -> critic-only burn-in（actor 与 ent_coef step 显式置空，且断言 actor 权重 0 变化、critic 有变化）
  -> 恢复 step 联合 model.learn(reset_num_timesteps=False) -> 保存最终 ckpt 并落 b1_train_done.json（含 ckpt sha256）。

冒烟模式（--smoke）：只用固定测试惩罚参数与小步数，写入独立 smoke_train_work/ 目录（可重复覆盖冒烟产物），输出冒烟 ckpt 供评测冒烟加载。
"""
import os
import sys
import json
import time
import math
import shutil
import hashlib
import argparse

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch as th
import numpy as np
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)

from env_utils import ObservationWrapperRobomimic, ActionChunkWrapper, make_robomimic_env
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import configure_logger

from cv2_core import (B1_PS, B1_N, B1_R1_SEED0, B1_R1_BLOCK, B1_OFFSET_DX, PRECHECK_CONFIGS,
                      TRAIN_HYPER, model_kind_for_arm)
from oe_penalty_wrapper import OEForcePenaltyWrapper

MANIFEST_1202 = "/data/coding/dsrl/formal_reeval_96w_2026-12-02/manifest.json"
PREREG_PATH = os.path.join(HERE, "PREREG_CBF_V2_B1.md")
PEN_FROZEN_PATH = os.path.join(HERE, "b1_penalty_frozen.json")
META_PATH = os.path.join(HERE, "b1_meta.json")
TRAIN_DONE_PATH = os.path.join(HERE, "b1_train_done.json")
FORMAL_OUTDIR = os.path.join(HERE, "formal_train_ps1")

R = "logs/robomimic-dsrl"
CKPTS_BASE = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}


def sha256_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha16(p):
    return sha256_full(p)[:16]


def run_critic_only_burnin(model, burnin_grad_steps, batch_size):
    """复用 dsrl.train 原生 critic / target_critic / critic_noise / polyak 更新，只把 actor 与 ent_coef 的 .step 临时置空。
    返回前后 actor 是否 0 变化、critic 是否变化（bool 二元组）。finally 中确保恢复原始方法绑定。"""
    actor_before = [p.detach().clone() for p in model.actor.parameters()]
    critic_before = [p.detach().clone() for p in model.critic.parameters()]

    orig_actor_step = model.actor.optimizer.step
    orig_ent_step = model.ent_coef_optimizer.step if model.ent_coef_optimizer is not None else None
    try:
        model.actor.optimizer.step = lambda *a, **k: None
        if model.ent_coef_optimizer is not None:
            model.ent_coef_optimizer.step = lambda *a, **k: None
        for p in model.actor.parameters():
            p.requires_grad_(False)
        model.train(gradient_steps=int(burnin_grad_steps), batch_size=int(batch_size))
    finally:
        model.actor.optimizer.step = orig_actor_step
        if model.ent_coef_optimizer is not None and orig_ent_step is not None:
            model.ent_coef_optimizer.step = orig_ent_step
        for p in model.actor.parameters():
            p.requires_grad_(True)

    actor_after = list(model.actor.parameters())
    critic_after = list(model.critic.parameters())
    actor_unchanged = all(th.equal(a, b.detach()) for a, b in zip(actor_before, actor_after))
    critic_changed = any(not th.equal(a, b.detach()) for a, b in zip(critic_before, critic_after))
    return bool(actor_unchanged), bool(critic_changed)


class ProgressPrinter(BaseCallback):
    def __init__(self, every_vec_steps=250):
        super().__init__(verbose=0)
        self.every_vec_steps = int(every_vec_steps)
        self._last_print = 0

    def _on_training_start(self) -> None:
        self._last_print = int(self.num_timesteps)

    def _on_step(self) -> bool:
        n = self.training_env.num_envs
        steps = self.num_timesteps - self._last_print
        if steps >= self.every_vec_steps * n:
            self._last_print = self.num_timesteps
            print(f"[CV2_LEARN] num_timesteps={self.num_timesteps} "
                  f"progress={self.model._current_progress_remaining:.4f}", flush=True)
        return True


def make_vec_env_fn(pen, n_envs, seed_base, max_ep_steps):
    def make_env():
        env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                                 low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                                 dppo_path=cfg.dppo_path)
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        env = OEForcePenaltyWrapper(env, f_th=pen["F_TH"], delta=pen["DELTA"],
                                    beta=pen["BETA"], pen_cap=pen["PEN_CAP"], log_interval=20000)
        # 内层 env 是旧 4 元组协议，包在 ActionChunkWrapper 内层；注意 ActionChunkWrapper 返回 5 元组给 SB3
        env = ActionChunkWrapper(env, cfg, max_episode_steps=max_ep_steps)
        return env
    vec = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    vec.seed(seed_base)
    return vec


def execute_training(model, env, pen, pen_src_desc, outdir, n_prefill_vec, burnin_grad_steps,
                     n_additional_sb3, actor_lr, critic_lr, batch_size):
    assert isinstance(model, DSRL)
    model.diffusion_policy = model.diffusion_policy  # 显式保留共享冻结底座
    model.learning_starts = 0  # 禁止 _sample_action 落入均匀随机探索分支
    # 修复预审 Blocker 1 / Major 1：DSRL.load 不恢复 _logger，且须清除 ckpt 内的旧 tensorboard_log 防污染历史目录
    model.tensorboard_log = None
    model.set_logger(configure_logger(model.verbose, None, "SAC", reset_num_timesteps=False))
    assert model.logger is not None

    # 1) 重置 Adam 优化器（消除旧收敛动量在新奖励下的二阶矩不匹配）与常数 lr_schedule（供 _update_learning_rate 使用）
    model.actor.optimizer = th.optim.Adam(model.actor.parameters(), lr=float(actor_lr))
    model.critic.optimizer = th.optim.Adam(model.critic.parameters(), lr=float(critic_lr))
    model.critic_noise.optimizer = th.optim.Adam(model.critic_noise.parameters(), lr=float(critic_lr))
    if getattr(model, "log_ent_coef", None) is not None and model.ent_coef_optimizer is not None:
        model.ent_coef_optimizer = th.optim.Adam([model.log_ent_coef], lr=float(critic_lr))
    # 联合阶段常数 lr：用 actor_lr 更新全局 lr_schedule，critic 在 train 内也取同一 lr（保持简单一致、无隐藏回调）
    joint_lr = float(actor_lr)
    model.lr_schedule = lambda _progress: joint_lr
    for p in model.actor.parameters():
        p.requires_grad_(True)

    t0 = time.time()
    # 2) 预填 replay buffer：直接用 model._sample_action(learning_starts=0) 生成去噪动作与 buffer_action，走原生 _store_transition
    model._last_obs = env.reset()
    model._last_episode_starts = np.ones((env.num_envs,), dtype=bool)
    model._last_original_obs = model._last_obs
    prefill_transitions = 0
    for _ in range(int(n_prefill_vec)):
        action, buf_action = model._sample_action(learning_starts=0, action_noise=None, n_envs=env.num_envs)
        new_obs, rewards, dones, infos = env.step(action)
        model.num_timesteps += env.num_envs
        model._store_transition(model.replay_buffer, buf_action, new_obs, rewards, dones, infos)
        prefill_transitions += int(env.num_envs)
    # SB3 ReplayBuffer.size() 返回已写入的 vec 行数（self.pos，每行含 n_envs 个转移），因此按行数 n_prefill_vec 断言
    assert model.replay_buffer.size() == int(n_prefill_vec), (model.replay_buffer.size(), n_prefill_vec)
    assert model._last_obs is not None
    print(f"[CV2_TRAIN] prefill done: rows={model.replay_buffer.size()}, transitions={prefill_transitions}, "
          f"num_timesteps={model.num_timesteps}, wall={time.time()-t0:.1f}s", flush=True)

    # 3) critic-only burn-in（保持 burn-in 阶段 critic 用 critic_lr：临时把 lr_schedule 设为 critic_lr）
    model.lr_schedule = lambda _progress: float(critic_lr)
    actor_unchanged_burn, critic_changed_burn = run_critic_only_burnin(
        model, burnin_grad_steps=burnin_grad_steps, batch_size=batch_size)
    assert actor_unchanged_burn, "critic-only burn-in changed actor weights!"
    assert critic_changed_burn, "critic-only burn-in did not change critic weights!"
    print(f"[CV2_TRAIN] burnin done: grad_steps={burnin_grad_steps}, actor_unchanged={actor_unchanged_burn}, "
          f"critic_changed={critic_changed_burn}, wall={time.time()-t0:.1f}s", flush=True)

    # 4) 联合微调（恢复 actor 更新，常数 joint_lr）
    model.lr_schedule = lambda _progress: joint_lr
    actor_pre_joint = [p.detach().clone() for p in model.actor.parameters()]
    cb = ProgressPrinter(every_vec_steps=250)
    model.learn(total_timesteps=int(n_additional_sb3), callback=cb, reset_num_timesteps=False)
    actor_post_joint = list(model.actor.parameters())
    actor_changed_joint = any(not th.equal(a, b.detach()) for a, b in zip(actor_pre_joint, actor_post_joint))
    assert actor_changed_joint, "joint learn did not update actor weights!"

    ckpt_base = os.path.join(outdir, "checkpoint", "ft_policy_final")
    os.makedirs(os.path.join(outdir, "checkpoint"), exist_ok=True)
    model.save(ckpt_base)
    ckpt_path = ckpt_base + ".zip"
    assert os.path.exists(ckpt_path)
    ckpt_sha = sha256_full(ckpt_path)
    summary = dict(
        created=time.strftime("%F %T"), elapsed_sec=round(time.time() - t0, 2),
        pen_src_desc=pen_src_desc, penalty=pen,
        num_timesteps_end=int(model.num_timesteps), prefill_transitions=int(prefill_transitions),
        burnin_grad_steps=int(burnin_grad_steps), n_additional_sb3=int(n_additional_sb3),
        actor_lr=float(actor_lr), joint_lr=joint_lr, batch_size=int(batch_size),
        actor_unchanged_in_burnin=bool(actor_unchanged_burn),
        critic_changed_in_burnin=bool(critic_changed_burn),
        actor_changed_in_joint_learn=bool(actor_changed_joint),
        ckpt_path=ckpt_path, ckpt_sha256=ckpt_sha, ckpt_sha16=ckpt_sha[:16],
    )
    return ckpt_path, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.use_deterministic_algorithms(True)

    code_shas = {
        "train": sha16(os.path.abspath(__file__)),
        "eval": sha16(os.path.join(HERE, "eval_cbf_v2_b1.py")),
        "analyze": sha16(os.path.join(HERE, "analyze_cbf_v2_b1.py")),
        "core": sha16(os.path.join(HERE, "cv2_core.py")),
        "wrapper": sha16(os.path.join(HERE, "oe_penalty_wrapper.py")),
        "run_sh": sha16(os.path.join(HERE, "run_b1_formal.sh")),
    }
    ps = B1_PS
    assert ps == 1
    base_ckpt = CKPTS_BASE[ps]

    man = json.load(open(MANIFEST_1202))
    cbf_old_info = man["checkpoints"][f"fixed_force_penalty_seed{ps}"]
    cbf_old_path = cbf_old_info["path"] if os.path.isabs(cbf_old_info["path"]) else os.path.join("/data/coding/dsrl", cbf_old_info["path"])
    assert sha256_full(cbf_old_path) == cbf_old_info["sha256"]
    base_dp_sha = sha256_full(cfg.base_policy_path)

    if args.smoke:
        outdir = os.path.join(HERE, "smoke_train_work")
        os.makedirs(outdir, exist_ok=True)
        pen = dict(PRECHECK_CONFIGS[0])
        pen.pop("name", None)
        env = make_vec_env_fn(pen, n_envs=2, seed_base=77701, max_ep_steps=int(cfg.env.max_episode_steps))
        base_policy = load_base_policy(cfg)
        model = DSRL.load(base_ckpt, env=env, device="cuda", custom_objects={"diffusion_policy": base_policy}, tensorboard_log=None)
        model.diffusion_policy = base_policy
        ckpt_path, summary = execute_training(
            model, env, pen, "smoke_fixed_config_A", outdir,
            n_prefill_vec=8, burnin_grad_steps=8, n_additional_sb3=24,
            actor_lr=1e-4, critic_lr=3e-4, batch_size=64)
        # 独立重新加载冒烟 ckpt 验证可用
        reloaded = DSRL.load(ckpt_path, env=None, device="cuda", custom_objects={"diffusion_policy": base_policy}, tensorboard_log=None)
        assert reloaded.diffusion_policy is base_policy
        with th.no_grad():
            obs_t = th.zeros((2, model.observation_space.shape[0]), device="cuda")
            act, _ = reloaded.predict_diffused(obs_t.cpu().numpy(), deterministic=False)
        act_arr = np.asarray(act)
        assert act_arr.shape[0] == 2 and np.all(np.isfinite(act_arr)), act_arr.shape
        summary["reloaded_predict_shape"] = list(act_arr.shape)
        summary["code_shas"] = code_shas
        with open(os.path.join(HERE, "smoke_train_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        env.close()
        print("B1_TRAIN_SMOKE_PASS " + json.dumps(dict(ckpt=ckpt_path, sha16=summary["ckpt_sha16"],
              prefill=summary["prefill_transitions"], reloaded_shape=list(act_arr.shape))), flush=True)
        return

    # ---------------- 正式模式守卫 ----------------
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit("FORMAL REFUSE: CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
    assert os.path.exists(PREREG_PATH), "PREREG_CBF_V2_B1.md missing"
    assert os.path.exists(PEN_FROZEN_PATH), "b1_penalty_frozen.json missing"
    assert not os.path.exists(os.path.join(HERE, "b1_analysis.json")), "b1_analysis.json exists; refuse formal rerun"
    assert not os.path.exists(TRAIN_DONE_PATH), "b1_train_done.json exists; refuse formal retrain"

    pen_frozen = json.load(open(PEN_FROZEN_PATH))
    assert pen_frozen.get("status", "").startswith("PRECHECK_PASS_SELECTED_") and pen_frozen.get("selected_penalty") is not None
    pen = dict(pen_frozen["selected_penalty"])
    pen.pop("name", None)
    pen_src = str(pen_frozen.get("status"))
    pen_file_sha = sha256_full(PEN_FROZEN_PATH)

    # PREREG 内嵌锁定文件 sha16 校验（b1_penalty_frozen.json 与全部 6 个代码/脚本文件 sha16 必须写进 PREREG）
    prereg_text = open(PREREG_PATH, encoding="utf-8").read()
    prereg_mtime = os.path.getmtime(PREREG_PATH)
    locked_sha16_map = dict(code_shas)
    locked_sha16_map["penalty_json_sha16"] = pen_file_sha[:16]
    for k, v in locked_sha16_map.items():
        assert f"`{v}`" in prereg_text, f"PREREG missing sha16 {k}={v}"
    for k, v in pen.items():
        assert f"{k}={v}" in prereg_text, f"PREREG missing exact penalty param {k}={v}"
    for k in ("n_prefill_sb3", "burnin_grad_steps", "n_additional_sb3", "actor_lr", "critic_lr", "batch_size", "n_envs"):
        val = TRAIN_HYPER[k]
        sval = str(int(val)) if isinstance(val, int) else str(val)
        assert f"{k}={sval}" in prereg_text or (k == "actor_lr" and "actor_lr=0.0001" in prereg_text), f"PREREG missing TRAIN_HYPER {k}={sval}"

    if os.path.exists(META_PATH):
        prev = json.load(open(META_PATH))
        assert prev["prereg_mtime_epoch"] == prereg_mtime
        assert prev["locked_sha16_map"] == locked_sha16_map
        assert prev["penalty"] == pen
        assert prev["train_hyper"] == TRAIN_HYPER
    else:
        assert not os.path.exists(FORMAL_OUTDIR) and not os.path.exists(os.path.join(FORMAL_OUTDIR + "_tmp")), "formal outdir already exists; refuse overwrite"
        meta = dict(
            created=time.strftime("%F %T"), prereg_path=PREREG_PATH, prereg_mtime_epoch=prereg_mtime,
            prereg_sha16=sha16(PREREG_PATH), locked_sha16_map=locked_sha16_map,
            penalty=pen, penalty_json_sha256=pen_file_sha, penalty_source=pen_src,
            train_hyper=TRAIN_HYPER, b1_ps=B1_PS, seed0=B1_R1_SEED0, n=B1_N, block=B1_R1_BLOCK,
            offset_dx=B1_OFFSET_DX, arms=["baseline", "CBF_v2_t0", "Route_v2", "CBF_old_t0"],
            base_ckpt_sha256={str(ps): sha256_full(CKPTS_BASE[ps]) for ps in [1, 2, 3, 4, 5]},
            cbf_old_ckpt_sha256={f"fixed_force_penalty_seed{p}": sha256_full(
                (lambda inf: inf["path"] if os.path.isabs(inf["path"]) else os.path.join("/data/coding/dsrl", inf["path"]))(man["checkpoints"][f"fixed_force_penalty_seed{p}"])
            ) for p in [1, 2, 3, 4, 5]},
            base_dp_ckpt_sha256=base_dp_sha,
        )
        tmp_meta = META_PATH + ".tmp"
        with open(tmp_meta, "w") as f:
            json.dump(meta, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_meta, META_PATH)

    outdir_tmp = FORMAL_OUTDIR + "_tmp"
    os.makedirs(outdir_tmp, exist_ok=False)
    n_envs_formal = int(TRAIN_HYPER["n_envs"])
    assert n_envs_formal == 4
    env = make_vec_env_fn(pen, n_envs=n_envs_formal, seed_base=cfg.seed + 100, max_ep_steps=int(cfg.env.max_episode_steps))
    base_policy = load_base_policy(cfg)
    model = DSRL.load(CKPTS_BASE[B1_PS], env=env, device="cuda", custom_objects={"diffusion_policy": base_policy}, tensorboard_log=None)
    model.diffusion_policy = base_policy

    n_envs = int(TRAIN_HYPER["n_envs"])
    n_prefill_sb3 = int(TRAIN_HYPER["n_prefill_sb3"])
    assert n_prefill_sb3 % n_envs == 0
    n_prefill_vec = n_prefill_sb3 // n_envs

    ckpt_tmp, summary = execute_training(
        model, env, pen, pen_src, outdir_tmp,
        n_prefill_vec=n_prefill_vec, burnin_grad_steps=int(TRAIN_HYPER["burnin_grad_steps"]),
        n_additional_sb3=int(TRAIN_HYPER["n_additional_sb3"]),
        actor_lr=float(TRAIN_HYPER["actor_lr"]), critic_lr=float(TRAIN_HYPER["critic_lr"]),
        batch_size=int(TRAIN_HYPER["batch_size"]))
    env.close()

    # 原子转正训练目录与完成标记（避免半写状态被 eval 误读）
    os.rename(outdir_tmp, FORMAL_OUTDIR)
    final_ckpt = os.path.join(FORMAL_OUTDIR, "checkpoint", "ft_policy_final.zip")
    assert os.path.exists(final_ckpt)
    summary["ckpt_path"] = final_ckpt
    summary["ckpt_sha256"] = sha256_full(final_ckpt)
    summary["ckpt_sha16"] = summary["ckpt_sha256"][:16]
    summary["base_dp_ckpt_sha256"] = base_dp_sha
    summary["prereg_mtime_epoch"] = prereg_mtime
    summary["locked_sha16_map"] = locked_sha16_map
    done_tmp = TRAIN_DONE_PATH + ".tmp"
    with open(done_tmp, "w") as f:
        json.dump(summary, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(done_tmp, TRAIN_DONE_PATH)
    print("B1_TRAIN_DONE " + summary["ckpt_sha256"], flush=True)


if __name__ == "__main__":
    main()
