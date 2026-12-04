"""Steering M0 最小闭环（禁止正式训练，仅实现 + 冒烟规模）。

闭环内容：
1. rollout：冻结 DSRL（SAC actor 输出噪声）+ SteeringNoiseWrapper（噪声 + Δ）收集 episodes，
   用 ForceReader（obj×peg 口径）记录 per-chunk 成本标签与 episode 级冻结指标；
2. cost critic 回归：C(obs, noise) → per-chunk 实测成本（chunk 内 4 个底层步 oe_ms 的 max）；
3. steering 更新：loss = λ·C(obs, ε+Δ) − Q_task(obs, ε+Δ)（Q_task = checkpoint 里冻结的
   critic_noise 双 Q min；Δ 经 trust-region projection）；只更新 steering 参数；
4. λ 对偶上升：以实测成本均值 vs target 更新；
5. 日志：native success、oe_ms_peak、oe_fti、cost critic loss、λ、residual norm、
   trust-region 截断率/饱和率——全部落 jsonl（不含 wall-clock，保证重复运行逐位可复现）。

红线：Δ 只作用于 DDIM 初始噪声；env.step 语义与执行动作生成路径不变（非 action filter）；
力指标仅用 obj×peg（oe）口径。

附注（2026-12-04 v4a 规则写死处）：正式 pilot 序列的缓冲/训练规则以 steering/pilot_v4a_run.py
为准——缓冲 cap 800 episodes recency FIFO；critic 固定步数 minibatch（步数不随缓冲增长）；
固定验证集（warmup+iter1 episode 池 20%，冻结终身，chunks 不跨 train/val）；
seeds 三段不相交（eval 60000 / warmup 61000 / train 62000+）。本文件保持 M0 最小闭环不变。
"""
import json
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from gate1_filters import ForceReader
from steering.residual import ResidualSteering
from steering.wrapper import SteeringNoiseWrapper
from steering.cost_critic import CostCritic, AdaptiveLagrangian

DT = 0.05  # 与正式重评口径一致（sum_norms × 0.05s = FTI）


@dataclass
class M0Config:
    episodes: int = 3
    seeds: list = field(default_factory=lambda: [50000, 50001, 50002])
    torch_seed: int = 0
    device: str = "cuda:0"
    # steering
    trust_region: float = 0.5
    steering_mode: str = "mlp"
    steering_hidden: int = 128
    steering_lr: float = 3e-4
    # cost critic
    critic_hidden: int = 256
    critic_lr: float = 3e-4
    # Lagrangian
    lam_init: float = 1.0
    lam_lr: float = 0.01
    cost_target: float = 5.0
    # 更新步数（冒烟规模）
    n_critic_updates: int = 20
    n_steering_updates: int = 20
    out_jsonl: str = "logs/steering_m0_smoke.jsonl"


def freeze_module(module):
    for p in module.parameters():
        p.requires_grad_(False)


def build_stack(hydra_cfg, ckpt_path, m0cfg):
    """构建 env + 冻结 DSRL + steering wrapper。返回 dict 句柄。"""
    from env_utils import ObservationWrapperRobomimic, make_robomimic_env
    from stable_baselines3 import DSRL
    from utils import load_base_policy

    env = make_robomimic_env(env=hydra_cfg.env_name, normalization_path=hydra_cfg.normalization_path,
                             low_dim_keys=hydra_cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=hydra_cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=hydra_cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    reader = ForceReader(sim)
    rob = e.robots[0]

    base_policy = load_base_policy(hydra_cfg)
    steering = ResidualSteering(obs_dim=hydra_cfg.obs_dim,
                                noise_dim=hydra_cfg.act_steps * hydra_cfg.action_dim,
                                hidden=m0cfg.steering_hidden,
                                trust_region=m0cfg.trust_region,
                                mode=m0cfg.steering_mode).to(m0cfg.device)
    wrapper = SteeringNoiseWrapper(base_policy, steering,
                                   act_steps=hydra_cfg.act_steps, action_dim=hydra_cfg.action_dim)
    model = DSRL.load(ckpt_path, env=None, device=m0cfg.device,
                      custom_objects={"diffusion_policy": wrapper})
    model.diffusion_policy = wrapper
    # 冻结 SAC 侧全部网络（actor/critic/critic_target/critic_noise）——只学 steering + cost critic
    freeze_module(model.policy.actor)
    freeze_module(model.policy.critic)
    freeze_module(model.critic)
    freeze_module(model.critic_target)
    freeze_module(model.critic_noise)
    cost_critic = CostCritic(obs_dim=hydra_cfg.obs_dim,
                             noise_dim=hydra_cfg.act_steps * hydra_cfg.action_dim,
                             hidden=m0cfg.critic_hidden).to(m0cfg.device)
    return {"env": env, "sim": sim, "reader": reader, "rob": rob, "model": model,
            "wrapper": wrapper, "steering": steering, "cost_critic": cost_critic,
            "hydra_cfg": hydra_cfg}


def rollout_episode(stack, m0cfg, ep_seed):
    """单 episode rollout。返回 episode 记录 + per-chunk 训练缓冲。"""
    env, reader = stack["env"], stack["reader"]
    model, wrapper = stack["model"], stack["wrapper"]
    hcfg = stack["hydra_cfg"]
    MAX_CHUNKS = int(hcfg.env.max_episode_steps / hcfg.act_steps)
    ACT = int(hcfg.act_steps)

    ret = env.reset(seed=ep_seed)
    obs = ret[0] if isinstance(ret, tuple) else ret
    obs_b = obs[None, :] if obs.ndim == 1 else obs

    chunks = []          # per-chunk: obs, base_noise(28), delta(28), cost_label, oe_ms_max, oe_sum_sum
    oe_ms_ep, oe_sum_ep = 0.0, 0.0
    contact_steps = 0
    native = False
    first_succ_step = None
    gidx = 0
    for _ in range(MAX_CHUNKS):
        act, _ = model.predict_diffused(obs_b, deterministic=False)
        a_chunk = act[0].reshape(ACT, -1)
        base_noise = wrapper.last_base_noise.reshape(-1).cpu().numpy().copy()
        delta = wrapper.last_delta.reshape(-1).cpu().numpy().copy()
        obs_flat = wrapper.last_obs.reshape(-1).cpu().numpy().copy()
        c_oe_ms, c_oe_sum = 0.0, 0.0
        for si in range(ACT):
            ret = env.step(np.asarray(a_chunk[si], dtype=np.float64))
            obs, _, _, info_i = ret[0], ret[1], ret[2], ret[3]
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            fr = reader.read()
            c_oe_ms = max(c_oe_ms, fr["oe_ms"])
            c_oe_sum += fr["oe_sum"]
            oe_ms_ep = max(oe_ms_ep, fr["oe_ms"])
            oe_sum_ep += fr["oe_sum"]
            if fr["oe_sum"] > 0:
                contact_steps += 1
            if bool(info_i.get('is_success', False)):
                native = True
                if first_succ_step is None:
                    first_succ_step = gidx
            gidx += 1
        chunks.append({"obs": obs_flat, "base_noise": base_noise, "delta": delta,
                       "cost_label": c_oe_ms, "oe_sum_sum": c_oe_sum})
    ep_rec = {
        "type": "episode",
        "ep_seed": int(ep_seed),
        "success_native": int(native),
        "first_success_env_step": first_succ_step,
        "contact_steps_oe": contact_steps,
        "oe_ms_peak": round(oe_ms_ep, 4),
        "oe_fti": round(oe_sum_ep * DT, 4),
        "chunks": len(chunks),
        "residual_norm_pre_mean": round(stack["steering"].last_stats.get("norm_pre_mean", 0.0), 6),
        "residual_trunc_rate_cum": round(stack["steering"].cumulative_stats()["trunc_rate"], 6),
        "residual_sat_rate_cum": round(stack["steering"].cumulative_stats()["sat_rate"], 6),
    }
    return ep_rec, chunks


def update_phase(stack, m0cfg, chunks, lam):
    """cost critic 回归 + steering Lagrangian 更新。返回 update 日志列表。"""
    steering, cost_critic = stack["steering"], stack["cost_critic"]
    model, device = stack["model"], m0cfg.device
    critic_noise = model.critic_noise  # 冻结的任务侧 Q（noise space 双 Q）

    obs = torch.tensor(np.stack([c["obs"] for c in chunks]), dtype=torch.float32, device=device)
    base_noise = torch.tensor(np.stack([c["base_noise"] for c in chunks]), dtype=torch.float32, device=device)
    labels = torch.tensor(np.array([c["cost_label"] for c in chunks], dtype=np.float32), device=device)

    opt_c = torch.optim.Adam(cost_critic.parameters(), lr=m0cfg.critic_lr)
    opt_s = torch.optim.Adam(steering.parameters(), lr=m0cfg.steering_lr)
    logs = []
    for _ in range(m0cfg.n_critic_updates):
        pred = cost_critic(obs, base_noise)
        loss_c = torch.nn.functional.mse_loss(pred, labels)
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()
    logs.append({"type": "update", "phase": "cost_critic", "n_updates": m0cfg.n_critic_updates,
                 "loss": float(loss_c.detach().cpu())})
    for _ in range(m0cfg.n_steering_updates):
        delta = steering(obs)                                  # (B, 28)，含 trust-region projection
        steered = base_noise + delta
        cost_pred = cost_critic(obs, steered)
        # 注意：不能包 torch.no_grad()——q_task 的梯度需经 steered 回流到 Δ
        # （critic 参数已冻结 requires_grad_(False)，图只对输入可微）
        q_pair = critic_noise(obs, steered)
        q_task = torch.min(torch.stack(list(q_pair), dim=0), dim=0).values.squeeze(-1)
        loss_s = (lam.value * cost_pred - q_task).mean()
        opt_s.zero_grad()
        loss_s.backward()
        opt_s.step()
    realized_mean = float(labels.mean().cpu())
    lam.update(realized_mean)
    logs.append({"type": "update", "phase": "steering", "n_updates": m0cfg.n_steering_updates,
                 "loss": float(loss_s.detach().cpu()), "lambda": lam.value,
                 "realized_cost_mean": realized_mean,
                 "residual": steering.last_stats, "cumulative": steering.cumulative_stats()})
    return logs


def run_m0(hydra_cfg, ckpt_path, m0cfg, verbose=True):
    """冒烟主流程。返回全部日志记录列表（dict），并写 out_jsonl。"""
    torch.manual_seed(m0cfg.torch_seed)
    np.random.seed(m0cfg.torch_seed)
    stack = build_stack(hydra_cfg, ckpt_path, m0cfg)
    records = [{"type": "run_header",
                "episodes": m0cfg.episodes, "seeds": list(m0cfg.seeds),
                "torch_seed": m0cfg.torch_seed, "device": m0cfg.device,
                "trust_region": m0cfg.trust_region, "steering_mode": m0cfg.steering_mode,
                "cost_target": m0cfg.cost_target, "lam_init": m0cfg.lam_init, "lam_lr": m0cfg.lam_lr,
                "cost_agg": "chunk_oe_ms_max (obj×peg 口径)",
                "ckpt": ckpt_path}]
    lam = AdaptiveLagrangian(init=m0cfg.lam_init, lr=m0cfg.lam_lr, target=m0cfg.cost_target)
    t0 = time.time()
    all_chunks = []
    seeds = list(m0cfg.seeds)[: m0cfg.episodes]
    for ep_seed in seeds:
        ep_rec, chunks = rollout_episode(stack, m0cfg, ep_seed)
        records.append(ep_rec)
        all_chunks.extend(chunks)
        if verbose:
            print(f"[m0] ep seed={ep_seed} success={ep_rec['success_native']} "
                  f"oe_ms_peak={ep_rec['oe_ms_peak']} oe_fti={ep_rec['oe_fti']}", flush=True)
    records.extend(update_phase(stack, m0cfg, all_chunks, lam))
    wall = time.time() - t0
    if verbose:
        print(f"[m0] done {len(seeds)} eps, rollout wall={wall:.1f}s "
              f"({wall/len(seeds):.1f}s/ep)", flush=True)
    with open(m0cfg.out_jsonl, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stack["env"].close()
    return records, wall
