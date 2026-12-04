#!/usr/bin/env python3
"""Steering M0.5 critic/cost-target 校准（禁止参数训练）。

条件：+10mm 偏移、baseline seed1 ckpt（与 Gate 1 对齐）。扰动档 r ∈ {0, 0.25, 0.5}：
每 chunk 在 DDIM 初始噪声上注入确定性随机方向、范数恒为 r 的 Δ（无训练、无学习）。
配对设计：三档共用同一批 ep seeds（默认 60000~60049，50 eps/档，共 150 eps ≤ 上限）。

记录（每 chunk）：冻结 Q 预测（ckpt critic_noise 双 Q min）、成本标签（chunk 内 4 底层步
oe_ms max，obj×peg 口径）、oe_sum_sum；（每 episode）：success_native、oe_ms_peak、oe_fti、
越限步（chunk label > {1,2,5,10}N）、residual norm、trust-region 截断率。

不更新 steering/cost critic/λ/任何模型参数。产物：steering_m0_5_2026-12-04/{calib_episodes.jsonl, calib_chunks.csv}
"""
import os, sys, json, csv, time, math, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch
import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)

from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from stable_baselines3 import DSRL
from utils import load_base_policy
from gate1_filters import ForceReader

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
OUTDIR = "steering_m0_5_2026-12-04"
DX = 0.01          # +10mm 偏移（与 Gate 1 同口径）
NUT_ADR = 9
TIERS = [0.0, 0.25, 0.5]
SEEDS = [60000 + i for i in range(50)]
DT = 0.05
OVER_T = [1.0, 2.0, 5.0, 10.0]
TRUST_REGION = 0.5   # Δ 范数上限恒 ≤ r ≤ trust_region，预期截断率=0（记录验证）


class PerturbNoiseWrapper:
    """在 DDIM 初始噪声上加确定性随机方向、范数恒为 r 的扰动 Δ（校准专用，无学习）。"""

    def __init__(self, base_policy_wrapper, r, act_steps=4, action_dim=7, device="cuda:0"):
        self.base_policy = base_policy_wrapper.base_policy
        self.r = float(r)
        self.act_steps, self.action_dim = int(act_steps), int(action_dim)
        self.device = device
        for p in self.base_policy.parameters():
            p.requires_grad_(False)
        self.base_policy.eval()
        self.ep_seed = 0
        self.call_idx = 0
        self.last_obs = None
        self.last_steered = None
        self.last_delta = None
        self.n_trunc = 0
        self.n_calls = 0

    def _delta(self, B):
        g = torch.Generator(device="cpu")
        g.manual_seed((int(self.ep_seed) * 100003 + self.call_idx * 7919) % 2**63)
        u = torch.randn((B, self.act_steps * self.action_dim), generator=g)
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        d = (self.r * u).reshape(B, self.act_steps, self.action_dim)
        return d.to(self.device, dtype=torch.float32)

    def __call__(self, obs, initial_noise, return_numpy=True):
        with torch.no_grad():
            delta = self._delta(initial_noise.shape[0])
            noise = initial_noise + delta
            nrm = float(delta.norm())
            self.n_calls += 1
            self.n_trunc += int(nrm > TRUST_REGION)
            cond = {"state": obs, "noise_action": noise}
            samples = self.base_policy(cond=cond, deterministic=True)
            out = samples.trajectories.detach()
            self.last_obs = obs.detach()
            self.last_steered = noise.detach()
            self.last_delta = delta.detach()
            self.call_idx += 1
        if return_numpy:
            return out.cpu().numpy()
        return out


def run_episode(stack, wrapper, ep_seed, hcfg):
    env, reader, sim, model = stack["env"], stack["reader"], stack["sim"], stack["model"]
    MAX_CHUNKS = int(hcfg.env.max_episode_steps / hcfg.act_steps)
    ACT = int(hcfg.act_steps)
    ret = env.reset(seed=ep_seed)
    obs = ret[0] if isinstance(ret, tuple) else ret
    q = sim.data.qpos.copy()
    q[NUT_ADR] += DX
    sim.data.qpos[:] = q
    sim.forward()
    obs = env.step(np.zeros(7))[0]   # 与 Gate 1 相同的偏移同步协议
    obs_b = obs[None, :] if obs.ndim == 1 else obs
    wrapper.ep_seed = ep_seed
    wrapper.call_idx = 0

    chunks = []
    oe_ms_ep, oe_sum_ep = 0.0, 0.0
    contact_steps = 0
    native = False
    first_succ_step = None
    gidx = 0
    for ci in range(MAX_CHUNKS):
        act, _ = model.predict_diffused(obs_b, deterministic=False)
        a_chunk = act[0].reshape(ACT, -1)
        with torch.no_grad():
            q_pair = model.critic_noise(wrapper.last_obs, wrapper.last_steered.reshape(1, -1))
            q_frozen = float(torch.min(torch.stack(list(q_pair), dim=0), dim=0).values.squeeze())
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
        chunks.append({"chunk_idx": ci, "q_frozen": q_frozen, "cost_label": c_oe_ms,
                       "oe_sum_sum": c_oe_sum})
    labels = np.array([c["cost_label"] for c in chunks])
    qs = np.array([c["q_frozen"] for c in chunks])
    ep_rec = {
        "type": "episode", "tier_r": wrapper.r, "ep_seed": int(ep_seed),
        "success_native": int(native), "first_success_env_step": first_succ_step,
        "contact_steps_oe": contact_steps,
        "oe_ms_peak": round(oe_ms_ep, 4), "oe_fti": round(oe_sum_ep * DT, 4),
        **{f"over_limit_{int(t)}N": int((labels > t).sum()) for t in OVER_T},
        "q_mean": round(float(qs.mean()), 4), "q_min": round(float(qs.min()), 4),
        "residual_norm_mean": round(float(np.sqrt((wrapper.last_delta.cpu().numpy() ** 2).sum())), 4),
        "trunc_rate_cum": round(wrapper.n_trunc / max(wrapper.n_calls, 1), 6),
    }
    return ep_rec, chunks


@hydra.main(config_path="../cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    device = str(getattr(cfg, "m0", {}).get("device", cfg.device)) if hasattr(cfg, "m0") else cfg.device
    os.makedirs(OUTDIR, exist_ok=True)
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    stack = {"env": env, "sim": e.sim, "reader": ForceReader(e.sim), "rob": e.robots[0], "model": None}
    base_policy = load_base_policy(cfg)
    ep_path = f"{OUTDIR}/calib_episodes.jsonl"
    ck_path = f"{OUTDIR}/calib_chunks.csv"
    t0 = time.time()
    total = len(TIERS) * len(SEEDS)
    done = 0
    with open(ep_path, "w", buffering=1) as f_ep, open(ck_path, "w", newline="") as f_ck:
        w = csv.writer(f_ck)
        w.writerow(["tier_r", "ep_seed", "chunk_idx", "q_frozen", "cost_label", "oe_sum_sum"])
        for r in TIERS:
            wrapper = PerturbNoiseWrapper(base_policy, r, act_steps=cfg.act_steps,
                                          action_dim=cfg.action_dim, device=device)
            model = DSRL.load(CKPT, env=None, device=device,
                              custom_objects={"diffusion_policy": wrapper})
            model.diffusion_policy = wrapper
            stack["model"] = model
            for ep_seed in SEEDS:
                ep_rec, chunks = run_episode(stack, wrapper, ep_seed, cfg)
                f_ep.write(json.dumps(ep_rec, ensure_ascii=False) + "\n")
                for c in chunks:
                    w.writerow([r, ep_seed, c["chunk_idx"], round(c["q_frozen"], 6),
                                round(c["cost_label"], 6), round(c["oe_sum_sum"], 6)])
                done += 1
                if done % 25 == 0 or done == total:
                    el = time.time() - t0
                    print(f"[calib] {done}/{total} elapsed={el:.0f}s eta={el/done*(total-done):.0f}s",
                          flush=True)
    env.close()
    print(f"[ALL DONE] {done} eps, {time.time()-t0:.0f}s -> {ep_path}, {ck_path}", flush=True)


if __name__ == "__main__":
    main()
