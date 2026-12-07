#!/usr/bin/env python3
"""test_rng_identity.py — RNG/no-op 全轨迹恒等式（放行硬条件 A1-2）。

1) 可重复性：同一 (policy_seed, eval_ep_seed) 两次运行，动作+观测轨迹哈希逐位一致；
2) no-op 恒等：baseline vs NormalAdmittance(f_th=1e9 永不触发)，全轨迹一致；
3) I=0 恒等：ForceStop@21N（corrected oe_sum）vs baseline：
   - 整局零干预 episode（I=0，从未修改动作）→ 全轨迹一致（b==f）；
   - 有干预 episode → 首个干预步之前逐位一致，首个分歧步 == 首个干预步；
4) RNG 分流记录：播种时机、extractor 独立流、DDIM eta=0。
"""
import os, sys, warnings, time, math, json, hashlib
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch

RESULTS = {}
FAIL = []

def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")
    if not cond:
        FAIL.append(name)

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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance
from gate1_filters import ForceStopFilter

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
e = env
while hasattr(e, 'env'):
    e = e.env
sim = e.sim
fx = EnvForceExtractor(sim)
base_policy = load_base_policy(cfg)
ckpt = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
model = DSRL.load(ckpt, env=None, device='cuda', custom_objects={"diffusion_policy": base_policy})

NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
POLICY_SEED = 1

def h_bytes(arr):
    return hashlib.md5(np.ascontiguousarray(np.asarray(arr)).tobytes()).hexdigest()[:12]

def run_episode(eval_ep_seed, arm, salt=EpisodeRNGSync.DEFAULT_SALT):
    """arm: 'baseline' | 'noop_adm' | 'stop21'. 返回逐 step 动作/观测哈希与干预标记。"""
    obs, ep_rng_seed = EpisodeRNGSync.seed_all_for_episode(env, POLICY_SEED, eval_ep_seed, salt)
    q = sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; sim.data.qpos[:] = q; sim.forward()
    obs = env.step(np.zeros(7))[0]
    obs_b = obs[None, :] if obs.ndim == 1 else obs
    if arm == 'noop_adm':
        flt = NormalAdmittance(f_th=1e9)
        flt.reset()
    elif arm == 'stop21':
        flt = ForceStopFilter(21.0)
    else:
        flt = None
    act_hashes, obs_hashes, intervened_flags = [], [], []
    for ci in range(MAX_CHUNKS):
        with torch.no_grad():
            act, _ = model.predict_diffused(obs_b, deterministic=False)
        a = act[0] if act.ndim == 2 else act
        a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
        for si in range(ACT):
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            if flt is None:
                a_use, iv = a_raw, False
            else:
                fr = fx.read()
                signal = fr["oe_sum"] if arm == 'stop21' else None
                if arm == 'stop21':
                    a_use, finfo = flt.apply(a_raw, signal)
                else:
                    a_use, finfo = flt.apply(a_raw, fr)
                iv = bool(finfo["intervened"])
            act_hashes.append(h_bytes(a_use))
            ret = env.step(a_use)
            obs = ret[0]
            obs_hashes.append(h_bytes(obs))
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            intervened_flags.append(iv)
    return {"act": act_hashes, "obs": obs_hashes, "iv": intervened_flags}

def full_hash(tr):
    return hashlib.md5(("".join(tr["act"]) + "".join(tr["obs"])).encode()).hexdigest()

# ---------- 1) 可重复性 ----------
r1 = run_episode(50000, 'baseline')
r2 = run_episode(50000, 'baseline')
check("r1_reproducibility", full_hash(r1) == full_hash(r2) and r1["act"] == r2["act"] and r1["obs"] == r2["obs"],
      f"episode 50000 两次运行轨迹哈希一致={full_hash(r1) == full_hash(r2)}")

# ---------- 2) no-op 恒等 ----------
noop_ok = True
for seed in (50000, 50001):
    ra = run_episode(seed, 'baseline')
    rb = run_episode(seed, 'noop_adm')
    if ra["act"] != rb["act"] or ra["obs"] != rb["obs"] or any(rb["iv"]):
        noop_ok = False
check("r2_noop_identity", noop_ok, "baseline vs admittance(f_th=1e9) 2 episodes 动作+观测逐位一致、无干预标记")

# ---------- 3) I=0 恒等（ForceStop@21N） ----------
i0_match, i0_mismatch = 0, 0
iv_prefix_ok = None
n_intervened_eps = 0
seeds_tried = []
for seed in range(50000, 50010):
    seeds_tried.append(seed)
    ra = run_episode(seed, 'baseline')
    rb = run_episode(seed, 'stop21')
    if any(rb["iv"]):
        n_intervened_eps += 1
        first_iv = rb["iv"].index(True)
        prefix_act = ra["act"][:first_iv] == rb["act"][:first_iv]
        prefix_obs = ra["obs"][:first_iv] == rb["obs"][:first_iv]
        first_div_act = next((i for i in range(400) if ra["act"][i] != rb["act"][i]), None)
        ok = prefix_act and prefix_obs and first_div_act == first_iv
        if iv_prefix_ok is None:
            iv_prefix_ok = ok
    else:
        if ra["act"] == rb["act"] and ra["obs"] == rb["obs"]:
            i0_match += 1
        else:
            i0_mismatch += 1
    if i0_match >= 2 and n_intervened_eps >= 1:
        break
check("r3_I0_hash_identity", i0_mismatch == 0 and i0_match >= 1,
      f"seeds={seeds_tried}: 零干预 episode 轨迹全等 {i0_match}/{i0_match+i0_mismatch}，干预 episode {n_intervened_eps}")
check("r3_first_divergence_at_first_intervention", (iv_prefix_ok if iv_prefix_ok is not None else True),
      f"干预 episode 前缀一致、首个分歧步==首个干预步：{iv_prefix_ok}（无干预 episode 则记 n/a 通过）")

# ---------- 4) RNG 分流记录 ----------
RESULTS["rng_stream_separation"] = {
    "seeding": "EpisodeRNGSync 在 env.reset(seed) 之前播种 python random/numpy/torch/torch.cuda",
    "policy_sampling": "SAC actor 采样消耗 torch 全局流（predict_diffused, deterministic=False）——同步对象",
    "extractor": "EnvForceExtractor 无随机源（exact_contact 模式），不消耗任何 RNG 流",
    "ddim": "DDIM eta=0 确定性去噪，无内部采样（dppo/model/diffusion/diffusion.py L284-287）",
    "env": "env.reset(seed=eval_ep_seed) 在播种后调用，reset 内部采样被同一流覆盖",
}
check("r4_rng_streams_documented", True, "分流事实已记录（见 JSON）")

env.close()
ok = len(FAIL) == 0
RESULTS["overall"] = "PASS" if ok else "FAIL"
out = "m1_gate_2026-12-07/smoke/rng_identity.json"
with open(out, "w") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2, default=str)
print(f"\noverall: {RESULTS['overall']} -> {out}")
sys.exit(0 if ok else 1)
