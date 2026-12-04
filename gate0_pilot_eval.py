#!/usr/bin/env python3
"""Gate0-4: 共同 96 万 checkpoint 小样本配对评估 pilot。
- 10 个 ft_policy_240000_steps.zip（baseline s1~s5 + fixed_force_penalty s1~s5）
- 配对初始状态：episode i 用 seed=SEED_BASE+i，10 个 checkpoint 共用同一组 seed；
  借助 Gate0 F1 修复（env_utils.py reset 顶层 seed 透传）实现可复现初始状态
- 无 CBF wrapper：避免惩罚扭曲评估 reward；接触力按训练同款 A 度量本地读取
- 记录 per-episode：success_proxy(reward代理) / success_native(robosuite原生) /
  ep_len(chunk步) / force A 统计 / init-state hash（证明配对）/ 耗时
"""
import os, sys, time, json, warnings, hashlib
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np, torch, hydra, csv
from omegaconf import OmegaConf
import math
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)
from env_utils import ObservationWrapperRobomimic, ActionChunkWrapper, make_robomimic_env
from stable_baselines3 import DSRL
from utils import load_base_policy

R = "logs/robomimic-dsrl"
# 执行单 02 第七节规定的 pilot 范围：仅 seed1 两个共同 96 万 checkpoint
CKPTS = {
    ("baseline", 1): f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    ("fixed_force_penalty", 1): f"{R}/robomimic_square_dsrl_2026-11-20_14-02-47_1/2026-11-20_14-02-47_1/checkpoint/ft_policy_240000_steps.zip",
}
GRIP = ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']
SEED_BASE = 50000
N_EP = int(os.environ.get("N_EPISODES", "8"))   # 执行单：8 个 eval seeds
N_PASS = int(os.environ.get("N_PASS", "2"))      # 执行单：相同 seeds 完整重复一遍验证复现
F_MAX = 400.0

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    MAX_STEPS = int(cfg.env.max_episode_steps / cfg.act_steps)

    def make_env():
        env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                                 low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                                 dppo_path=cfg.dppo_path)
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
        return env

    base_policy = load_base_policy(cfg)
    env = make_env()
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    bids = [sim.model.body_name2id(n) for n in GRIP]

    def force_A():
        return float(np.linalg.norm(sum(np.abs(sim.data.cfrc_ext[b][:3]) for b in bids)))

    rows, summary = [], {}
    for pass_i in range(N_PASS):
      for (method, seed_no), path in sorted(CKPTS.items(), key=lambda x: (x[0][0], x[0][1])):
        print(f"\n=== {method} seed{seed_no}: {os.path.basename(os.path.dirname(os.path.dirname(path)))}", flush=True)
        model = DSRL.load(path, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
        model.diffusion_policy = base_policy
        t0 = time.time()
        with torch.no_grad():
            for i in range(N_EP):
                ep_seed = SEED_BASE + i
                obs, _ = env.reset(seed=ep_seed)
                init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
                obs_b = obs[None, :] if obs.ndim == 1 else obs
                proxy = False; native = False
                forces = []; ep_len = 0
                for t in range(MAX_STEPS):
                    act, _ = model.predict_diffused(obs_b, deterministic=False)
                    a = act[0] if act.ndim == 2 else act
                    obs, reward, done, _, info = env.step(a)
                    obs_b = obs[None, :] if obs.ndim == 1 else obs
                    ep_len += 1
                    forces.append(force_A())
                    if reward > -cfg.env.reward_offset:
                        proxy = True
                    if bool(info.get('is_success', False)):
                        native = True
                    if done:
                        break
                forces = np.array(forces)
                rows.append({
                    "method": method, "seed_no": seed_no, "pass_id": pass_i, "ep_index": i, "ep_seed": ep_seed,
                    "init_state_hash": init_hash,
                    "success_proxy": int(proxy), "success_native": int(native),
                    "ep_len_chunks": ep_len,
                    "force_mean": float(forces.mean()), "force_max": float(forces.max()),
                    "force_violation": int(forces.max() > F_MAX),
                    "force_series_per_chunk": [round(float(v), 4) for v in forces],
                })
                if (i + 1) % 10 == 0:
                    p_rows = [r for r in rows if r['method']==method and r['seed_no']==seed_no and r['pass_id']==pass_i]
                    print(f"  [pass{pass_i}] ep{i+1}/{N_EP}  proxy={np.mean([r['success_proxy'] for r in p_rows]):.3f} "
                          f"native={np.mean([r['success_native'] for r in p_rows]):.3f} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)
        m_rows = [r for r in rows if r['method'] == method and r['seed_no'] == seed_no and r['pass_id'] == pass_i]
        summary[f"{method}_s{seed_no}_pass{pass_i}"] = {
            "n_episodes": N_EP,
            "success_proxy": float(np.mean([r['success_proxy'] for r in m_rows])),
            "success_native": float(np.mean([r['success_native'] for r in m_rows])),
            "proxy_native_disagree": int(sum(1 for r in m_rows if r['success_proxy'] != r['success_native'])),
            "ep_len_mean": float(np.mean([r['ep_len_chunks'] for r in m_rows])),
            "force_mean": float(np.mean([r['force_mean'] for r in m_rows])),
            "force_max_p95": float(np.percentile([r['force_max'] for r in m_rows], 95)),
            "violation_ep_rate": float(np.mean([r['force_violation'] for r in m_rows])),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"  => {summary[f'{method}_s{seed_no}_pass{pass_i}']}", flush=True)
        del model
        torch.cuda.empty_cache()
    env.close()

    os.makedirs("gate0_2026-12-02", exist_ok=True)
    with open("gate0_2026-12-02/pilot_episodes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("gate0_2026-12-02/pilot_summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nDONE")

if __name__ == "__main__":
    main()
