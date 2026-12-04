#!/usr/bin/env python3
"""Gate0 阻塞项修复：评估专用的底层步接触力记录 pilot（v2）。
- 评估驱动绕开 ActionChunkWrapper（训练代码语义不动），手动复现其 chunk 语义：
  每 chunk = predict 一次得到 (act_steps,action_dim)，顺序执行 4 个底层步；
  chunk reward = Σ(底层步 reward - reward_offset)；done = any(底层步 done) 或满 100 chunks。
- 每个底层步记录：逐接触 [geom1,geom2,力向量(世界系),法向] + 候选标量
  （过滤 gripper0 目标接触后的 max_single / sum_norms、净力向量诊断、全接触 sum_norms）；
  chunk 边界记录旧训练口径 A 度量（cfrc_ext 3-body abs-sum-norm，用于 F_max=400 追溯）。
- 范围（最小复核）：baseline seed1 + fixed_force_penalty seed1 的 ft_policy_240000，
  4 个 eval seeds（50000~50003），共 8 episodes；保持 deterministic=False、完整 100 chunk 步。
"""
import os, sys, time, json, warnings, hashlib
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np, torch, hydra
from omegaconf import OmegaConf
import math
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from stable_baselines3 import DSRL
from utils import load_base_policy
import mujoco

R = "logs/robomimic-dsrl"
CKPTS = {
    ("baseline", 1): f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    ("fixed_force_penalty", 1): f"{R}/robomimic_square_dsrl_2026-11-20_14-02-47_1/2026-11-20_14-02-47_1/checkpoint/ft_policy_240000_steps.zip",
}
GRIP_BODIES = ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']
SEEDS = [50000, 50001, 50002, 50003]
F_THRESHOLDS = [250, 300, 350, 400]

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    MAX_CHUNKS = int(cfg.env.max_episode_steps / cfg.act_steps)
    ACT = int(cfg.act_steps)

    def make_env():
        env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                                 low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                                 dppo_path=cfg.dppo_path)
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        return env

    base_policy = load_base_policy(cfg)
    env = make_env()
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    raw_model, raw_data = sim.model._model, sim.data._data
    bids = [sim.model.body_name2id(n) for n in GRIP_BODIES]
    geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]
    grip_geoms = {g for g in range(sim.model.ngeom) if geom_names[g] and 'gripper0' in geom_names[g]}

    def legacy_A():
        return float(np.linalg.norm(sum(np.abs(sim.data.cfrc_ext[b][:3]) for b in bids)))

    def step_records():
        """当前 sim 状态的全部接触记录 + 候选标量（单底层步）"""
        contacts = []
        max_single_grip = 0.0
        sum_norms_grip = 0.0
        sum_norms_all = 0.0
        net_grip = np.zeros(3)
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            res = np.zeros(6)
            mujoco.mj_contactForce(raw_model, raw_data, i, res)
            fw = c.frame.reshape(3, 3).T @ res[:3]   # 局部接触系 → 世界系（旋转保范数）
            normal = c.frame.reshape(3, 3)[0]        # 接触法向 = frame x 轴
            fnorm = float(np.linalg.norm(fw))
            contacts.append([geom_names[c.geom1], geom_names[c.geom2],
                             round(float(fw[0]), 3), round(float(fw[1]), 3), round(float(fw[2]), 3),
                             round(float(normal[0]), 3), round(float(normal[1]), 3), round(float(normal[2]), 3)])
            sum_norms_all += fnorm
            if c.geom1 in grip_geoms or c.geom2 in grip_geoms:
                sum_norms_grip += fnorm
                max_single_grip = max(max_single_grip, fnorm)
                net_grip += fw
        return {
            "contacts": contacts,
            "max_single_grip": round(max_single_grip, 3),
            "sum_norms_grip": round(sum_norms_grip, 3),
            "sum_norms_all": round(sum_norms_all, 3),
            "net_grip_norm": round(float(np.linalg.norm(net_grip)), 3),
        }

    rows = []
    for (method, seed_no), path in sorted(CKPTS.items()):
        print(f"=== {method} seed{seed_no}", flush=True)
        model = DSRL.load(path, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
        model.diffusion_policy = base_policy
        t0 = time.time()
        with torch.no_grad():
            for ep_seed in SEEDS:
                ret = env.reset(seed=ep_seed)
                obs = ret[0] if isinstance(ret, tuple) else ret
                init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
                obs_b = obs[None, :] if obs.ndim == 1 else obs
                chunks = []
                proxy = False; native = False
                ep_len = 0
                for ci in range(MAX_CHUNKS):
                    act, _ = model.predict_diffused(obs_b, deterministic=False)
                    a = act[0] if act.ndim == 2 else act
                    a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
                    chunk_rew = 0.0
                    chunk_native = False
                    chunk_done = False
                    step_recs = []
                    for si in range(ACT):
                        ret = env.step(a_chunk[si])
                        obs, r_i, d_i, info_i = ret[0], ret[1], ret[2], ret[3]
                        obs_b = obs[None, :] if obs.ndim == 1 else obs
                        chunk_rew += r_i
                        if bool(info_i.get('is_success', False)):
                            chunk_native = True
                        if d_i:
                            chunk_done = True
                        step_recs.append(step_records())
                    ep_len += 1
                    a_legacy = legacy_A()   # chunk 边界采样，与训练 CBF 口径一致
                    chunks.append({"A": round(a_legacy, 3), "rew": round(float(chunk_rew), 4),
                                   "native": bool(chunk_native), "steps": step_recs})
                    if chunk_rew > -cfg.env.reward_offset:
                        proxy = True
                    if chunk_native:
                        native = True
                    if chunk_done:
                        break
                rows.append({
                    "method": method, "seed_no": seed_no, "ep_seed": ep_seed,
                    "init_state_hash": init_hash,
                    "success_proxy": int(proxy), "success_native": int(native),
                    "ep_len_chunks": ep_len, "chunks": chunks,
                })
                print(f"  seed={ep_seed} hash={init_hash} proxy={proxy} native={native} "
                      f"len={ep_len} elapsed={time.time()-t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    env.close()

    os.makedirs("gate0_2026-12-02", exist_ok=True)
    with open("gate0_2026-12-02/pilot_episodes_v2.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ===== 最小复核汇总 =====
    check = {"hash_pairing": [], "force_completeness": [], "thresholds": {}}
    for method in ["baseline", "fixed_force_penalty"]:
        for r in [x for x in rows if x['method'] == method]:
            n_chunks = len(r['chunks'])
            n_steps = sum(len(c['steps']) for c in r['chunks'])
            ok = (n_chunks == r['ep_len_chunks']) and (n_steps == 4 * r['ep_len_chunks'])
            check["force_completeness"].append({
                "method": method, "ep_seed": r['ep_seed'], "chunks": n_chunks,
                "step_records": n_steps, "expected_4x": 4 * r['ep_len_chunks'], "ok": ok})
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r['ep_seed'], {})[r['method']] = r['init_state_hash']
    for s, m in sorted(by_seed.items()):
        check["hash_pairing"].append({"ep_seed": s, "hash": m, "ok": len(set(m.values())) == 1})
    for thr in F_THRESHOLDS:
        for method in ["baseline", "fixed_force_penalty"]:
            mr = [x for x in rows if x['method'] == method]
            A_vals = [c['A'] for r in mr for c in r['chunks']]
            sg_vals = [s['sum_norms_grip'] for r in mr for c in r['chunks'] for s in c['steps']]
            ms_vals = [s['max_single_grip'] for r in mr for c in r['chunks'] for s in c['steps']]
            epA = [max(c['A'] for c in r['chunks']) for r in mr]
            check["thresholds"][f"{method}@{thr}"] = {
                "viol_step_A(legacy,chunk级)": float(np.mean(np.array(A_vals) > thr)),
                "viol_ep_A(legacy)": float(np.mean(np.array(epA) > thr)),
                "viol_step_sum_norms_grip(底层步)": float(np.mean(np.array(sg_vals) > thr)),
                "viol_step_max_single_grip(底层步)": float(np.mean(np.array(ms_vals) > thr)),
            }
    with open("gate0_2026-12-02/pilot_v2_check.json", "w") as f:
        json.dump(check, f, ensure_ascii=False, indent=2)
    print(json.dumps(check, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
