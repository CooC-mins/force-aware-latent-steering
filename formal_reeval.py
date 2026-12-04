#!/usr/bin/env python3
"""正式重评：10 个共同 96 万 checkpoint × 200 episodes 配对评估。
授权范围（2026-12-02）：
- baseline seed1-5 与 fixed_force_penalty seed1-5 的 ft_policy_240000_steps.zip；
- 全部 10 个 checkpoint 共用同一组固定 200 个 eval seeds（50000~50199）；
- deterministic=False，完整 100 chunk 步，不提前终止（robosuite done 本配置不触发）；
- 评估路径 = 已通过复核的 gate0_pilot_eval_v2.py（评估专用聚合，训练路径零改动）；
- 不训练、不修改模型、不改旧 reward/force 定义。
运行要求实现：
- 断点续评：每 episode 完成后立即落盘（append+flush），重启跳过已完成 ep_seed；
- 每个 checkpoint 独立输出文件 episodes_{method}_seed{n}.jsonl；
- 保存 manifest.json（代码文件 SHA-256、config、eval seeds、10 ckpt SHA-256）；
- 异常 episode 记录 error 行后继续，不静默跳过；不使用历史峰值、不做 checkpoint 择优；
- 记录 native success、reward-proxy、init hash、episode 长度、动作统计、全部底层步接触力。
"""
import os, sys, time, json, warnings, hashlib, traceback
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
OUT = "formal_reeval_96w_2026-12-02"
CKPTS = {
    ("baseline", 1): f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    ("fixed_force_penalty", 1): f"{R}/robomimic_square_dsrl_2026-11-20_14-02-47_1/2026-11-20_14-02-47_1/checkpoint/ft_policy_240000_steps.zip",
    ("baseline", 2): f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    ("fixed_force_penalty", 2): f"{R}/robomimic_square_dsrl_2026-11-22_23-12-12_2/2026-11-22_23-12-12_2/checkpoint/ft_policy_240000_steps.zip",
    ("baseline", 3): f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    ("fixed_force_penalty", 3): f"{R}/robomimic_square_dsrl_2026-11-26_23-53-53_3/2026-11-26_23-53-53_3/checkpoint/ft_policy_240000_steps.zip",
    ("baseline", 4): f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    ("fixed_force_penalty", 4): f"{R}/robomimic_square_dsrl_2026-11-28_18-01-50_4/2026-11-28_18-01-50_4/checkpoint/ft_policy_240000_steps.zip",
    ("baseline", 5): f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
    ("fixed_force_penalty", 5): f"{R}/robomimic_square_dsrl_2026-11-30_11-36-48_5/2026-11-30_11-36-48_5/checkpoint/ft_policy_240000_steps.zip",
}
GRIP_BODIES = ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']
SEEDS = list(range(50000, 50200))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()

def build_manifest():
    code_files = ["formal_reeval.py", "env_utils.py", "utils.py",
                  "cfg/robomimic/dsrl_square.yaml",
                  "dppo/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt"]
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "eval_seeds": SEEDS,
        "eval_seeds_sha256": hashlib.sha256(json.dumps(SEEDS).encode()).hexdigest(),
        "protocol": {
            "checkpoint": "ft_policy_240000_steps.zip (共同 96 万底层步, num_timesteps=240000)",
            "episodes_per_checkpoint": len(SEEDS),
            "deterministic": False,
            "max_chunks": 100, "act_steps": 4,
            "note": "不提前终止；初始状态配对；轨迹级因策略采样不配对",
        },
        "code_sha256": {},
        "checkpoints": {},
    }
    for f in code_files:
        manifest["code_sha256"][f] = sha256_file(f)
    for (method, seed), path in CKPTS.items():
        manifest["checkpoints"][f"{method}_seed{seed}"] = {
            "path": path, "sha256": sha256_file(path)}
    return manifest

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    MAX_CHUNKS = int(cfg.env.max_episode_steps / cfg.act_steps)
    ACT = int(cfg.act_steps)
    os.makedirs(OUT, exist_ok=True)

    # manifest（已存在则不重复计算 ckpt hash，沿用旧的）
    mpath = os.path.join(OUT, "manifest.json")
    if os.path.exists(mpath):
        print("[manifest] exists, reuse", flush=True)
    else:
        print("[manifest] computing sha256 ...", flush=True)
        m = build_manifest()
        with open(mpath, "w") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        with open(os.path.join(OUT, "eval_seeds.json"), "w") as f:
            json.dump(SEEDS, f)
        print("[manifest] written", flush=True)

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
    ctrl_freq = int(getattr(e, 'control_freq', 0)) or None
    run_meta = {
        "control_freq_hz": ctrl_freq,
        "control_timestep_s": round(1.0 / ctrl_freq, 6) if ctrl_freq else None,
        "model_timestep_s": float(sim.model.opt.timestep),
        "physics_substeps_per_step": int(round((1.0 / ctrl_freq) / float(sim.model.opt.timestep))) if ctrl_freq else None,
        "max_chunks": MAX_CHUNKS, "act_steps": ACT,
        "note": "力—时间积分 = Σ(sum_norms_grip) × control_timestep_s（robosuite: 每底层步=control_timestep=1/control_freq=0.05s，内含25个物理substep）",
    }
    with open(os.path.join(OUT, "run_meta.json"), "w") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    def legacy_A():
        return float(np.linalg.norm(sum(np.abs(sim.data.cfrc_ext[b][:3]) for b in bids)))

    def step_records():
        contacts = []
        max_single_grip = 0.0
        sum_norms_grip = 0.0
        sum_norms_all = 0.0
        net_grip = np.zeros(3)
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            res = np.zeros(6)
            mujoco.mj_contactForce(raw_model, raw_data, i, res)
            fw = c.frame.reshape(3, 3).T @ res[:3]
            normal = c.frame.reshape(3, 3)[0]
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

    total_eps = len(CKPTS) * len(SEEDS)
    done_eps = 0
    t_global = time.time()
    for (method, seed_no), path in sorted(CKPTS.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        tag = f"{method}_seed{seed_no}"
        epath = os.path.join(OUT, f"episodes_{tag}.jsonl")
        done_seeds = set()
        if os.path.exists(epath):
            with open(epath) as f:
                for line in f:
                    try:
                        done_seeds.add(json.loads(line)['ep_seed'])
                    except Exception:
                        pass
        todo = [s for s in SEEDS if s not in done_seeds]
        print(f"=== {tag}: {len(done_seeds)} done, {len(todo)} todo", flush=True)
        if not todo:
            done_eps += len(done_seeds)
            continue
        print(f"[load] {path}", flush=True)
        model = DSRL.load(path, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
        model.diffusion_policy = base_policy
        f_out = open(epath, "a", buffering=1)
        t0 = time.time()
        try:
            with torch.no_grad():
                for i, ep_seed in enumerate(todo):
                    row = {"method": method, "seed_no": seed_no, "ep_seed": ep_seed}
                    try:
                        ret = env.reset(seed=ep_seed)
                        obs = ret[0] if isinstance(ret, tuple) else ret
                        init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
                        obs_b = obs[None, :] if obs.ndim == 1 else obs
                        chunks = []
                        proxy = False; native = False
                        ep_len = 0
                        acts_all = []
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
                                acts_all.append(np.asarray(a_chunk[si], dtype=np.float64))
                                if bool(info_i.get('is_success', False)):
                                    chunk_native = True
                                if d_i:
                                    chunk_done = True
                                step_recs.append(step_records())
                            ep_len += 1
                            a_legacy = legacy_A()
                            chunks.append({"A": round(a_legacy, 3), "rew": round(float(chunk_rew), 4),
                                           "native": bool(chunk_native), "steps": step_recs})
                            if chunk_rew > -cfg.env.reward_offset:
                                proxy = True
                            if chunk_native:
                                native = True
                            if chunk_done:
                                break
                        acts_all = np.array(acts_all) if acts_all else np.zeros((0, 0))
                        row.update({
                            "init_state_hash": init_hash,
                            "success_proxy": int(proxy), "success_native": int(native),
                            "ep_len_chunks": ep_len,
                            "action_stats": {
                                "n": int(len(acts_all)),
                                "mean_abs": round(float(np.abs(acts_all).mean()), 4) if len(acts_all) else None,
                                "std": round(float(acts_all.std()), 4) if len(acts_all) else None,
                                "min": round(float(acts_all.min()), 4) if len(acts_all) else None,
                                "max": round(float(acts_all.max()), 4) if len(acts_all) else None,
                            },
                            "chunks": chunks,
                        })
                    except Exception as ex:
                        row["error"] = repr(ex)
                        row["traceback_tail"] = traceback.format_exc()[-800:]
                        print(f"  [ERROR] {tag} seed={ep_seed}: {ex!r}", flush=True)
                    f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f_out.flush()
                    done_eps += 1
                    if (i + 1) % 10 == 0 or i == len(todo) - 1:
                        el = time.time() - t_global
                        eta = el / done_eps * (total_eps - done_eps)
                        print(f"  {tag} {i+1}/{len(todo)} global={done_eps}/{total_eps} "
                              f"elapsed={el/3600:.2f}h eta={eta/3600:.2f}h", flush=True)
        except KeyboardInterrupt:
            print(f"[INTERRUPT] {tag} at {i}/{len(todo)}; 已落盘 {i} 条，可断点续评", flush=True)
            f_out.close()
            raise
        f_out.close()
        del model
        torch.cuda.empty_cache()
    env.close()
    print(f"[ALL DONE] {done_eps}/{total_eps} episodes, {time.time()-t_global:.0f}s", flush=True)

if __name__ == "__main__":
    main()
