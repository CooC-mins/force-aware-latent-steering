#!/usr/bin/env python3
"""Gate0-3: 接触力度量审计 cfrc_ext vs mj_contactForce。
A = 现行 CBF wrapper 度量: norm(sum_bodies |cfrc_ext[:3]|)（collect 标定同源）
B = v3 方式1: sum_bodies norm(cfrc_ext[:3])
C = mj_contactForce 逐接触力（仅涉及 gripper 3 body 的接触），向量求和后取模
D = mj_contactForce 全部接触的总力（覆盖审计）
随机动作 rollout，输出逐秒统计与相关性，不训练、不评估策略。
"""
import os, sys, warnings, json
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np, hydra
from omegaconf import OmegaConf
import math
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)
from env_utils import ObservationWrapperRobomimic, ActionChunkWrapper, make_robomimic_env

GRIPPER_BODIES = ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg):
    OmegaConf.resolve(cfg)
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)

    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    print(f"sim type={type(sim).__name__}, model type={type(sim.model).__name__}")
    import mujoco
    print(f"mujoco version={mujoco.__version__}")

    bids = {}
    for name in GRIPPER_BODIES:
        bid = sim.model.body_name2id(name)
        bids[name] = bid
        print(f"body {name} id={bid}")
    grip_bid_set = set(bids.values())

    # geom->body 映射
    geom_body = np.array([sim.model.geom_bodyid[g] for g in range(sim.model.ngeom)])
    geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]
    # robosuite binding 包装类持有原始 mujoco 对象
    raw_model = getattr(sim.model, "_model", sim.model)
    raw_data = getattr(sim.data, "_data", sim.data)

    def measure_A():
        f = np.zeros(3)
        for b in grip_bid_set:
            f += np.abs(sim.data.cfrc_ext[b][:3])
        return float(np.linalg.norm(f))

    def measure_B():
        return float(sum(np.linalg.norm(sim.data.cfrc_ext[b][:3]) for b in grip_bid_set))

    contactForce_ok = True
    def per_contact():
        """返回 [(geom1,geom2,b1,b2,force_vec(3))]，用 mj_contactForce 提取逐接触力"""
        out = []
        ncon = sim.data.ncon
        for i in range(ncon):
            c = sim.data.contact[i]
            res = np.zeros(6)
            try:
                mujoco.mj_contactForce(raw_model, raw_data, i, res)
            except Exception as ex:
                return None, repr(ex)
            # frame: contact frame 中力 [fx,fy,fz,tx,ty,tz]，frame x 轴为法向
            f = res[:3].copy()
            out.append((int(c.geom1), int(c.geom2), int(geom_body[c.geom1]), int(geom_body[c.geom2]), f, c.frame.copy()))
        return out, None

    def to_world(cframe, f_local):
        # frame 三行为局部坐标轴在世界系中的表示 → world = M.T @ f_local
        return cframe.reshape(3, 3).T @ f_local

    def measure_CD():
        pcs, err = per_contact()
        if pcs is None:
            return None, None, None, err
        grip_vec = np.zeros(3); all_vec = np.zeros(3)
        pairs = []
        for g1, g2, b1, b2, f_local, frame in pcs:
            fw = to_world(frame, f_local)
            all_vec += fw
            if b1 in grip_bid_set or b2 in grip_bid_set:
                grip_vec += fw
                pairs.append((geom_names[g1], geom_names[g2], float(np.linalg.norm(fw))))
        return float(np.linalg.norm(grip_vec)), float(np.linalg.norm(all_vec)), pairs, None

    rng = np.random.RandomState(0)
    A_s, B_s, C_s, D_s, pairs_examples = [], [], [], [], []
    N_EP = 10
    for ep in range(N_EP):
        obs, _ = env.reset(seed=100 + ep)
        for t in range(int(cfg.env.max_episode_steps / cfg.act_steps)):
            a = rng.uniform(-1, 1, size=env.action_space.shape).astype(np.float32)
            obs, r, d, _, info = env.step(a)
            A_s.append(measure_A()); B_s.append(measure_B())
            c, dd, pairs, err = measure_CD()
            if err:
                print(f"mj_contactForce 不可用: {err}")
                contactForce_ok = False
                break
            C_s.append(c); D_s.append(dd)
            if pairs and len(pairs_examples) < 30:
                pairs_examples.append((ep, t, pairs))
            if d:
                break
        if not contactForce_ok:
            break
    env.close()
    result = {}

    # ============ 训练策略 rollout 度量对比（政策分布下的力水平） ============
    import torch
    from stable_baselines3 import DSRL
    from utils import load_base_policy
    base_policy = load_base_policy(cfg)
    ckpt = os.environ.get(
        "POLICY_CKPT",
        "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip")
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)
    model = DSRL.load(ckpt, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
    model.diffusion_policy = base_policy
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    P_A, P_C, P_D = [], [], []
    N_PEP = 5
    for ep in range(N_PEP):
        obs, _ = env.reset(seed=200 + ep)
        obs_b = obs[None, :] if obs.ndim == 1 else obs
        for t in range(int(cfg.env.max_episode_steps / cfg.act_steps)):
            with torch.no_grad():
                act, _ = model.predict_diffused(obs_b, deterministic=False)
            obs, r, d, _, info = env.step(act[0] if act.ndim == 2 else act)
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            P_A.append(measure_A())
            c, dd, pairs, err = measure_CD()
            P_C.append(c if c is not None else 0.0)
            P_D.append(dd if dd is not None else 0.0)
            if d:
                break
    env.close()
    result["policy_rollout"] = {
        "checkpoint": ckpt, "n_steps": len(P_A),
        "A": {"mean": float(np.mean(P_A)), "p95": float(np.percentile(P_A, 95)), "max": float(np.max(P_A))},
        "C_net_force_vec": {"mean": float(np.mean(P_C)), "max": float(np.max(P_C))},
        "D_all_contacts": {"mean": float(np.mean(P_D)), "max": float(np.max(P_D))},
    }
    print(json.dumps(result["policy_rollout"], indent=2))

    A_s = np.array(A_s); B_s = np.array(B_s)
    result.update({
        "n_steps": int(len(A_s)),
        "A_summary": {"mean": float(A_s.mean()), "p95": float(np.percentile(A_s, 95)), "max": float(A_s.max())},
        "B_summary": {"mean": float(B_s.mean()), "p95": float(np.percentile(B_s, 95)), "max": float(B_s.max())},
        "B_over_A_ratio_mean": float((B_s / (A_s + 1e-9)).mean()),
        "contactForce_ok": contactForce_ok,
    })
    if contactForce_ok and len(C_s):
        C_s = np.array(C_s); D_s = np.array(D_s)
        result["C_grip_contacts_summary"] = {"mean": float(C_s.mean()), "p95": float(np.percentile(C_s, 95)), "max": float(C_s.max())}
        result["D_all_contacts_summary"] = {"mean": float(D_s.mean()), "p95": float(np.percentile(D_s, 95)), "max": float(D_s.max())}
        result["corr_A_C"] = float(np.corrcoef(A_s, C_s)[0, 1])
        nz = C_s > 1e-6
        result["ratio_C_over_A_when_C>0"] = float((A_s[nz] / (C_s[nz] + 1e-9)).mean())
        result["grip_contact_steps_frac"] = float(nz.mean())
    os.makedirs("gate0_2026-12-02", exist_ok=True)
    with open("gate0_2026-12-02/force_audit_data.json", "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("接触对示例（最多10条）：")
    for ep, t, pairs in pairs_examples[:10]:
        print(f"  ep{ep} t{t}: " + ", ".join(f"{a}~{b}:{v:.1f}" for a, b, v in pairs))

if __name__ == "__main__":
    main()
