#!/usr/bin/env python3
import sys
import numpy as np
import robosuite
from robosuite.wrappers import GymWrapper

env = robosuite.make(
    env_name="NutAssemblySquare", robots="Panda",
    has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
    control_freq=20, horizon=400, reward_shaping=True,
    controller_configs=robosuite.load_controller_config(default_controller="OSC_POSE"),
)
env = GymWrapper(env)

def read_force(sim):
    """多种方式读接触力，取最大"""
    # 方式1: cfrc_ext
    f_ext = 0.0
    for name in ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']:
        try:
            bid = sim.model.body_name2id(name)
            f = np.linalg.norm(sim.data.cfrc_ext[bid][:3])
            f_ext = max(f_ext, f)
        except: pass
    
    # 方式2: cfrc_int（内部接触力）
    f_int = 0.0
    for name in ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']:
        try:
            bid = sim.model.body_name2id(name)
            f = np.linalg.norm(sim.data.cfrc_int[bid][:3])
            f_int = max(f_int, f)
        except: pass
    
    # 方式3: 直接读 contact 数组
    f_con = 0.0
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        f = np.linalg.norm(sim.data.cfrc_ext[c.geom1][:3]) if c.geom1 < sim.model.nbody else 0
        f_con = max(f_con, f)
    
    return max(f_ext, f_int, f_con)

n_rollouts, seed = 100, 0
np.random.seed(seed)
all_forces, max_per_ep, success_flags = [], [], []

for ep in range(n_rollouts):
    obs = env.reset()
    if isinstance(obs, tuple): obs = obs[0]
    done, steps, ep_max, success = False, 0, 0.0, False
    
    while not done and steps < 400:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        
        force_mag = read_force(env.env.sim)
        all_forces.append(force_mag)
        ep_max = max(ep_max, force_mag)
        
        if info.get("is_success", False):
            success = True
    
    max_per_ep.append(ep_max)
    success_flags.append(1.0 if success else 0.0)
    
    if (ep + 1) % 10 == 0:
        print(f"  {ep+1}/{n_rollouts}: success={np.mean(success_flags):.2f}, max={ep_max:.3f}")
        sys.stdout.flush()

all_forces = np.array(all_forces)
max_per_ep = np.array(max_per_ep)

print(f"\n{'='*60}")
print(f"Random Action ({n_rollouts} rollouts)")
print(f"  Success = {np.mean(success_flags):.3f}")
print(f"  Per-ep max 95th = {np.percentile(max_per_ep, 95):.4f}")
print(f"  Per-ep max 99th = {np.percentile(max_per_ep, 99):.4f}")
print(f"  F_max = {np.percentile(max_per_ep, 99):.4f}")
print(f"{'='*60}")
