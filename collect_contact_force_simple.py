#!/usr/bin/env python3
"""
Zero action + random action contact force stats for F_max conservative upper bound.
"""

import numpy as np
import robosuite
from robosuite.wrappers import GymWrapper


def collect_forces(n_rollouts=100, mode="zero", seed=0):
    np.random.seed(seed)

    env = robosuite.make(
        env_name="NutAssemblySquare",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        horizon=400,
        reward_shaping=True,
        controller_configs=robosuite.load_controller_config(default_controller="OSC_POSE"),
    )
    env = GymWrapper(env)

    all_forces = []
    max_per_ep = []
    success_flags = []

    for ep in range(n_rollouts):
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        done = False
        steps = 0
        ep_max = 0.0
        success = False

        while not done and steps < 400:
            if mode == "zero":
                action = np.zeros(env.action_space.shape)
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

            sim = env.env.sim
            force = np.zeros(3)
            for name in ['gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']:
                try:
                    bid = sim.model.body_name2id(name)
                    f = sim.data.cfrc_ext[bid][:3]
                    force += np.abs(f)
                except Exception:
                    pass

            force_mag = np.linalg.norm(force)
            all_forces.append(force_mag)
            ep_max = max(ep_max, force_mag)

            if info.get("is_success", False):
                success = True

        max_per_ep.append(ep_max)
        success_flags.append(1.0 if success else 0.0)

        if (ep + 1) % 10 == 0:
            print(f"  {mode} {ep+1}/{n_rollouts}: success={np.mean(success_flags):.2f}, max_force={ep_max:.3f}")

    env.close()

    all_forces = np.array(all_forces)
    max_per_ep = np.array(max_per_ep)

    print(f"\n{'='*60}")
    print(f"Contact Force Stats — {mode} action ({n_rollouts} rollouts)")
    print(f"  Success rate = {np.mean(success_flags):.3f}")
    print(f"  Per-step 95th = {np.percentile(all_forces, 95):.4f}")
    print(f"  Per-step 99th = {np.percentile(all_forces, 99):.4f}")
    print(f"  Per-ep max 95th = {np.percentile(max_per_ep, 95):.4f}")
    print(f"  Per-ep max 99th = {np.percentile(max_per_ep, 99):.4f}")
    print(f"  F_max candidate (99th per-ep) = {np.percentile(max_per_ep, 99):.4f}")
    print(f"{'='*60}")

    return np.percentile(max_per_ep, 99)


if __name__ == "__main__":
    print("=== Zero Action ===")
    f_zero = collect_forces(n_rollouts=100, mode="zero", seed=0)

    print("\n=== Random Action ===")
    f_random = collect_forces(n_rollouts=100, mode="random", seed=0)

    print(f"\nFinal F_max = max({f_zero:.4f}, {f_random:.4f}) = {max(f_zero, f_random):.4f}")
