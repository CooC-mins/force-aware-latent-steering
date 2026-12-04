import numpy as np
import robosuite as suite
from robosuite.wrappers import GymWrapper

env = suite.make(
    env_name="NutAssemblySquare",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    control_freq=20,
    horizon=400,
)
env = GymWrapper(env)
obs = env.reset()

sim = env.env.sim

# 测试 1：机器人底座 (robot0_base) 和地面应该有持续接触
base_body_id = sim.model.body_name2id('robot0_base')
table_body_id = sim.model.body_name2id('table')

print("=== Test 1: Static bodies ===")
print(f"Base body cfrc_ext: {np.linalg.norm(sim.data.cfrc_ext[base_body_id][:3]):.3f} N")
print(f"Table body cfrc_ext: {np.linalg.norm(sim.data.cfrc_ext[table_body_id][:3]):.3f} N")

# 测试 2：跑一步，看各 body 力变化
action = np.zeros(env.action_space.shape)
obs, reward, terminated, truncated, info = env.step(action)

print("\n=== Test 2: After one step ===")
for name in ['robot0_base', 'table', 'gripper0_eef', 'gripper0_rightfinger', 'gripper0_leftfinger']:
    bid = sim.model.body_name2id(name)
    force = np.linalg.norm(sim.data.cfrc_ext[bid][:3])
    print(f"{name}: {force:.3f} N")

# 测试 3：打印所有 contact 的 geom 对
print(f"\n=== Test 3: All {sim.data.ncon} contacts ===")
for i in range(min(10, sim.data.ncon)):
    c = sim.data.contact[i]
    g1 = sim.model.geom_names[c.geom1] if c.geom1 < len(sim.model.geom_names) else "?"
    g2 = sim.model.geom_names[c.geom2] if c.geom2 < len(sim.model.geom_names) else "?"
    print(f"  {g1} <-> {g2}")
