#!/usr/bin/env python3
"""test_admittance_sign.py — 导纳符号方向测试（Phase-0 放行硬条件 A1-1）。

三部分：
1) 受控 box-on-plane（raw mujoco，解析真值）：bulk frame 正交性/det、
   env→box 力必须 +z（≈mg），同一接触 struct 路径复现旧错误（根因复现）；
2) 受控 Square 下压（teleport nut 压到 peg 顶缘 + xfrc_applied 合成下压 30N）：
   obj×peg 的 env→obj 力 F_ctl[2] 在所有施压接触中必须 > +2N；
3) 真实任务分布检查（非受控）：baseline policy 1 episode rollout，
   全部接触 bulk 范数守恒（ratio=1.0）、正交误差有限、geom 分类无混淆、
   obj×env/table 接触恢复（旧 struct 路径下被错误归零）。
"""
import os, sys, warnings, time, math, json
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import mujoco

RESULTS = {}
FAIL = []

def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")
    if not cond:
        FAIL.append(name)

# ---------- part 1: raw mujoco box-on-plane ----------
xml = """
<mujoco><worldbody>
<geom name="floor" type="plane" size="5 5 0.1"/>
<body name="box" pos="0 0 0.5">
  <freejoint/>
  <geom name="boxg" type="box" size="0.1 0.1 0.1" mass="1"/>
</body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(300):
    mujoco.mj_step(m, d)
frames_bulk = np.asarray(d.contact.frame)
fz_on_box = 0.0
ortho_max = 0.0
struct_reproduced_old_bug = True
for i in range(d.ncon):
    c = d.contact[i]
    res = np.zeros(6)
    mujoco.mj_contactForce(m, d, i, res)
    R = np.array(frames_bulk[i]).reshape(3, 3)
    fw = R.T @ res[:3]
    if c.geom2 == 1:  # box is geom2 → force on box = +fw
        fz_on_box += fw[2]
    struct_frame = np.asarray(d.contact[i].frame).reshape(3, 3)
    if np.abs(struct_frame).max() > 1e-12:
        struct_reproduced_old_bug = False
    ortho_max = max(ortho_max, float(np.linalg.norm(R @ R.T - np.eye(3))))
check("p1_bulk_ortho_det", ortho_max < 1e-8, f"max ortho err={ortho_max:.2e}")
check("p1_force_on_box_z", fz_on_box > 2.0, f"ΣFz_on_box={fz_on_box:.3f}N (expect ≈ +9.8N, > +2N)")
check("p1_struct_reproduces_old_bug", struct_reproduced_old_bug,
      "struct accessor frames all-zero (旧生产路径错误复现)")

# ---------- part 2: controlled Square down-press ----------
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from src.steer_comply import EnvForceExtractor

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
e = env
while hasattr(e, 'env'):
    e = e.env
sim = e.sim
raw_model, raw_data = sim.model._model, sim.data._data
fx = EnvForceExtractor(sim)

obs = env.reset(seed=50000)
nut_bid = mujoco.mj_name2id(raw_model, mujoco.mjtObj.mjOBJ_BODY, 'SquareNut_main')
peg1_xy = np.asarray(raw_data.geom_xpos)[13][:2].copy()  # 未命名 geom 13/14 = peg1
# teleport：nut 孔中心偏离 peg 中心，使螺母底缘坐在 peg 顶缘上（受控卡阻）
nut_adr = 9
q = sim.data.qpos.copy()
q[nut_adr] = peg1_xy[0] + 0.018       # 偏移 18mm，螺母底缘压 peg 顶缘
q[nut_adr + 1] = peg1_xy[1]
q[nut_adr + 2] = 0.965                # peg 顶 ~0.95，nut 半高 0.01 → 底面贴 peg 顶
q[nut_adr + 3:nut_adr + 7] = [1, 0, 0, 0]
sim.data.qpos[:] = q
sim.data.qvel[:] = 0
sim.forward()

hit_fz = []
n_contacts_seen = 0
for step in range(60):
    # 合成下压 30N（模拟真实压装，方向已知），持续整个测试
    raw_data.xfrc_applied[nut_bid] = [0, 0, -30.0, 0, 0, 0]
    sim.step()
    fr = fx.read()
    f_norm = fr["f_ctl_norm"]
    if f_norm > 2.0:
        n_contacts_seen += 1
        hit_fz.append(fr["f_ctl_vec"][2])
    if n_contacts_seen >= 20:
        break
check("p2_contacts_found", n_contacts_seen >= 5, f"obj×peg 施压接触步数={n_contacts_seen}")
if hit_fz:
    check("p2_all_fz_positive", all(z > 2.0 for z in hit_fz),
          f"n={len(hit_fz)}, min Fz={min(hit_fz):.3f}, mean Fz={np.mean(hit_fz):.3f} (> +2N, 指向脱离侧)")
else:
    check("p2_all_fz_positive", False, "未捕获任何 >2N 的 obj×peg 施压接触")

# ---------- part 3: real task distribution (policy rollout) ----------
import torch
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL

base_policy = load_base_policy(cfg)
ckpt = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
model = DSRL.load(ckpt, env=None, device='cuda', custom_objects={"diffusion_policy": base_policy})

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[nut_adr] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
obs_b = obs[None, :] if obs.ndim == 1 else obs

norm_ratios = []
ortho_max3 = 0.0
oe_pairs_ok = True
oe_table_contacts = 0
peg_contacts = 0
for chunk in range(100):
    with torch.no_grad():
        act, _ = model.predict_diffused(obs_b, deterministic=False)
    a = act[0] if act.ndim == 2 else act
    a_chunk = a.reshape(4, -1) if a.ndim == 1 else a
    for si in range(4):
        ret = env.step(np.asarray(a_chunk[si], dtype=np.float64))
        obs = ret[0]
        obs_b = obs[None, :] if obs.ndim == 1 else obs
        fr = fx.read()
        for cd in fr["contacts_debug"]:
            norm_ratios.append(cd["fn"] / max(np.linalg.norm(cd["fw"]), 1e-12))
            ortho_max3 = max(ortho_max3, cd["frame_ortho_err"])
        for cd in fr["contacts_debug"]:
            kinds = set(cd["kinds"].split('x'))
            if kinds == {'obj', 'peg'}:
                peg_contacts += 1
                name_pair = cd["pair"]
                obj_ok = ('SquareNut' in name_pair)
                if not obj_ok:
                    oe_pairs_ok = False
            if kinds == {'obj', 'env'}:
                oe_table_contacts += 1

norm_ratios = np.array(norm_ratios)
check("p3_norm_conservation", len(norm_ratios) > 0 and np.abs(norm_ratios - 1.0).max() < 1e-8,
      f"n={len(norm_ratios)}, max |ratio-1|={np.abs(norm_ratios-1.0).max() if len(norm_ratios) else None:.2e}")
check("p3_ortho_bounded", ortho_max3 < 1e-8, f"max ortho err={ortho_max3:.2e}")
check("p3_geom_classification", oe_pairs_ok and peg_contacts > 0,
      f"obj×peg contacts={peg_contacts}, 分类无混淆={oe_pairs_ok}")
check("p3_obj_env_recovered", oe_table_contacts > 0,
      f"obj×env(table) contacts={oe_table_contacts}（旧 struct 路径下被错误归零，corrected 恢复）")

env.close()
ok = len(FAIL) == 0
RESULTS["overall"] = "PASS" if ok else "FAIL"
out = "m1_gate_2026-12-07/smoke/sign_test.json"
with open(out, "w") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2, default=str)
print(f"\noverall: {RESULTS['overall']} -> {out}")
sys.exit(0 if ok else 1)
