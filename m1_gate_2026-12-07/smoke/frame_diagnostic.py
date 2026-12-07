#!/usr/bin/env python3
"""M1 frame 诊断（一次性收敛）：按指挥部最小对照表输出。

对照两列：robosuite 实际环境路径 vs 纯 mujoco probe；
并交叉验证：robosuite wrapped sim.data.contact vs raw_data.contact、
视图生命周期（stale view）、正交性/det(R)、已知下压方向、efc_force 独立解码。
"""
import os, sys, warnings, time, math
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import mujoco

OUT = {}

def ortho_det(frame9):
    R = np.asarray(frame9, dtype=np.float64).reshape(3, 3)
    err = float(np.linalg.norm(R @ R.T - np.eye(3)))
    det = float(np.linalg.det(R))
    finite = bool(np.isfinite(R).all())
    return err, det, finite

# ---------- env setup ----------
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
e = env
while hasattr(e, 'env'):
    e = e.env
sim = e.sim
raw_model, raw_data = sim.model._model, sim.data._data
geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]

def kind(gname):
    if gname is None: return 'peg'
    if gname.startswith('gripper0'): return 'gripper'
    if gname.startswith('SquareNut'): return 'obj'
    if gname.startswith('RoundNut'): return 'roundnut'
    if gname in ('table_collision', 'floor') or (gname and gname.startswith('mount0')): return 'env'
    if gname.startswith('robot0'): return 'robot'
    return 'othergeom'

obs = env.reset(seed=50000)
q = sim.data.qpos.copy(); q[9] += 0.01; sim.data.qpos[:] = q; sim.forward()
obs = env.step(np.zeros(7))[0]
a = np.zeros(7); a[2] = -1.0
for s in range(30):
    env.step(a)

print("== 0. MuJoCo version & interpreter ==")
print("mujoco version:", mujoco.__version__, "| python:", sys.executable)

ncon = sim.data.ncon
print(f"\n== 1. robosuite env: ncon={ncon} ==")
rows = []
stale_views = []
for i in range(ncon):
    cw = sim.data.contact[i]           # robosuite wrapped contact
    cr = raw_data.contact[i]           # raw mujoco MjData contact
    res = np.zeros(6)
    mujoco.mj_contactForce(raw_model, raw_data, i, res)
    loc = res[:3].copy()
    fw_w = cw.frame.reshape(3, 3).copy()          # immediate copy (wrapped)
    fr_r = cr.frame.reshape(3, 3).copy()          # immediate copy (raw)
    pos_w = np.array(cw.pos).copy()
    pos_r = np.array(cr.pos).copy()
    e1, d1, f1 = ortho_det(fw_w)
    e2, d2, f2 = ortho_det(fr_r)
    same_frame = bool(np.array_equal(fw_w, fr_r))
    g1, g2 = geom_names[cw.geom1], geom_names[cw.geom2]
    k1, k2 = kind(g1), kind(g2)
    fw_vec = fw_w.T.copy() @ loc                    # wrapped-path world force
    fr_vec = fr_r.T @ loc                           # raw-path world force
    stale_views.append((i, cw.frame))               # keep views for stale test
    rows.append(dict(i=i, pair=f"{g1}x{g2}", kinds=f"{k1}x{k2}",
                     ortho_w=e1, det_w=d1, finite_w=f1,
                     ortho_r=e2, det_r=d2, finite_r=f2,
                     same_frame=same_frame,
                     pos_w_finite=bool(np.isfinite(pos_w).all()),
                     loc_norm=float(np.linalg.norm(loc)),
                     fw_norm=float(np.linalg.norm(fw_vec)),
                     fr_norm=float(np.linalg.norm(fr_vec)),
                     fw_vec=np.round(fw_vec, 3), fr_vec=np.round(fr_vec, 3)))
    print(f"[{i}] {g1} x {g2} ({k1}x{k2})")
    print(f"    wrapped frame ortho={e1:.3e} det={d1:.3f} finite={f1} | raw frame ortho={e2:.3e} det={d2:.3f} finite={f2} | same={same_frame}")
    print(f"    pos wrapped finite={bool(np.isfinite(pos_w).all())} raw finite={bool(np.isfinite(pos_r).all())}")
    print(f"    loc_norm={np.linalg.norm(loc):.4f}  wrapped_fw_norm={np.linalg.norm(fw_vec):.4f}  raw_fw_norm={np.linalg.norm(fr_vec):.4f}")
    print(f"    wrapped fw={np.round(fw_vec,3)}  raw fw={np.round(fr_vec,3)}  local={np.round(loc,3)}")

# ---------- stale view test ----------
print("\n== 2. stale view test (robosuite wrapped path) ==")
pre = [(i, np.array(v).copy()) for i, v in stale_views]
env.step(np.zeros(7))
changed = 0
for (i, v), (j, snap) in zip(stale_views, pre):
    now = np.array(v)
    if now.shape == snap.shape and not np.array_equal(now, snap):
        changed += 1
print(f"views that CHANGED after one extra env.step: {changed}/{len(stale_views)}  (=> c.frame is a LIVE view; must copy within same step)")

# ---------- known direction check (obj x env/table) ----------
print("\n== 3. known down-press direction (obj x env contacts, wrapped path) ==")
zs = []
for r in rows:
    kinds = r['kinds'].split('x')
    if set(kinds) == {'obj', 'env'} and r['loc_norm'] > 1.0:
        print(f"  [{r['i']}] {r['pair']} loc_norm={r['loc_norm']:.3f} fw={r['fw_vec']} fr={r['fr_vec']}")
        zs.append((r['fw_vec'][2], r['fr_vec'][2]))
if zs:
    wz = np.array([z[0] for z in zs]); rz = np.array([z[1] for z in zs])
    print(f"  mean wrapped Fz = {wz.mean():.3f} | mean raw Fz = {rz.mean():.3f}  (expect > +2N)")
else:
    print("  no obj x env contact with loc_norm>1N found in this probe state")

# ---------- pure mujoco box-on-plane probe ----------
print("\n== 4. pure mujoco probe (box on plane, immediate copy) ==")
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
print(f"pure mujoco ncon={d.ncon}")
for i in range(d.ncon):
    c = d.contact[i]
    res = np.zeros(6)
    mujoco.mj_contactForce(m, d, i, res)
    frame9 = np.array(c.frame).copy()
    e3, d3, f3 = ortho_det(frame9)
    fw = frame9.reshape(3, 3).T @ res[:3]
    print(f"  [{i}] frame9={np.round(frame9,3)}")
    print(f"      ortho={e3:.3e} det={d3:.3f} finite={f3} loc_norm={np.linalg.norm(res[:3]):.4f} fw_norm={np.linalg.norm(fw):.4f} fw={np.round(fw,3)}")
print("\ndone")
env.close()
