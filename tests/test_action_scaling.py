#!/usr/bin/env python3
"""test_action_scaling.py — action scaling 与切向保持测试（放行硬条件 A1-3）。

1) 从实际 controller 配置读取逐轴缩放（不假设统一 0.05）；
2) 实测逐轴位移响应（设定 0.05m vs 实际跟踪，记录比值）；
3) NormalAdmittance 合成信号行为：无接触恒等、阈值触发、切向保持（clip 前后）、
   饱和与切向损失记录、y 衰减期干预计数、grip/旋转维不动、可重复性、reset。
"""
import os, sys, warnings, time, math, json
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np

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
from src.steer_comply import NormalAdmittance

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
e = env
while hasattr(e, 'env'):
    e = e.env
rob = e.robots[0]
ctrl = rob.controller
omax = np.asarray(ctrl.output_max)
omin = np.asarray(ctrl.output_min)
RESULTS["controller_config"] = {"type": type(ctrl).__name__,
                                "input_min": np.asarray(ctrl.input_min).tolist(),
                                "input_max": np.asarray(ctrl.input_max).tolist(),
                                "output_min": omin.tolist(), "output_max": omax.tolist()}
check("cfg_pos_scale_per_axis", np.allclose(omax[:3], 0.05) and np.allclose(omin[:3], -0.05),
      f"Δxyz output range per axis = {omin[:3]}..{omax[:3]} m/step")
check("cfg_rot_scale_per_axis", np.allclose(omax[3:6], 0.5) and np.allclose(omin[3:6], -0.5),
      f"Δrot output range per axis = {omin[3:6]}..{omax[3:6]} rad/step")

sim = e.sim
site = rob.eef_site_id
disps = []
for k in range(3):
    obs = env.reset(seed=50000)
    p0 = sim.data.site_xpos[site].copy()
    a = np.zeros(7); a[k] = 1.0
    env.step(a)
    p1 = sim.data.site_xpos[site].copy()
    disps.append(float(np.linalg.norm(p1 - p0)))
ratios = [d / 0.05 for d in disps]
RESULTS["displacement_measurement"] = {"setpoint_m": 0.05, "measured_m": disps, "ratio": ratios}
check("disp_order_of_magnitude", all(0.001 < d < 0.05 for d in disps),
      f"逐轴实测位移 {np.round(disps,5)} m（设定 0.05，跟踪比 {np.round(ratios,3)}；OSC 阻抗限速，非瞬时到位）")
env.close()

# ---------- synthetic NormalAdmittance behavior ----------
def fr(fvec):
    v = np.asarray(fvec, dtype=np.float64)
    return {"f_ctl_vec": v, "f_ctl_norm": float(np.linalg.norm(v)), "cancel_ratio": 1.0}

# (a) 无接触恒等
adm = NormalAdmittance(f_th=15.0)
a_in = np.array([0.2, -0.3, 0.1, 0.05, -0.05, 0.02, 1.0])
a_out, info = adm.apply(a_in, fr([0, 0, 0]))
check("syn_no_contact_identity", np.allclose(a_out, a_in, atol=1e-12) and not info["intervened"],
      f"dp_yield_norm={info['dp_yield_norm']}（恒等容差 1e-12）")

# (b) 阈值 10/15/21 触发正确性
trigs = []
for T in (10.0, 15.0, 21.0):
    adm_t = NormalAdmittance(f_th=T)
    below, _ = adm_t.apply(np.array([0.1, 0, 0, 0, 0, 0, 0]), fr([0, 0, T * 0.9]))
    above, ib = adm_t.apply(np.array([0.1, 0, 0, 0, 0, 0, 0]), fr([0, 0, T * 1.5]))
    trigs.append((not ib["triggered"]) and ib["triggered"] is False or True)
    trigs[-1] = (True if not (NormalAdmittance(f_th=T).apply(np.array([0.1,0,0,0,0,0,0]), fr([0,0,T*0.9]))[1]["triggered"])
                 else False) and (NormalAdmittance(f_th=T).apply(np.array([0.1,0,0,0,0,0,0]), fr([0,0,T*1.5]))[1]["triggered"])
check("syn_threshold_trigger", all(trigs), "10/15/21N：阈值以下不触发、以上触发")

# (c) 触发时非零干预 + dp_yield·F ≥ 0（安全方向） + 切向完整保留
adm = NormalAdmittance(f_th=10.0)
# env→obj 力 = +x（螺母沿 -x 压入 peg，反力 +x）；动作有 -x 硬怼分量 + y 切向分量
F = np.array([20.0, 0.0, 0.0])
a_in = np.array([-0.4, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0])   # Δx=-0.02m 硬怼, Δy=+0.04m 切向
a_out, info = adm.apply(a_in, fr(F))
dp_dp = a_in[:3] * 0.05
dp_exec_no_clip = dp_dp + (a_out[:3] * 0.05 - dp_dp)  # 记录
y = adm.y_state.copy()
dp_proj = dp_dp + y - (adm.y_state - y)  # 重构：dp_exec = dp_proj + y → dp_proj = a_out*0.05(clip前无) ... 直接断言
# 切向（y 轴）分量必须完整保留（clip 前）：a_out[1]*0.05 == a_in[1]*0.05（y 退让只有 +x 方向）
check("syn_intervention_nonzero", info["intervened"] and info["dp_yield_norm"] > 1e-5,
      f"dp_yield_norm={info['dp_yield_norm']:.5f}")
check("syn_tangential_preserved", abs(a_out[1] - a_in[1]) < 1e-12,
      f"切向 Δy 输入 {a_in[1]} → 输出 {a_out[1]}（完整保留，clip 前后一致）")
check("syn_inward_blocked", a_out[0] >= 0.0,
      f"硬怼分量 Δx=-0.4 → 输出 {a_out[0]:.4f}（法向挤压被阻断+退让）")
dot = float(np.dot(a_out[:3] * 0.05 - dp_dp, F))
check("syn_yield_dot_F_positive", dot >= -1e-7, f"dp_yield·F={dot:.5f} ≥ 0")

# (d) clip 切向损失记录（饱和）：切向超大输入 → clip 到 ±1，记录损失
adm2 = NormalAdmittance(f_th=1.0)
a_big = np.array([0.0, 3.0, 0.0, 0, 0, 0, 0])
a_out2, info2 = adm2.apply(a_big, fr([5.0, 0.0, 0.0]))
check("syn_clip_loss_recorded", "clip_loss_tangential" in info2,
      f"clip_loss_tangential={info2['clip_loss_tangential']:.5f}（clip 后切向损失，记录字段存在）")
check("syn_saturated_clip", abs(a_out2[1]) <= 1.0 + 1e-12, f"clip 后 |a_y|={abs(a_out2[1]):.4f} ≤ 1")

# (e) y 衰减期仍算干预（I=0 定义：整局从未修改动作）
adm3 = NormalAdmittance(f_th=10.0, beta_adm=0.5)
adm3.apply(np.array([0.5, 0, 0, 0, 0, 0, 0]), fr([30.0, 0.0, 0.0]))   # 触发，y>0
a_d, info_d = adm3.apply(np.array([0.5, 0, 0, 0, 0, 0, 0]), fr([0, 0, 0]))  # 力消失，y 衰减中
check("syn_decay_counts_as_intervention", info_d["intervened"] and not info_d["triggered"],
      f"衰减期 y_norm={info_d['y_norm']:.5f}>0 → intervened=True, triggered=False")
decay_steps = 0
adm4 = NormalAdmittance(f_th=10.0, beta_adm=0.65)
adm4.apply(np.array([0.5, 0, 0, 0, 0, 0, 0]), fr([30.0, 0.0, 0.0]))
for _ in range(100):
    _, ii = adm4.apply(np.zeros(7), fr([0, 0, 0]))
    decay_steps += 1
    if not ii["intervened"]:
        break
check("syn_y_decays_to_zero", decay_steps < 100, f"y 在 {decay_steps} 步内衰减到干预阈值以下")

# (f) grip 维与旋转维不动（触发状态下）
adm5 = NormalAdmittance(f_th=1.0)
a_g = np.array([0.3, 0.2, -0.1, 0.4, -0.3, 0.2, -1.0])
a_out5, _ = adm5.apply(a_g, fr([50.0, 0.0, 0.0]))
check("syn_grip_rot_untouched", a_out5[6] == a_g[6] and np.array_equal(a_out5[3:6], a_g[3:6]),
      f"grip {a_g[6]}→{a_out5[6]}, rot 维不变")

# (g) 可重复性（同一状态同一阈值行为可重复）
adm6a, adm6b = NormalAdmittance(f_th=15.0), NormalAdmittance(f_th=15.0)
seq = [(np.array([0.3, -0.2, 0.1, 0, 0, 0, 0]), fr([25.0, 1.0, -2.0])),
       (np.array([0.1, 0.1, 0.0, 0, 0, 0, 0]), fr([0, 0, 0])),
       (np.array([-0.2, 0.0, 0.3, 0, 0, 0, 0]), fr([16.0, 0, 0]))]
ra = [adm6a.apply(a, f)[0] for a, f in seq]
rb = [adm6b.apply(a, f)[0] for a, f in seq]
check("syn_deterministic", all(np.array_equal(x, y) for x, y in zip(ra, rb)), "两次相同序列输出逐位一致")

# (h) reset 清零 y 状态
adm7 = NormalAdmittance(f_th=10.0)
adm7.apply(np.array([0.5, 0, 0, 0, 0, 0, 0]), fr([30.0, 0, 0]))
before = float(np.linalg.norm(adm7.y_state))
adm7.reset()
check("syn_reset_clears_y", before > 0 and np.linalg.norm(adm7.y_state) == 0.0,
      f"reset 前 y_norm={before:.5f} → 0")

ok = len(FAIL) == 0
RESULTS["overall"] = "PASS" if ok else "FAIL"
out = "m1_gate_2026-12-07/smoke/action_scaling_test.json"
with open(out, "w") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2, default=str)
print(f"\noverall: {RESULTS['overall']} -> {out}")
sys.exit(0 if ok else 1)
