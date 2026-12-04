#!/usr/bin/env python3
"""Gate 1 滤波器单测（执行单 05 §四.单测 6 项）。
用法：python gate1_filter_tests.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
from gate1_filters import ForceStopFilter, ForceDampFilter

RESULTS = []
def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

THRS = [21, 39, 50, 98]

# ---- 纯函数单测 ----
a_test = np.array([0.5, -0.3, 0.8, 0.1, 0.0, -0.2, 1.0])

# 1. 无接触时不得修改动作
for F in (ForceStopFilter, ForceDampFilter):
    for T in THRS:
        a2, info = F(T).apply(a_test, 0.0)
        check(f"1.无接触不改动作 {F.__name__}@{T}", np.array_equal(a2, a_test) and not info["intervened"])

# 2. 超阈值必须产生非零干预
for F in (ForceStopFilter, ForceDampFilter):
    f = F(39)
    a2, info = f.apply(a_test, 100.0)
    check(f"2.超阈值非零干预 {F.__name__}", info["intervened"] and info["diff_norm"] > 0,
          f"diff_norm={info['diff_norm']:.3f}")
    check(f"2b.grip维不修改 {F.__name__}", a2[6] == a_test[6])
a2, info = ForceStopFilter(39).apply(a_test, 100.0)
check("2c.ForceStop 位姿清零", np.all(a2[:6] == 0))
a2, info = ForceDampFilter(39).apply(a_test, 78.0)
check("2d.ForceDamp 按 T/F 衰减", np.allclose(a2[:6], a_test[:6] * 0.5), f"scale={info.get('scale')}")

# 3. 同状态同阈值可重复
for F in (ForceStopFilter, ForceDampFilter):
    r1 = F(50).apply(a_test, 60.0)
    r2 = F(50).apply(a_test, 60.0)
    check(f"3.确定性 {F.__name__}", np.array_equal(r1[0], r2[0]) and r1[1] == r2[1])

# 4. 四个阈值正确触发（force=30 只触发 T=21；force=120 触发全部；force=10 不触发）
for force, expect in [(10.0, []), (30.0, [21]), (45.0, [21, 39]), (75.0, [21, 39, 50]), (120.0, THRS)]:
    for F in (ForceStopFilter, ForceDampFilter):
        fired = [T for T in THRS if F(T).apply(a_test, force)[1]["intervened"]]
        check(f"4.触发模式 {F.__name__} force={force}", fired == expect, f"fired={fired}")

# 5/6. 环境集成：hold/zero 动作协议
import hydra, math
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)
from env_utils import make_robomimic_env

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def env_tests(cfg):
    OmegaConf.resolve(cfg)
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    rob = e.robots[0]
    env.reset(seed=123)
    stopper = ForceStopFilter(0.0)   # T=0 → 任何力都触发；持续干预 → 动作被清零
    # 注意：wrapper 链 reset 后 OSC goal 为构造时的陈旧值，零增量前 40 步存在向陈旧 goal 的
    # 一次性暂态漂移（实测 ~25mm），goal 同步后 hold 才稳定——先预热再测 hold 语义
    for _ in range(40):
        env.step(np.zeros(7))
    p0 = e.sim.data.site_xpos[rob.eef_site_id].copy()
    a = np.array([0.5, -0.3, 0.8, 0.1, 0.0, -0.2, 0.0])
    for _ in range(20):
        a2, info = stopper.apply(a, force=1.0)
        env.step(a2)
    p1 = e.sim.data.site_xpos[rob.eef_site_id].copy()
    disp = float(np.linalg.norm(p1 - p0))
    check("5.hold语义=近零位移(goal同步后)", disp < 0.01, f"20步位移={disp*1000:.3f}mm")
    # 6. 干预不破坏 reset/step 协议
    ok = True
    try:
        obs = env.reset(seed=456)
        for _ in range(10):
            env.step(np.zeros(7))
        obs2 = env.reset(seed=789)
        env.step(a)
    except Exception as ex:
        ok = False
        print("  exception:", ex)
    check("6.hold/reset/step 协议完整", ok)
    env.close()

env_tests()
n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
print(f"\n==== 单测汇总: {len(RESULTS)-n_fail}/{len(RESULTS)} PASS ====")
sys.exit(1 if n_fail else 0)
