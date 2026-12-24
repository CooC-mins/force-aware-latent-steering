#!/usr/bin/env python3
"""Rung1RepulsiveLatentSwitcher 纯逻辑单测（CPU，无仿真）。

覆盖 DeepSeek Step-3 审查要求的四项修正：
  1. 熔断：连续 max_fails 次无下潜 → exhausted，select_latent 返回 None；
  2. fail_memory 口径一致：记忆裁剪与余弦排斥同参数；
  3. 保持语义：hold_chunks=2 内下潜 >= sink_thresh → 保留同一 w；
  4. RNG 独立：make_rng 确定复现、且不消耗 numpy 全局流。
"""
import os, sys
sys.path.insert(0, "/data/coding/dsrl")
import numpy as np
from src.steer_comply import Rung1RepulsiveLatentSwitcher

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{PASS if cond else FAIL}] {name} {detail}")


# --- 1. 首次调用：半径 r 球面 ---
sw = Rung1RepulsiveLatentSwitcher()
rng = Rung1RepulsiveLatentSwitcher.make_rng(1, 79500)
w0 = sw.select_latent(0.8, rng)
check("first_call_radius", w0 is not None and abs(np.linalg.norm(w0) - 2.0) < 1e-5,
      f"|w|={np.linalg.norm(w0):.6f}")

# --- 2. 下潜保持：hold_chunks=2 内 sink>=2mm → 同一 w ---
w1 = sw.select_latent(0.799, rng)          # hold_count=2
w2 = sw.select_latent(0.7975, rng)         # 触发判定：0.8-0.7975=2.5mm >= 2mm → 保持
check("sink_keeps_w", np.array_equal(w1, w0) and np.array_equal(w2, w0))

# --- 3. 无下潜切换 + 余弦排斥 ---
sw2 = Rung1RepulsiveLatentSwitcher()
rng2 = Rung1RepulsiveLatentSwitcher.make_rng(2, 79501)
w_a = sw2.select_latent(0.8, rng2)
sw2.select_latent(0.8, rng2)               # hold_count=2
w_b = sw2.select_latent(0.8, rng2)         # 无下潜 → 记失败方向并切换
cos_ab = float(np.dot(w_a, w_b) / (np.linalg.norm(w_a) * np.linalg.norm(w_b)))
check("switch_on_stall", not np.array_equal(w_a, w_b) and sw2.n_fails == 1,
      f"n_fails={sw2.n_fails}")
check("cos_repulsion", cos_ab < 0.2 + 1e-6, f"cos={cos_ab:.4f}")

# --- 4. 熔断：max_fails=3，持续无下潜 → exhausted ---
sw3 = Rung1RepulsiveLatentSwitcher(max_fails=3)
rng3 = Rung1RepulsiveLatentSwitcher.make_rng(3, 79502)
got_none_at = None
for t in range(1, 40):
    w = sw3.select_latent(0.8, rng3)
    if w is None and got_none_at is None:
        got_none_at = t
check("breaker_exhausts", sw3.exhausted and got_none_at is not None
      and sw3.n_fails == 3, f"none_at_t={got_none_at}, n_fails={sw3.n_fails}")
check("breaker_sticky", sw3.select_latent(0.7, rng3) is None)
sw3.reset()
check("reset_clears", not sw3.exhausted and sw3.n_fails == 0
      and sw3.select_latent(0.8, rng3) is not None)

# --- 5. fail_memory 裁剪 ---
sw4 = Rung1RepulsiveLatentSwitcher(fail_memory=2, max_fails=100)
rng4 = Rung1RepulsiveLatentSwitcher.make_rng(4, 79503)
for t in range(30):
    sw4.select_latent(0.8, rng4)
check("fail_memory_trim", sw4.n_fails == 2, f"n_fails={sw4.n_fails}")

# --- 6. RNG 独立性：同参复现 + 不动全局流 ---
r1 = Rung1RepulsiveLatentSwitcher.make_rng(1, 79500)
r2 = Rung1RepulsiveLatentSwitcher.make_rng(1, 79500)
check("rng_deterministic", np.array_equal(r1.normal(size=28), r2.normal(size=28)))
np.random.seed(12345)
before = np.random.rand(4)
np.random.seed(12345)
_ = Rung1RepulsiveLatentSwitcher.make_rng(9, 79509).normal(size=28)
after = np.random.rand(4)
check("rng_no_global_consumption", np.array_equal(before, after))

# --- 7. 不同 salt 产生不同流 ---
ra = Rung1RepulsiveLatentSwitcher.make_rng(1, 79500, salt="v2_rung1_v1")
rb = Rung1RepulsiveLatentSwitcher.make_rng(1, 79500, salt="v2_snap_collect_v1")
check("salt_separation", not np.array_equal(ra.normal(size=28), rb.normal(size=28)))

n_fail = sum(1 for _, ok, _ in results if not ok)
print(f"\n== {len(results) - n_fail}/{len(results)} PASS ==")
sys.exit(1 if n_fail else 0)
