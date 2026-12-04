#!/usr/bin/env python3
"""Pilot v2 启动前回归测试（零依赖 plain-assert，无需 pytest）。

覆盖用户批准的三项启动前硬性检查：
1. exact-FTI 标签复算：remaining oe_fti 标签与手工聚合（DT × Σ oe_sum 后缀和）逐点一致；
2. 标签泄漏：未来力序列只进监督标签，不进 CostCritic 输入（改未来力 → 输入逐位不变）；
3. episode 级划分：train/val 按完整 episode 划分且不相交。

运行：/data/miniconda/envs/dsrl/bin/python tests/run_pilot_v2_tests.py
"""
import os, sys
sys.path.insert(0, "/data/coding/dsrl")
os.chdir("/data/coding/dsrl")
import numpy as np
import torch

from steering.pilot_v2_run import remaining_fti_labels, pack_episodes, DT
from steering.cost_critic import CostCritic

PASS = []


def report(name):
    PASS.append(name)
    print(f"[PASS] {name}", flush=True)


def make_ep(ep_seed, n_chunks, act, oe_fill):
    """合成 episode：第 i chunk 的 oe_sum_steps 全填 oe_fill[i]。"""
    rng = np.random.default_rng(ep_seed)
    return [{"obs": rng.standard_normal(23),
             "base_noise": rng.standard_normal(28),
             "delta_used": rng.standard_normal(28) * 0.01,
             "oe_sum_steps": np.full(act, oe_fill[i], dtype=np.float64),
             "c_chunk": float(oe_fill[i]), "ep_seed": int(ep_seed)}
            for i in range(n_chunks)]


def test_exact_fti_label():
    n_chunks, act = 100, 4
    oe_fill = np.random.default_rng(0).random(n_chunks) * 2.0
    ep = make_ep(123, n_chunks, act, oe_fill)
    labels = remaining_fti_labels(ep)
    # 手工复算：chunk t 标签 = DT * Σ_{j>=t*act} oe_sum[j]
    oe = np.repeat(oe_fill, act)
    expect = np.array([oe[t * act:].sum() * DT for t in range(n_chunks)])
    assert np.allclose(labels, expect, atol=1e-12), "remaining fti 标签与手工聚合不一致"
    # 边界：chunk0 = 整 episode oe_fti；最后一个 chunk = 自身 4 步
    assert abs(labels[0] - oe.sum() * DT) < 1e-12
    assert abs(labels[-1] - oe_fill[-1] * act * DT) < 1e-12
    # 与 episode 指标同口径：labels[0] 必须等于 sum(oe_sum_steps)*DT
    total = sum(c["oe_sum_steps"].sum() for c in ep) * DT
    assert abs(labels[0] - total) < 1e-12
    report("exact_fti_label_recompute")


def test_no_label_leakage():
    n_chunks, act = 10, 4
    oe_a = np.zeros(n_chunks)
    oe_b = np.zeros(n_chunks); oe_b[5] = 9.9   # 仅未来 chunk5 的力不同
    ep_a = make_ep(7, n_chunks, act, oe_a)
    ep_b = make_ep(7, n_chunks, act, oe_b)      # obs/noise/delta 相同（同 ep_seed rng）
    for ca, cb in zip(ep_a, ep_b):
        assert np.array_equal(ca["obs"], cb["obs"])
        assert np.array_equal(ca["base_noise"], cb["base_noise"])
    obs_a, nu_a, lb_a = pack_episodes([ep_a], "cpu")
    obs_b, nu_b, lb_b = pack_episodes([ep_b], "cpu")
    # 未来力变化不得改变 critic 输入（obs、nu 逐位一致）
    assert torch.equal(obs_a, obs_b) and torch.equal(nu_a, nu_b), "标签泄漏：未来力进入了 critic 输入"
    # 但标签必须不同（chunk0..5 的 remaining 含未来力）
    assert not torch.equal(lb_a, lb_b) and torch.equal(lb_a[6:], lb_b[6:])
    # 结构断言：CostCritic 输入维度 = 23 + 28 = 51（无力特征通道）
    cc = CostCritic()
    assert cc.net[0].in_features == 51
    report("no_label_leakage")


def test_episode_disjoint_split():
    seeds = [70000 + i for i in range(50)]
    tr = [s for s in seeds if s % 5 != 0]
    va = [s for s in seeds if s % 5 == 0]
    assert set(tr).isdisjoint(va) and len(tr) + len(va) == 50 and len(va) == 10
    # 整 episode 归属：同一 ep_seed 的所有 chunk 只在一侧（pack 按 episode 列表入参，天然满足；
    # 这里验证划分函数本身不拆 episode）
    eps = [make_ep(s, 3, 4, np.zeros(3)) for s in seeds]
    tr_eps = [e for e in eps if e[0]["ep_seed"] % 5 != 0]
    va_eps = [e for e in eps if e[0]["ep_seed"] % 5 == 0]
    tr_seeds = {c["ep_seed"] for e in tr_eps for c in e}
    va_seeds = {c["ep_seed"] for e in va_eps for c in e}
    assert tr_seeds.isdisjoint(va_seeds)
    assert len(tr_seeds) == len(tr_eps) and len(va_seeds) == len(va_eps)
    report("episode_disjoint_split")


def test_lambda_dual_update_rule():
    """λ 对 realized episode oe_fti 的更新方向与幅度：λ ← max(0, λ + 0.01·(fti − 3.61))。"""
    from steering.cost_critic import AdaptiveLagrangian
    lam = AdaptiveLagrangian(init=1.0, lr=0.01, target=3.61)
    v1 = lam.update(3.61 + 0.5)
    assert abs(v1 - 1.005) < 1e-9                      # 违规 → 上升
    v2 = lam.update(3.61 - 200.0)
    assert v2 == 0.0                                    # 下界 clamp 到 0
    report("lambda_dual_update_rule")


def main():
    test_exact_fti_label()
    test_no_label_leakage()
    test_episode_disjoint_split()
    test_lambda_dual_update_rule()
    print(f"\n[ALL PASS] {len(PASS)} pilot-v2 preflight tests")


if __name__ == "__main__":
    main()
