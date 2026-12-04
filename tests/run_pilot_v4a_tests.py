#!/usr/bin/env python3
"""Pilot v4a 启动前回归测试（零依赖 plain-assert）。

覆盖指挥部预注册收紧 6 条中可单测的部分：
1. seeds 三段不相交（eval 60000–60099 / warmup 61000–61099 / train 62000+）；
2. 固定验证集：episode 级 20%、不跨 train/val、冻结语义；
3. recency FIFO cap 800；
4. critic 固定步数 minibatch（步数与缓冲大小无关）；
5. FTI 振幅公式 A=max−min，v3 基线数 A=10.4，通过线 ≤5.2，辅判据 7.22；
6. exact-FTI 标签复算 + 防泄漏（v4a 模块复算）。

运行：/data/miniconda/envs/dsrl/bin/python tests/run_pilot_v4a_tests.py
"""
import os, sys
sys.path.insert(0, "/data/coding/dsrl")
os.chdir("/data/coding/dsrl")
import numpy as np
import torch

from steering.pilot_v4a_run import (remaining_fti_labels, pack_episodes, amplitude_A,
                                    select_val_episodes, apply_fifo_cap, train_critic_minibatch,
                                    DT, EVAL_SEEDS, WARMUP_SEEDS, TRAIN_SEED_BASE, N_ITERS, TRAIN_EPS,
                                    BUFFER_CAP_EPS, A_V3, A_PASS, FTI_SPIKE_AUX,
                                    CRITIC_STEPS_PER_ITER)
from steering.cost_critic import CostCritic

PASS = []


def report(name):
    PASS.append(name)
    print(f"[PASS] {name}", flush=True)


def make_ep(ep_seed, n_chunks, act, oe_fill):
    rng = np.random.default_rng(ep_seed)
    return [{"obs": rng.standard_normal(23),
             "base_noise": rng.standard_normal(28),
             "delta_used": rng.standard_normal(28) * 0.01,
             "oe_sum_steps": np.full(act, oe_fill[i], dtype=np.float64),
             "c_chunk": float(oe_fill[i]), "ep_seed": int(ep_seed)}
            for i in range(n_chunks)]


def test_seed_segments_disjoint():
    eval_set = set(EVAL_SEEDS)
    warm_set = set(WARMUP_SEEDS)
    train_set = {TRAIN_SEED_BASE + (it - 1) * TRAIN_EPS + j
                 for it in range(1, N_ITERS + 1) for j in range(TRAIN_EPS)}
    assert eval_set.isdisjoint(warm_set) and eval_set.isdisjoint(train_set)
    assert warm_set.isdisjoint(train_set)
    assert eval_set == set(range(60000, 60100)) and warm_set == set(range(61000, 61100))
    assert min(train_set) >= 62000
    report("seed_segments_disjoint")


def test_frozen_val_split():
    pool = list(range(61000, 61100)) + list(range(62000, 62050))   # warmup + iter1
    val = select_val_episodes(pool)
    assert len(val) == 30 and len(val) / len(pool) == 0.2          # 恰好 20%
    assert set(val).issubset(set(pool))
    assert set(val) == {s for s in pool if s % 5 == 0}
    # 后续 iter 的 episode 只进 train：62050+ 不在 val 候选池
    later = list(range(62050, 62100))
    assert set(select_val_episodes(pool)).isdisjoint(set(later))
    report("frozen_val_episode_level")


def test_fifo_cap():
    buffer = [make_ep(70000 + i, 2, 4, np.zeros(2)) for i in range(900)]
    buffer, dropped = apply_fifo_cap(buffer, BUFFER_CAP_EPS)
    assert dropped == 100 and len(buffer) == 800
    # recency：保留的是最新的 800 个（seed 70100–70899）
    assert buffer[0][0]["ep_seed"] == 70100 and buffer[-1][0]["ep_seed"] == 70899
    report("fifo_cap_recency")


def test_fixed_minibatch_critic():
    torch.manual_seed(0)
    cc = CostCritic()
    n = 5000
    obs = torch.randn(n, 23); nu = torch.randn(n, 28); lb = torch.randn(n) * 3.0
    opt = torch.optim.Adam(cc.parameters(), lr=1e-4)
    losses = train_critic_minibatch(cc, obs, nu, lb, steps=17, mb=64, opt=opt)
    assert len(losses) == 17 and all(np.isfinite(losses))
    # 步数与缓冲大小无关：同样的 steps 在 n=100 上也恰好执行 steps 次
    losses2 = train_critic_minibatch(cc, obs[:100], nu[:100], lb[:100], steps=17, mb=64, opt=opt)
    assert len(losses2) == 17
    # 写死整数：v4a = 2 × v3(200)
    assert CRITIC_STEPS_PER_ITER == 400 and isinstance(CRITIC_STEPS_PER_ITER, int)
    report("fixed_minibatch_critic_steps")


def test_amplitude_formula():
    v3_hist = [3.417, 13.798, 5.348, 8.278]
    a = amplitude_A(v3_hist)
    assert abs(a - (13.798 - 3.417)) < 1e-9 and abs(a - 10.381) < 1e-3
    assert A_V3 == 10.4 and A_PASS == 5.2 and FTI_SPIKE_AUX == 7.22
    assert amplitude_A([3.0, 4.0]) == 1.0 and amplitude_A([]) == 0.0
    report("amplitude_formula_and_thresholds")


def test_exact_label_and_no_leakage_v4a():
    n_chunks, act = 100, 4
    oe_fill = np.random.default_rng(0).random(n_chunks) * 2.0
    ep = make_ep(123, n_chunks, act, oe_fill)
    labels = remaining_fti_labels(ep)
    oe = np.repeat(oe_fill, act)
    expect = np.array([oe[t * act:].sum() * DT for t in range(n_chunks)])
    assert np.allclose(labels, expect, atol=1e-12)
    # 泄漏：改未来 chunk5 的力 → 输入逐位不变，标签变
    oe_a = np.zeros(n_chunks)
    oe_b = np.zeros(n_chunks); oe_b[5] = 9.9
    ep_a = make_ep(7, n_chunks, act, oe_a)
    ep_b = make_ep(7, n_chunks, act, oe_b)
    obs_a, nu_a, lb_a = pack_episodes([ep_a], "cpu")
    obs_b, nu_b, lb_b = pack_episodes([ep_b], "cpu")
    assert torch.equal(obs_a, obs_b) and torch.equal(nu_a, nu_b)
    assert not torch.equal(lb_a, lb_b) and torch.equal(lb_a[6:], lb_b[6:])
    assert CostCritic().net[0].in_features == 51
    report("exact_label_no_leakage_v4a")


def main():
    test_seed_segments_disjoint()
    test_frozen_val_split()
    test_fifo_cap()
    test_fixed_minibatch_critic()
    test_amplitude_formula()
    test_exact_label_and_no_leakage_v4a()
    print(f"\n[ALL PASS] {len(PASS)} pilot-v4a preflight tests")


if __name__ == "__main__":
    main()
