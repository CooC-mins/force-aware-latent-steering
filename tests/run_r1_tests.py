#!/usr/bin/env python3
"""R1 单元测试（执行单 §4.1 全部 6 条；零 pytest 依赖，与 tests/run_steering_m0_tests.py 同风格）。

运行：cd /data/coding/dsrl && /data/miniconda/envs/dsrl/bin/python tests/run_r1_tests.py
结果同时写入 r1_2026-12-05/unit_tests.json（供归档；R1_SMOKE=1 时写 r1_smoke 目录）。

§4.1 六条：
1. 注入前后 DP 权重逐位不变，Q 和三成员 critic 梯度步前后逐位不变。
2. 零残差初始化时 delta_used=0，且与 M0 基线路径一致（wrapper 输出逐位 == base policy）。
3. 投影后所有样本 ‖Δ‖ ≤ 0.25 + 1e-6。
4. 数据加载结果不含 v1；train/holdout 无 episode 交集；pre/post eval 数据不在训练池。
5. 训练 step 中 rollout 调用计数严格为零。
6. 同一配置和种子可复现；三成员预测、sigma_C 和 C_pess 形状及单位正确。
"""
import os, sys, json, time, traceback, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch

DEVICE = "cpu"          # 单测走 CPU，避免 GPU 非确定性影响逐位一致性断言（同 M0 测试约定）
OUTDIR = "r1_smoke_2026-12-05" if os.environ.get("R1_SMOKE") == "1" else "r1_2026-12-05"

import steering.r1_offline as R1
from steering.residual import ResidualSteering
from steering.cost_critic import CostCritic


def snapshot(mod):
    return {k: v.detach().clone() for k, v in mod.state_dict().items()}


def assert_bitwise_same(before, mod, name):
    after = mod.state_dict()
    assert set(before) == set(after)
    for k in before:
        assert torch.equal(before[k], after[k]), f"{name} 参数 {k} 被更新"


class DummyCriticNoise(torch.nn.Module):
    """模拟冻结双 Q 接口：critic_noise(obs, steered) -> (Q1, Q2)。仅用于无 ckpt 的快速路径。"""

    def __init__(self):
        super().__init__()
        self.q1 = torch.nn.Sequential(torch.nn.Linear(51, 64), torch.nn.ReLU(),
                                      torch.nn.Linear(64, 1))
        self.q2 = torch.nn.Sequential(torch.nn.Linear(51, 64), torch.nn.ReLU(),
                                      torch.nn.Linear(64, 1))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, obs, noise):
        x = torch.cat([obs, noise], dim=-1)
        return self.q1(x), self.q2(x)


# ---------- 测试 1：注入前后 DP 逐位不变；Q 和三成员 critic 梯度步前后逐位不变 ----------
def test1_freeze_bitwise():
    torch.manual_seed(0)
    t0 = time.time()
    model, wrapper, cfg = R1.load_frozen_q(device=DEVICE)
    dp = wrapper.base_policy                      # DiffusionEval（DP）
    members = [CostCritic(obs_dim=23, noise_dim=28, hidden=256).to(DEVICE) for _ in range(3)]
    for m in members:
        for p in m.parameters():
            p.requires_grad_(False)
    steering = wrapper.steering
    for p in steering.parameters():
        p.requires_grad_(True)

    snap_dp = snapshot(dp)
    snap_q = snapshot(model.critic_noise)
    snap_members = [snapshot(m) for m in members]

    # DP 注入前后（wrapper 调用 = 注入路径）逐位不变
    obs = torch.randn(2, 23)
    noise = torch.randn(2, 4, 7)
    _ = wrapper(obs, noise, return_numpy=False)
    assert_bitwise_same(snap_dp, dp, "DP(inject)")

    # 一个 steering 梯度步（合成数据）：Q 与三成员 critic 逐位不变
    obs_b = torch.randn(64, 23)
    bn_b = torch.randn(64, 28)
    R1.train_steering(steering, members, model.critic_noise, obs_b, bn_b,
                      steps=2, lr=3e-4, log_every=1)
    assert_bitwise_same(snap_dp, dp, "DP(gradstep)")
    assert_bitwise_same(snap_q, model.critic_noise, "Q(critic_noise)")
    for i, m in enumerate(members):
        assert_bitwise_same(snap_members[i], m, f"critic_member_{i}")
    # steering 确实被更新（零初始化末层应变为非零）
    assert steering.net[-1].weight.abs().sum() > 0 or steering.net[-1].bias.abs().sum() > 0
    return {"load_q_s": round(time.time() - t0, 1)}


# ---------- 测试 2：零残差初始化 Δ=0 且与 M0 基线路径逐位一致 ----------
def test2_zero_residual_m0_path():
    torch.manual_seed(1)
    model, wrapper, cfg = R1.load_frozen_q(device=DEVICE)
    steering = wrapper.steering                   # 零初始化（未经任何训练）
    obs = torch.randn(2, 23)
    delta = steering(obs)
    assert torch.equal(delta, torch.zeros_like(delta)), "零初始化 delta_used 不为 0"
    noise = torch.randn(2, 4, 7)
    # 基线路径：M0 基线 = base_policy(cond={state, noise_action=原始 noise})（不加 Δ）
    cond0 = {"state": obs, "noise_action": noise}
    with torch.no_grad():
        ref = wrapper.base_policy(cond=cond0, deterministic=True).trajectories.detach()
    out_steered = wrapper(obs, noise, return_numpy=False)
    assert torch.equal(ref, out_steered), "Δ=0 时 wrapper 输出与 M0 基线路径不逐位一致"
    assert torch.equal(wrapper.last_delta, torch.zeros(2, 4, 7)), "last_delta 非零"


# ---------- 测试 3：tr=0.25 投影后所有样本 ‖Δ‖≤0.25+1e-6 ----------
def test3_tr_projection():
    steering = ResidualSteering(obs_dim=23, noise_dim=28, hidden=128,
                                trust_region=R1.TR, mode="mlp")
    with torch.no_grad():                          # 人为放大 raw 输出触发投影
        steering.net[-1].weight.fill_(5.0)
        steering.net[-1].bias.fill_(1.0)
    obs = torch.randn(512, 23)
    d = steering(obs)
    dn = d.norm(dim=-1)
    assert bool((dn <= R1.TR + 1e-6).all()), f"投影后范数超 tr：max={dn.max()}"
    assert steering.last_stats["trunc_rate_batch"] == 1.0
    # 全 batch 混合尺度
    steering2 = ResidualSteering(obs_dim=23, noise_dim=28, hidden=8,
                                 trust_region=R1.TR, mode="mlp")
    with torch.no_grad():
        steering2.net[-1].weight.uniform_(-0.05, 3.0)
    d2 = steering2(torch.randn(1000, 23))
    assert bool((d2.norm(dim=-1) <= R1.TR + 1e-6).all())


# ---------- 测试 4：数据无 v1；train/holdout 无 episode 交集；eval seeds 不在池 ----------
def test4_data_leakage():
    pools = R1.load_pool()
    assign, split_man = R1.make_split(pools)
    checks = R1.leakage_checks(pools, assign)
    assert checks["all_pass"], f"防泄漏检查未过：{checks}"
    assert checks["v1_samples_in_pool"] == 0 and checks["v1_excluded_explicit"]
    # 同 episode 的 100 chunk 不跨侧（行级核对）
    masks = R1.split_masks(pools, assign)
    for name, p in pools.items():
        side = np.where(masks[name]["train"], "train", "holdout")
        seeds = p["ep_seed_row"].reshape(-1, 100)
        sides = side.reshape(-1, 100)
        assert np.all(sides == sides[:, :1]), f"{name} 存在 episode 跨侧"
    return {"pool_seed_range": [checks["pool_seed_min"], checks["pool_seed_max"]],
            "n_train_ep": sum(m["n_train"] for m in split_man.values()),
            "n_holdout_ep": sum(m["n_holdout"] for m in split_man.values())}


# ---------- 测试 5：训练 step 中 rollout 调用计数严格为零 ----------
def test5_zero_rollout():
    assert R1.ROLLOUT_CALLS == 0
    torch.manual_seed(5)
    steering = ResidualSteering(obs_dim=23, noise_dim=28, hidden=128,
                                trust_region=R1.TR, mode="mlp")
    members = [CostCritic(obs_dim=23, noise_dim=28, hidden=32) for _ in range(3)]
    cn = DummyCriticNoise()
    obs = torch.randn(32, 23)
    bn = torch.randn(32, 28)
    R1.train_steering(steering, members, cn, obs, bn, steps=3, lr=3e-4, log_every=1)
    assert R1.ROLLOUT_CALLS == 0, "训练 step 中发生 rollout 调用"
    try:
        R1.mark_rollout()
        raise AssertionError("mark_rollout 未抛出")
    except RuntimeError:
        pass
    assert R1.ROLLOUT_CALLS == 1          # 计数器本身工作正常
    # 复位（测试进程内），不影响正式运行（正式运行独立进程）
    R1.ROLLOUT_CALLS = 0


# ---------- 测试 6：可复现 + ensemble 形状/单位 ----------
def test6_reproducibility_and_ensemble():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 51)).astype(np.float32)
    y = rng.uniform(0, 10, size=256).astype(np.float32)
    m1, _ = R1.train_critic_member(101, X, y, steps=20, mb=64, lr=3e-4,
                                   device=DEVICE, log_every=100)
    m2, _ = R1.train_critic_member(101, X, y, steps=20, mb=64, lr=3e-4,
                                   device=DEVICE, log_every=100)
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), f"同种子复现失败：{k}"
    members = [m1]
    for sd in (202, 303):
        m, _ = R1.train_critic_member(sd, X, y, steps=20, mb=64, lr=3e-4,
                                      device=DEVICE, log_every=100)
        members.append(m)
    obs = torch.tensor(X[:37, :23])
    nu = torch.tensor(X[:37, 23:])
    mu, sigma, pess, preds = R1.ensemble_predict(members, obs, nu)
    assert preds.shape == (3, 37) and mu.shape == sigma.shape == pess.shape == (37,)
    assert bool((sigma >= 0).all()), "sigma_C 出现负值（population std 单位错误）"
    assert torch.allclose(pess, mu + 1.0 * sigma), "C_pess != mu + 1.0·sigma"
    assert torch.allclose(sigma, preds.std(dim=0, unbiased=False)), "sigma_C 不是 population std"
    assert torch.allclose(mu, preds.mean(dim=0))
    return {"sigma_min": float(sigma.min()), "sigma_max": float(sigma.max())}


ALL = [("1_freeze_bitwise", test1_freeze_bitwise),
       ("2_zero_residual_m0_path", test2_zero_residual_m0_path),
       ("3_tr_projection", test3_tr_projection),
       ("4_data_leakage", test4_data_leakage),
       ("5_zero_rollout", test5_zero_rollout),
       ("6_reproducibility_and_ensemble", test6_reproducibility_and_ensemble)]

if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    results, n_pass = {}, 0
    for name, t in ALL:
        try:
            t0 = time.time()
            extra = t() or {}
            print(f"[PASS] {name} ({time.time()-t0:.1f}s)", flush=True)
            results[name] = {"pass": True, **extra}
            n_pass += 1
        except Exception as e:
            print(f"[FAIL] {name}: {e!r}", flush=True)
            traceback.print_exc()
            results[name] = {"pass": False, "error": repr(e)}
    results["summary"] = {"n_pass": n_pass, "n_total": len(ALL),
                          "all_pass": n_pass == len(ALL), "device": DEVICE}
    json.dump(results, open(f"{OUTDIR}/unit_tests.json", "w"), ensure_ascii=False, indent=2)
    print(f"{'ALL PASS' if n_pass == len(ALL) else 'FAILURES'}: {n_pass}/{len(ALL)}", flush=True)
    sys.exit(0 if n_pass == len(ALL) else 1)
