#!/usr/bin/env python3
"""Steering M0 单测运行器（零 pytest 依赖，与 M0 验收 5 项对应）。

运行：cd /data/coding/dsrl && /data/miniconda/envs/dsrl/bin/python tests/run_steering_m0_tests.py
"""
import os, sys, json, math, copy, tempfile, warnings, traceback
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")  # python <script> 只把 script 目录加 sys.path，需显式加仓库根
sys.path.append("./dppo")

import numpy as np
import torch
from omegaconf import OmegaConf
import hydra

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

from utils import load_base_policy
from steering.residual import ResidualSteering
from steering.wrapper import SteeringNoiseWrapper
from steering.cost_critic import CostCritic, AdaptiveLagrangian
from steering.train_m0 import M0Config, run_m0

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
DEVICE = "cpu"  # 单测走 CPU，避免 GPU 非确定性影响逐位一致性断言

_cfg, _base = None, None

def get_cfg():
    global _cfg
    if _cfg is None:
        with hydra.initialize_config_dir(config_dir="/data/coding/dsrl/cfg/robomimic", version_base=None):
            c = hydra.compose(config_name="dsrl_square.yaml", overrides=[f"device={DEVICE}"])
            OmegaConf.resolve(c)
            _cfg = c
    return _cfg

def get_base():
    global _base
    if _base is None:
        torch.manual_seed(0)
        _base = load_base_policy(get_cfg())
    return _base

def make_wrapper(base_policy, trust_region=0.5):
    steering = ResidualSteering(obs_dim=23, noise_dim=28, hidden=128,
                                trust_region=trust_region, mode="mlp").to(DEVICE)
    return SteeringNoiseWrapper(base_policy, steering, act_steps=4, action_dim=7), steering


def test_zero_residual_matches_base():
    torch.manual_seed(1)
    wrapper, _ = make_wrapper(get_base())
    obs = torch.randn(2, 23, device=DEVICE)
    noise = torch.randn(2, 4, 7, device=DEVICE)
    out_base = get_base()(obs, noise, return_numpy=False)
    out_steered = wrapper(obs, noise, return_numpy=False)
    assert out_base.shape == out_steered.shape == (2, 4, 7)
    assert torch.equal(out_base, out_steered), "Δ=0 时 steering 输出与原策略不逐位一致"


def test_injection_shape_dtype():
    torch.manual_seed(2)
    wrapper, steering = make_wrapper(get_base())
    obs = torch.randn(2, 23, device=DEVICE)
    noise = torch.randn(2, 4, 7, device=DEVICE)
    delta = steering(obs)
    assert delta.shape == (2, 28) and delta.dtype == torch.float32
    steered, d = wrapper.steered_noise(obs, noise)
    assert steered.shape == noise.shape and steered.dtype == torch.float32
    assert torch.allclose(steered, noise + d.reshape(2, 4, 7))
    _ = wrapper(obs, noise, return_numpy=False)
    assert wrapper.last_base_noise.shape == (2, 4, 7)
    assert wrapper.last_delta.shape == (2, 4, 7)
    assert wrapper.last_obs.shape == (2, 23)


def test_trust_region_projection():
    tr = 0.25
    steering = ResidualSteering(obs_dim=23, noise_dim=28, hidden=8, trust_region=tr, mode="mlp")
    with torch.no_grad():
        steering.net[-1].weight.fill_(10.0)
        steering.net[-1].bias.fill_(1.0)
    obs = torch.zeros(3, 23)
    raw = steering.raw_delta(obs)
    raw_norm = raw.norm(dim=-1)
    assert (raw_norm > 5).all(), f"raw norm 太小：{raw_norm}"
    proj = steering(obs)
    proj_norm = proj.norm(dim=-1)
    assert (proj_norm <= tr + 1e-6).all(), "投影后范数超过 trust region"
    assert torch.allclose(proj_norm, torch.full_like(proj_norm, tr), atol=1e-5), "未饱和投影到边界"
    cos = torch.nn.functional.cosine_similarity(raw, proj, dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-6)
    assert steering.last_stats["trunc_rate_batch"] == 1.0
    assert steering.last_stats["sat_rate_batch"] == 1.0
    assert steering.cumulative_stats()["trunc_rate"] == 1.0
    steering2 = ResidualSteering(obs_dim=23, noise_dim=28, hidden=8, trust_region=tr, mode="mlp")
    with torch.no_grad():
        steering2.net[-1].weight.fill_(0.01)
    obs_small = torch.zeros(1, 23)
    proj_small = steering2(obs_small)
    raw_small = steering2.raw_delta(obs_small)
    assert torch.allclose(proj_small, raw_small), "小范数 Δ 被错误投影"
    assert steering2.last_stats["trunc_rate_batch"] == 0.0


def test_optimizer_updates_only_steering_critic():
    torch.manual_seed(3)
    wrapper, steering = make_wrapper(get_base())
    cost_critic = CostCritic(obs_dim=23, noise_dim=28, hidden=32)
    dp_params_before = {k: v.detach().clone() for k, v in get_base().base_policy.state_dict().items()}
    assert all(not p.requires_grad for p in get_base().base_policy.parameters()), "DP 未冻结"

    opt = torch.optim.Adam(list(steering.parameters()) + list(cost_critic.parameters()), lr=1e-2)
    obs = torch.randn(4, 23, device=DEVICE)
    noise = torch.randn(4, 4, 7, device=DEVICE)
    labels = torch.rand(4, device=DEVICE)

    loss_c = torch.nn.functional.mse_loss(cost_critic(obs, noise), labels)
    opt.zero_grad(); loss_c.backward(); opt.step()
    lam = AdaptiveLagrangian(init=1.0, lr=0.01, target=5.0)
    delta = steering(obs)
    q_task = torch.zeros(4, device=DEVICE)
    loss_s = (lam.value * cost_critic(obs, noise.reshape(4, -1) + delta) - q_task).mean()
    opt.zero_grad(); loss_s.backward(); opt.step()

    dp_params_after = get_base().base_policy.state_dict()
    for k in dp_params_before:
        assert torch.equal(dp_params_before[k], dp_params_after[k]), f"DP 参数 {k} 被更新"
    assert steering.net[-1].weight.abs().sum() > 0 or steering.net[-1].bias.abs().sum() > 0
    c_after = cost_critic.state_dict()
    assert any(v.abs().sum() > 0 for v in c_after.values())
    lam.update(6.0)
    assert lam.value > 0 and len(lam.history) == 2


def test_log_fields_and_reproducibility():
    required_ep = {"success_native", "first_success_env_step", "contact_steps_oe",
                   "oe_ms_peak", "oe_fti", "chunks", "residual_norm_pre_mean",
                   "residual_trunc_rate_cum", "residual_sat_rate_cum", "ep_seed", "type"}
    outs, recs = [], []
    tmpdir = tempfile.mkdtemp(prefix="m0test_")
    for i in range(2):
        m0cfg = M0Config(episodes=1, seeds=[50000], torch_seed=0, device=DEVICE,
                         n_critic_updates=2, n_steering_updates=2,
                         out_jsonl=os.path.join(tmpdir, f"run{i}.jsonl"))
        records, _ = run_m0(get_cfg(), CKPT, m0cfg, verbose=False)
        outs.append(open(m0cfg.out_jsonl).read())
        recs.append(records)
    eps = [r for r in recs[0] if r["type"] == "episode"]
    upd = [r for r in recs[0] if r["type"] == "update"]
    assert eps and upd
    assert required_ep <= set(eps[0].keys()), f"缺字段：{required_ep - set(eps[0].keys())}"
    assert {"loss", "lambda", "residual", "cumulative"} <= set(upd[-1].keys())
    assert {r["phase"] for r in upd} == {"cost_critic", "steering"}
    assert all(np.isfinite(r["oe_ms_peak"]) and np.isfinite(r["oe_fti"]) for r in eps)
    assert all(np.isfinite(r["loss"]) for r in upd)
    assert outs[0] == outs[1], "两次运行日志不一致（不可复现）"


def test_paired_rule_requires_common_seeds():
    """D1 回归测试：paired 停止规则必须按共同 seed_id 精确配对。"""
    from steering.pilot_run import check_paired_stops
    pre = [{"ep_seed": s, "success_native": 1, "oe_ms_peak": 1.0, "oe_fti": 1.0,
            "q_mean": (0.0 if s < 25 else -100.0)} for s in range(100)]
    # 场景1：eval seeds 不在 pre 中 → 拒绝比较
    bad = [{"ep_seed": 90000 + i, "success_native": 0, "oe_ms_peak": 1.0, "oe_fti": 1.0,
            "q_mean": 0.0} for i in range(25)]
    try:
        check_paired_stops(pre, bad, "mid", [], {})
        raise AssertionError("未拒绝非配对 seed 集")
    except ValueError:
        pass
    # 场景2（复现 pilot 误触发）：paired Δq=0、Δsuccess=0，但 pre-100 边际均值远低于 mid-25
    # （pre 里 seeds 25~99 的 q=-100 拉低边际均值）→ 旧实现会误报 Q 改善；修复后不得触发
    eval_rows = [{"ep_seed": s, "success_native": 1, "oe_ms_peak": 1.0, "oe_fti": 1.0,
                  "q_mean": 0.0} for s in range(25)]
    stops, log = [], {}
    check_paired_stops(pre, eval_rows, "mid", stops, log)
    assert not any("frozen_q" in s for s in stops), f"paired Δq=0 却误触发：{stops}"
    # 场景3：真实配对恶化（同 seeds Q 升 + success 降）→ 必须触发
    eval_bad = [{"ep_seed": s, "success_native": 0, "oe_ms_peak": 1.0, "oe_fti": 1.0,
                 "q_mean": 5.0} for s in range(25)]
    stops2 = []
    check_paired_stops(pre, eval_bad, "mid", stops2, {})
    assert any("frozen_q" in s for s in stops2), f"真实配对恶化未触发：{stops2}"


ALL = [test_zero_residual_matches_base, test_injection_shape_dtype,
       test_trust_region_projection, test_optimizer_updates_only_steering_critic,
       test_log_fields_and_reproducibility, test_paired_rule_requires_common_seeds]

if __name__ == "__main__":
    n_pass = 0
    for t in ALL:
        try:
            t()
            print(f"[PASS] {t.__name__}", flush=True)
            n_pass += 1
        except Exception as e:
            print(f"[FAIL] {t.__name__}: {e!r}", flush=True)
            traceback.print_exc()
    print(f"{'ALL PASS' if n_pass == len(ALL) else 'FAILURES'}: {n_pass}/{len(ALL)}", flush=True)
    sys.exit(0 if n_pass == len(ALL) else 1)
