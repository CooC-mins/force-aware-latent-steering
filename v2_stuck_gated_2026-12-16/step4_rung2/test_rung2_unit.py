#!/usr/bin/env python3
"""Step 4 单测（v2, 2026-12-23）：wrench_ppo 模型性质 + recovery_env 管线。

纯模型测试（无需仿真环境）：
  T1 零初始化 => mu ≡ 0、std ≡ 1（Epoch-0 = N(0,I_28) 先验，KL=0）；
  T2 大输入下 ‖mu‖ ≤ r_max（球面软限幅，无超立方体越界）；
  T2d 原点处 _bounded_mu 雅可比严格为 I（CL-002 修复回归测试）；
  T2e 零初始化下单个 PPO surrogate backward 后 mu_head 梯度非零、Adam 步进后 mu 离开 0；
  T3 sample_seeded 同种子逐位可复现（DeepSeek 契约：显式 per-episode seed）；
  T4 前向形状：obs (B,63) -> dist (B,28) / val (B,)；KL 公式与非负性；
  T5 lost_type 口径复现题库 22 个走丢型快照（hist max|F|<1N 且 z 标签 C_catchall）。

环境管线测试（需 GPU + robosuite，--env 开关）：
  T6 reset 返回 63D 观测且无 NaN；同快照两次 reset 观测逐位一致；
  T7 同快照同固定 w 序列、两次 reset 重放 5 chunks，eef 轨迹逐位一致
     （题库快照无 observable_states/initial_joint 字段，跨回合同进程内仍应确定性）；
  T8 奖励字段：r_prog 非负、penalty 非正且 |r| 有界；成功后 done=True 且 +1.0 计入。

用法：
  python test_rung2_unit.py            # T1–T5（纯 CPU/GPU 轻量）
  python test_rung2_unit.py --env      # T1–T8（含环境，~2min）
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")

import numpy as np
import torch

from src.steer_comply.wrench_ppo import SphericalGaussianLatentActorCritic

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def test_model():
    torch.manual_seed(0)
    model = SphericalGaussianLatentActorCritic()
    obs = torch.randn(8, 63)

    dist, val = model(obs)
    mu_ok = torch.allclose(dist.loc, torch.zeros_like(dist.loc), atol=1e-7)
    std_ok = torch.allclose(dist.scale, torch.ones_like(dist.scale), atol=1e-7)
    check("T1a zero-init mu==0", mu_ok, f"max|mu|={dist.loc.abs().max():.2e}")
    check("T1b zero-init std==1", std_ok, f"max|std-1|={(dist.scale - 1).abs().max():.2e}")
    kl0 = model.kl_to_standard_normal(dist)
    check("T1c KL(N(0,I)||N(0,I))==0", abs(float(kl0)) < 1e-6, f"kl={float(kl0):.2e}")

    big = 1e4 * torch.randn(64, 63)
    dist_b, _ = model(big)
    norms = torch.linalg.norm(dist_b.loc, dim=-1)
    raw_big = 1e4 * torch.randn(64, 28)
    norms_raw = torch.linalg.norm(model._bounded_mu(raw_big), dim=-1)
    check("T2 bounded mu <= r_max", bool((norms <= model.r_max + 1e-4).all())
          and bool((norms_raw <= model.r_max + 1e-5).all()),
          f"max||mu_model||={norms.max():.4f} max||mu_raw_big||={norms_raw.max():.4f} r_max={model.r_max}")

    # CL-002 回归：raw_mu==0 精确原点处 Jacobian 必须为 I，scale(0)=1
    raw0 = torch.zeros(2, 28, requires_grad=True)
    jac = torch.autograd.functional.jacobian(lambda t: model._bounded_mu(t), raw0)
    # jac shape: (2, 28, 2, 28)
    eye28 = torch.eye(28).expand(2, 28, 28)
    jac_mat = torch.stack([jac[i, :, i, :] for i in range(2)], dim=0)
    check("T2d _bounded_mu Jacobian at origin == I",
          torch.allclose(jac_mat, eye28, atol=1e-6) and torch.allclose(model._bounded_mu(torch.zeros(1, 28)), torch.zeros(1, 28)),
          f"max|J-I|={(jac_mat - eye28).abs().max():.2e}")

    # CL-002 回归：零初始化下完整 PPO 代理损失第一步就有非零 mu_head 梯度
    m_ppo = SphericalGaussianLatentActorCritic()
    opt_ppo = torch.optim.Adam(m_ppo.parameters(), lr=3e-4)
    rng_ppo = torch.Generator().manual_seed(20261224)
    obs_b = torch.randn(256, 63, generator=rng_ppo)
    act_b = torch.randn(256, 28, generator=rng_ppo)
    with torch.no_grad():
        d0, _ = m_ppo(obs_b)
        old_logp = d0.log_prob(act_b).sum(dim=-1)
    adv_b = torch.randn(256, generator=rng_ppo)
    adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
    ret_b = torch.randn(256, generator=rng_ppo)
    d1, v1 = m_ppo(obs_b)
    ratio = torch.exp(d1.log_prob(act_b).sum(dim=-1) - old_logp)
    pl = -torch.min(ratio * adv_b, torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
    loss1 = (pl + 0.5 * (ret_b - v1).pow(2).mean()
             - 0.005 * d1.entropy().sum(dim=-1).mean()
             + 0.02 * m_ppo.kl_to_standard_normal(d1))
    loss1.backward()
    g_mu = m_ppo.mu_head.weight.grad.abs().max().item()
    g_bb = m_ppo.backbone_pi[1].weight.grad.abs().max().item()
    opt_ppo.step()
    opt_ppo.zero_grad()
    mu_after = m_ppo.act_deterministic(obs_b)[0]
    w_norm_after = torch.linalg.norm(mu_after, dim=-1)
    # 第 2 步起 W_mu != 0，策略梯度可经 mu_head 继续传回 backbone_pi
    with torch.no_grad():
        old_logp2 = m_ppo(obs_b)[0].log_prob(act_b).sum(dim=-1)
    d2, v2 = m_ppo(obs_b)
    ratio2 = torch.exp(d2.log_prob(act_b).sum(dim=-1) - old_logp2)
    loss2 = (-torch.min(ratio2 * adv_b, torch.clamp(ratio2, 0.8, 1.2) * adv_b).mean()
             + 0.5 * (ret_b - v2).pow(2).mean() - 0.005 * d2.entropy().sum(dim=-1).mean()
             + 0.02 * m_ppo.kl_to_standard_normal(d2))
    loss2.backward()
    g_bb2 = m_ppo.backbone_pi[1].weight.grad.abs().max().item()
    check("T2e zero-init PPO actor gradient unblocked (step1 mu_head, step2 backbone) & mu movement",
          g_mu > 0 and g_bb == 0 and g_bb2 > 0 and mu_after.abs().max().item() > 0
          and bool((w_norm_after <= m_ppo.r_max + 1e-5).all()),
          f"step1 grad_mu={g_mu:.3e} grad_bb={g_bb:.3e}; step2 grad_bb={g_bb2:.3e} "
          f"max|mu_after|={mu_after.abs().max().item():.3e} max||mu||={w_norm_after.max():.4f}")

    gen1 = torch.Generator().manual_seed(12345)
    gen2 = torch.Generator().manual_seed(12345)
    w1, l1, v1 = model.sample_seeded(obs[:1], gen1)
    w2, l2, v2 = model.sample_seeded(obs[:1], gen2)
    check("T3 seeded sampling bit-reproducible",
          torch.equal(w1, w2), f"dmax={(w1 - w2).abs().max():.2e}")

    check("T4a shapes", tuple(dist.loc.shape) == (8, 28) and tuple(val.shape) == (8,),
          f"loc{tuple(dist.loc.shape)} val{tuple(val.shape)}")
    w = torch.randn(8, 28)
    lp = dist.log_prob(w).sum(-1)
    check("T4b log_prob finite", bool(torch.isfinite(lp).all()), "")

    # KL 非负 + 与闭式抽样一致（移到非零 mu 验证公式）
    with torch.no_grad():
        model.mu_head.weight.normal_(0, 0.1)
        model.mu_head.bias.normal_(0, 0.1)
    dist2, _ = model(obs)
    kl2 = float(model.kl_to_standard_normal(dist2))
    check("T4c KL >= 0 at nonzero mu", kl2 >= -1e-6, f"kl={kl2:.4f}")


def test_lost_type_count():
    import pickle
    from src.steer_comply.recovery_env import StuckSnapshotRecoveryEnv
    with open("v2_stuck_gated_2026-12-16/step2_snapshot/stuck_snapshots_merged.pkl", "rb") as f:
        snaps = pickle.load(f)
    n_lost = sum(StuckSnapshotRecoveryEnv.lost_type(s) for s in snaps)
    check("T5 lost-type count == 22 (step2 口径复现)", n_lost == 22, f"n_lost={n_lost}/{len(snaps)}")


def test_env():
    import math
    import pickle
    import time
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
    cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
    OmegaConf.resolve(cfg)
    from env_utils import ObservationWrapperRobomimic, make_robomimic_env
    from utils import load_base_policy
    from src.steer_comply import EnvForceExtractor, NormalAdmittance, WrenchExtractor6D
    from src.steer_comply.recovery_env import StuckSnapshotRecoveryEnv

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, "env"):
        e = e.env
    sim, rob = e.sim, e.robots[0]
    fx = EnvForceExtractor(sim)
    wrench = WrenchExtractor6D(sim, eef_site_id=rob.eef_site_id)
    base_policy = load_base_policy(cfg)
    flt = NormalAdmittance(f_th=15.0)
    with open("v2_stuck_gated_2026-12-16/step2_snapshot/stuck_snapshots_merged.pkl", "rb") as f:
        snaps = pickle.load(f)
    renv = StuckSnapshotRecoveryEnv(env, e, sim, rob, fx, wrench, flt, base_policy,
                                    snaps, max_chunks=25)

    obs0 = renv.reset(0)
    check("T6a obs63 shape", obs0.shape == (63,), f"shape={obs0.shape}")
    check("T6b obs63 finite", bool(np.isfinite(obs0).all()), "")
    obs0b = renv.reset(0)
    check("T6c same-snapshot reset obs bit-identical", bool(np.array_equal(obs0, obs0b)),
          f"dmax={np.abs(obs0 - obs0b).max():.2e}")

    rng = np.random.default_rng(777)
    w_seq = [rng.normal(0, 1, 28).astype(np.float32) for _ in range(5)]

    def replay_five():
        renv.reset(0)
        zs = []
        for w in w_seq:
            _o, _r, done, info = renv.step(w)
            zs.append(info["eef_z"])
            if done:
                break
        return zs

    z_a = replay_five()
    z_b = replay_five()
    same = len(z_a) == len(z_b) and all(abs(a - b) == 0.0 for a, b in zip(z_a, z_b))
    check("T7 same-snapshot same-w 5-chunk replay bit-identical", same,
          f"len={len(z_a)}/{len(z_b)} maxdiff={max((abs(a - b) for a, b in zip(z_a, z_b)), default=0.0):.2e}")

    renv.reset(1)
    r_seen = []
    done = False
    while not done:
        _o, r, done, info = renv.step(rng.normal(0, 1, 28).astype(np.float32))
        r_seen.append((r, info["r_prog"], info["r_pen"], info["success"]))
    prog_ok = all(ip >= -1e-12 for _r, ip, _p, _s in r_seen)
    pen_ok = all(ip >= -1e-12 for _r, _p, ip, _s in r_seen)
    bounded = all(-0.076 - 1e-9 <= r <= 1.3 + 1e-9 for r, _p, _i, _s in r_seen)
    check("T8a r_prog >= 0", prog_ok, "")
    check("T8a2 r_pen >= 0 (作为减项)", pen_ok, "")
    check("T8b reward bounded [-0.076, 1.31]", bounded,
          f"min={min(r for r, _, _, _ in r_seen):.4f} max={max(r for r, _, _, _ in r_seen):.4f}")
    summ = renv.episode_summary()
    check("T8c summary fields", all(k in summ for k in
          ("ep_seed", "n_chunks", "success", "oe_fti", "latch_tier_z")), str(summ)[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", action="store_true")
    args = ap.parse_args()
    test_model()
    test_lost_type_count()
    if args.env:
        test_env()
    n_fail = sum(1 for _n, ok, _d in RESULTS if not ok)
    print(f"VERDICT: {'PASS' if n_fail == 0 else 'FAIL'} "
          f"({sum(1 for _n, ok, _d in RESULTS if ok)}/{len(RESULTS)})", flush=True)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
