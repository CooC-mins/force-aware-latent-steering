#!/usr/bin/env python3
"""R1 离线冻结 critic ensemble + 固定 λ + steering 离线训练（执行单 2026-12-05 锁定版）。

结构（与执行单 §0-§7 一一对应）：
1. 池化数据：v2/v3/v4a/v5 buffer（含 v4a/v5 warmup），v1 剔除；标签 = remaining oe_fti（精确，
   复用 d2plus 管线 remaining_labels）；输入 X = concat(obs, nu=base_noise+delta_used) 51 维。
2. critic ensemble：CostCritic(51→256→256→1)，Huber δ=1.0 原始标签尺度，无标准化器
   （继承 D2+ 实际实现——d2plus.py 不拟合任何标准化器）；3 成员种子 101/202/303；
   预算继承 D2+ 固定步数 5000 步（D2+ 每折固定 5000 步、无内部选 epoch → 直接继承）、
   mb=8192、Adam lr=3e-4。在全部合法池化数据（train+holdout）上训练（§1.2.2/§1.2.3：
   holdout 仅用于 steering sanity，不声称 critic 泛化）。冻结后
   C_pess = mean + 1.0×population_std（原始 FTI 单位），mu/sigma/pess 三者都记录。
3. train/holdout：按 episode 80/20、按 run 分层、seed=20261205；holdout 不进 steering 梯度训练。
4. steering：ResidualSteering（obs-only 23 维输入、hidden=128、末层零初始化，沿用 v4a/M0 实际
   实现；执行单 §3.1 公式 raw_delta(obs, epsilon) 与「沿用 v4a/M0 实现」存在歧义——v4a/M0 实际
   为 obs-only 输入，按沿用实现执行并在配置/报告标注）；tr=0.25 可微投影；固定 λ=1.15；
   β_norm=0.01；不加载 v2-v5 steering 权重；无 λ 更新/EMA/rollout 反馈。
   L = −Q_frozen(obs,ε+Δ) + 1.15·C_pess(obs,ε+Δ) + 0.01·‖Δ‖²，ε=样本 base_noise。
   Q = 冻结 DSRL baseline seed1 ckpt 的 critic_noise 双 Q min（pilot_v5 行 347-348 口径）；
   所有网络 requires_grad=False，仅对 ε+Δ 求梯度。2000 步全批量（v4a steering 即全批量口径），
   seed=7001，只存 step 2000 final checkpoint，每 50 步记 train objective；
   训练中 rollout 调用计数严格为零（模块级计数器 + 断言，且全程不创建 env）。
5. OOD 覆盖统计（§7.1，阈值训练前冻结）：d_x=mean_j(z_j²)（池化均值/标准差标准化）→ q_x99、
   ‖delta_used‖ → q_delta99 在任何训练前计算；sigma_C 需已训练 ensemble，在 ensemble 训练后、
   steering 训练前计算并冻结 q_sigma99（顺序在配置中写明）。

R1_SMOKE=1：极小 steps smoke（仅验证前向/反向/保存/加载/评估接线），输出到
r1_smoke_2026-12-05/，不据此改配置。环境 smoke 见 steering/r1_env_smoke.py。

无参数复现：/data/miniconda/envs/dsrl/bin/python steering/r1_offline.py
"""
import os, sys, json, time, math, hashlib, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch

# ================= 锁定常数（继承来源见 r1_config.json） =================
SEED_SPLIT = 20261205
STEERING_SEED = 7001
ENSEMBLE_SEEDS = [101, 202, 303]
LAM_FIXED = 1.15
BETA_NORM = 0.01
TR = 0.25
CRITIC_STEPS, CRITIC_MB, CRITIC_LR = 5000, 8192, 3e-4   # 继承 D2+ Huber 固定预算
STEERING_STEPS, STEERING_LR, LOG_EVERY = 2000, 3e-4, 50  # lr 继承 v4a；steps 执行单写死
DT = 0.05
CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

if os.environ.get("R1_SMOKE") == "1":
    OUTDIR = "r1_smoke_2026-12-05"
    CRITIC_STEPS, STEERING_STEPS = 50, 20
    SMOKE = True
else:
    OUTDIR = "r1_2026-12-05"
    SMOKE = False

RUNS = {
    "v2":  {"dir": "steering_pilot_v2_2026-12-04",  "tr": 0.5,  "iters": 6, "warmup": False},
    "v3":  {"dir": "steering_pilot_v3_2026-12-04",  "tr": 0.25, "iters": 4, "warmup": False},
    "v4a": {"dir": "steering_pilot_v4a_2026-12-04", "tr": 0.25, "iters": 7, "warmup": True},
    "v5":  {"dir": "steering_pilot_v5_2026-12-04",  "tr": 0.25, "iters": 5, "warmup": True},
}
V1_DIR = "steering_pilot_2026-12-04"     # 显式剔除（标签语义不同）
# pilot 三段 seeds（防泄漏核对用）：eval 60000-60099（首轮）/ 60100-60199（复跑段）
# warmup 61000-61099 / train 62000+（v4a/v5）、70000+（v2/v3）；smoke 69900-69901
EVAL_SEEDS_FIRST = list(range(60000, 60100))
EVAL_SEEDS_REPL = list(range(60100, 60200))
SMOKE_ENV_SEEDS = [69900, 69901]

ROLLOUT_CALLS = 0          # 训练期 rollout 调用计数器（R1 离线：必须恒为 0）

os.makedirs(OUTDIR, exist_ok=True)
T0 = time.time()
GPU_TIMING = {}


def log(msg):
    print(f"[{time.time()-T0:8.1f}s] {msg}", flush=True)


def mark_rollout():
    """R1 离线训练禁止任何 rollout；唯一计数入口。"""
    global ROLLOUT_CALLS
    ROLLOUT_CALLS += 1
    raise RuntimeError("R1 offline: 训练中禁止环境 rollout")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ================= 数据装载（复用 D2+ 管线语义） =================
def remaining_labels(oe_sum_steps):
    """精确标签：chunk t 的 remaining episode oe_fti（与 D2/D2+ 逐位一致）。"""
    n = oe_sum_steps.shape[0]
    assert n % 100 == 0, f"行数 {n} 不是 100 的整数倍（episode 边界错位）"
    out = np.empty(0, dtype=np.float64)
    for ep in range(n // 100):
        oe = oe_sum_steps[ep * 100:(ep + 1) * 100].reshape(-1)      # (400,)
        rem = oe[::-1].cumsum()[::-1] * DT
        out = np.concatenate([out, rem.reshape(100, 4)[:, 0]])
    return out


def label_stats(lb):
    lb = np.asarray(lb, dtype=np.float64)
    q = np.percentile(lb, [0, 5, 25, 50, 75, 95, 99, 100])
    return {"mean": float(lb.mean()), "std": float(lb.std()),
            "min": float(q[0]), "p05": float(q[1]), "p25": float(q[2]),
            "p50": float(q[3]), "p75": float(q[4]), "p95": float(q[5]),
            "p99": float(q[6]), "max": float(q[7])}


def load_run_pool(name, cfg):
    """装载一个 run 的全部 buffer（含 warmup）。返回 dict 数组 + 逐 episode 表 + 文件清单。"""
    files = (["buffer_warmup.npz"] if cfg["warmup"] else []) + \
            [f"buffer_iter_{i:02d}.npz" for i in range(1, cfg["iters"] + 1)]
    obs_l, bn_l, du_l, lb_l, eps_l = [], [], [], [], []
    ep_table, file_manifest = [], []
    for f in files:
        path = f"{cfg['dir']}/{f}"
        z = np.load(path)
        n = z["obs"].shape[0]
        assert n % 100 == 0
        ep_seed_rows = z["ep_seeds"].reshape(n // 100, 100)
        assert np.all(ep_seed_rows == ep_seed_rows[:, :1]), "episode 内 ep_seed 不一致"
        ep_seeds = ep_seed_rows[:, 0]
        lb = remaining_labels(z["oe_sum_steps"])
        obs_l.append(z["obs"].astype(np.float32))
        bn_l.append(z["base_noise"].astype(np.float32))
        du_l.append(z["delta_used"].astype(np.float32))
        lb_l.append(lb)
        eps_l.append(np.repeat(ep_seeds, 100))
        file_manifest.append({"file": path, "sha256": sha256_file(path),
                              "n_rows": int(n), "n_episodes": int(n // 100),
                              "label_stats": label_stats(lb)})
        for s in ep_seeds:
            ep_table.append({"run": name, "ep_seed": int(s), "file": f,
                             "ep_key": f"{name}:{int(s)}"})
    return {"obs": np.concatenate(obs_l), "base_noise": np.concatenate(bn_l),
            "delta_used": np.concatenate(du_l),
            "nu": (np.concatenate(bn_l) + np.concatenate(du_l)).astype(np.float32),
            "labels": np.concatenate(lb_l).astype(np.float32),
            "ep_seed_row": np.concatenate(eps_l),
            "ep_table": ep_table, "files": files, "file_manifest": file_manifest}


def load_pool():
    """装载全部 4 个 run。返回 {run: pool}。"""
    return {name: load_run_pool(name, cfg) for name, cfg in RUNS.items()}


def build_data_manifest(pools):
    """§1.1 数据清单：run/episode 数/chunk 数/文件 sha256/标签统计；显式确认 v1=0。"""
    runs_out = {}
    tot_ep, tot_rows = 0, 0
    lb_all = []
    for name, p in pools.items():
        n_ep = len(p["ep_table"])
        runs_out[name] = {"dir": RUNS[name]["dir"], "n_episodes": n_ep,
                          "n_chunks": int(p["obs"].shape[0]),
                          "n_files": len(p["files"]),
                          "files": p["file_manifest"],
                          "label_stats_pooled": label_stats(p["labels"])}
        tot_ep += n_ep
        tot_rows += p["obs"].shape[0]
        lb_all.append(p["labels"])
    return {"runs": runs_out,
            "pooled": {"n_episodes": int(tot_ep), "n_chunks": int(tot_rows),
                       "label_stats": label_stats(np.concatenate(lb_all))},
            "v1_samples_in_pool": 0,
            "v1_exclusion": f"v1 目录 {V1_DIR} 未进入 RUNS，池化样本数=0（显式确认）",
            "label_definition": "remaining oe_fti = 0.05 × 从 chunk 首子步到 episode 末的 Σ oe_sum"
                                "（4 接触对求和，逐 chunk 首子步），与 D2/D2+ 逐位一致",
            "input_definition": "X = concat(obs(23), nu=base_noise+delta_used(28)) → 51 维，"
                                "无标准化器（D2+ 无 → R1 不加）"}


def make_split(pools, seed=SEED_SPLIT):
    """按 episode 80/20、按 run 分层划分。返回 {ep_key: 'train'|'holdout'} 与逐 run 清单。"""
    rng = np.random.default_rng(seed)
    assign, manifest = {}, {}
    for name in RUNS:                      # 固定顺序，保证可复现
        eps = [e["ep_key"] for e in pools[name]["ep_table"]]
        assert len(set(eps)) == len(eps), f"{name} 内 episode key 重复"
        perm = rng.permutation(len(eps))
        n_tr = int(0.8 * len(eps))
        tr = [eps[i] for i in perm[:n_tr]]
        ho = [eps[i] for i in perm[n_tr:]]
        for k in tr:
            assign[k] = "train"
        for k in ho:
            assign[k] = "holdout"
        manifest[name] = {"n_episodes": len(eps), "n_train": len(tr), "n_holdout": len(ho),
                          "train_ep_keys": sorted(tr), "holdout_ep_keys": sorted(ho)}
    return assign, manifest


def split_masks(pools, assign):
    """逐 run 生成 train/holdout 行掩码；同一 episode 的 100 chunk 不跨侧（由 ep 级划分保证）。"""
    masks = {}
    for name, p in pools.items():
        side = np.array([assign[f"{name}:{int(s)}"] for s in p["ep_seed_row"]], dtype=object)
        masks[name] = {"train": side == "train", "holdout": side == "holdout"}
    return masks


def leakage_checks(pools, assign):
    """防泄漏检查：v1=0；train/holdout 无 episode 交集；eval/smoke seeds 与池 ep_seed 无交集。"""
    pool_seeds = set()
    for name, p in pools.items():
        pool_seeds |= set(int(s) for s in np.unique(p["ep_seed_row"]))
    tr = {k for k, v in assign.items() if v == "train"}
    ho = {k for k, v in assign.items() if v == "holdout"}
    checks = {
        "v1_samples_in_pool": 0,
        "v1_excluded_explicit": V1_DIR not in [c["dir"] for c in RUNS.values()],
        "train_holdout_episode_intersection": sorted(tr & ho),
        "eval_first_60000_60099_in_pool": sorted(pool_seeds & set(EVAL_SEEDS_FIRST)),
        "eval_repl_60100_60199_in_pool": sorted(pool_seeds & set(EVAL_SEEDS_REPL)),
        "smoke_env_69900_69901_in_pool": sorted(pool_seeds & set(SMOKE_ENV_SEEDS)),
        "pool_seed_min": min(pool_seeds), "pool_seed_max": max(pool_seeds),
        "pool_seed_segments": "warmup 61000-61099（v4a/v5）；train 62000+（v4a/v5）、70000+（v2/v3）",
    }
    ok = (checks["v1_samples_in_pool"] == 0 and checks["v1_excluded_explicit"]
          and not checks["train_holdout_episode_intersection"]
          and not checks["eval_first_60000_60099_in_pool"]
          and not checks["eval_repl_60100_60199_in_pool"]
          and not checks["smoke_env_69900_69901_in_pool"])
    checks["all_pass"] = bool(ok)
    return checks


# ================= 冻结 Q（不创建 env；仅加载 checkpoint） =================
def load_frozen_q(device=DEVICE):
    """离线加载 DSRL baseline seed1 ckpt，取 critic_noise（双 Q）。全程不创建 env、不 rollout。"""
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
    cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
    cfg.device = device
    OmegaConf.resolve(cfg)
    from utils import load_base_policy
    from stable_baselines3 import DSRL
    from steering.residual import ResidualSteering
    from steering.wrapper import SteeringNoiseWrapper
    base_policy = load_base_policy(cfg)
    steering = ResidualSteering(obs_dim=23, noise_dim=int(cfg.act_steps * cfg.action_dim),
                                hidden=128, trust_region=TR, mode="mlp").to(device)
    wrapper = SteeringNoiseWrapper(base_policy, steering,
                                   act_steps=int(cfg.act_steps), action_dim=int(cfg.action_dim))
    model = DSRL.load(CKPT, env=None, device=device,
                      custom_objects={"diffusion_policy": wrapper})
    model.diffusion_policy = wrapper
    for mod in (model.policy.actor, model.policy.critic, model.critic,
                model.critic_target, model.critic_noise):
        for p in mod.parameters():
            p.requires_grad_(False)
    return model, wrapper, cfg


def q_task_fn(critic_noise, obs, steered):
    """冻结双 Q min（同 d2_diagnosis.q_task_fn / pilot_v5 行 347-348 口径）。只对输入可微。"""
    q_pair = critic_noise(obs, steered)
    return torch.min(torch.stack(list(q_pair), dim=0), dim=0).values.squeeze(-1)


# ================= critic ensemble =================
def train_critic_member(seed, X, y, steps=CRITIC_STEPS, mb=CRITIC_MB, lr=CRITIC_LR,
                        device=DEVICE, log_every=250):
    """单成员：CostCritic + Huber(δ=1.0) 原始标签尺度，固定步数 minibatch（继承 D2+）。"""
    from steering.cost_critic import CostCritic
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CostCritic(obs_dim=23, noise_dim=28, hidden=256).to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X, device=device)
    yt = torch.tensor(y, device=device)
    n = Xt.shape[0]
    mbs = min(mb, n)
    curve = []
    loss = None
    for step in range(steps):
        idx = torch.randint(0, n, (mbs,), device=device)
        pred = model(Xt[idx, :23], Xt[idx, 23:])
        loss = torch.nn.functional.smooth_l1_loss(pred, yt[idx], beta=1.0)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % log_every == 0:
            curve.append({"step": step + 1, "loss": round(float(loss.detach().cpu()), 6)})
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model, {"seed": seed, "final_loss": round(float(loss.detach().cpu()), 6),
                   "loss_curve": curve}


def ensemble_predict(members, obs, nu):
    """三成员前向 → mu_C / sigma_C(population std) / C_pess（原始 FTI 单位，可微）。"""
    preds = torch.stack([m(obs, nu) for m in members], dim=0)     # (3, B)
    mu = preds.mean(dim=0)
    sigma = preds.std(dim=0, unbiased=False)
    return mu, sigma, mu + 1.0 * sigma, preds


# ================= steering 离线训练 =================
def train_steering(steering, members, critic_noise, obs_t, bn_t,
                   steps=STEERING_STEPS, lr=STEERING_LR, lam=LAM_FIXED,
                   beta=BETA_NORM, log_every=LOG_EVERY):
    """L = −Q(obs,ε+Δ) + λ·C_pess(obs,ε+Δ) + β·‖Δ‖²，全批量，只训 steering。"""
    assert ROLLOUT_CALLS == 0
    opt = torch.optim.Adam(steering.parameters(), lr=lr)
    per_step, log_rows = [], []
    for step in range(steps):
        delta = steering(obs_t)                                  # 含 tr 可微投影
        steered = bn_t + delta
        q = q_task_fn(critic_noise, obs_t, steered)
        mu, sigma, pess, _ = ensemble_predict(members, obs_t, steered)
        norm_term = delta.pow(2).sum(dim=-1)
        loss = (-q + lam * pess + beta * norm_term).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        per_step.append(float(loss.detach().cpu()))
        if (step + 1) % log_every == 0 or step == 0:
            log_rows.append({"step": step + 1,
                             "objective": round(float(loss.detach().cpu()), 6),
                             "q_mean": round(float(q.mean().detach().cpu()), 6),
                             "pess_mean": round(float(pess.mean().detach().cpu()), 6),
                             "norm_pen_mean": round(float((beta * norm_term).mean().detach().cpu()), 8)})
    assert ROLLOUT_CALLS == 0, "训练中发生 rollout 调用"
    return per_step, log_rows


# ================= OOD 覆盖统计（§7.1，训练前冻结阈值） =================
def ood_feature_stats(pools):
    """阶段 A（任何训练前）：池化 51 维特征均值/标准差、d_x=mean_j(z_j²)、‖delta_used‖。"""
    obs = np.concatenate([p["obs"] for p in pools.values()])
    nu = np.concatenate([p["nu"] for p in pools.values()])
    du = np.concatenate([p["delta_used"] for p in pools.values()])
    X = np.concatenate([obs, nu], axis=1).astype(np.float64)      # (N, 51)
    x_mean, x_std = X.mean(axis=0), X.std(axis=0)
    x_std = np.maximum(x_std, 1e-12)
    z = (X - x_mean) / x_std
    d_x = (z ** 2).mean(axis=1)
    dn = np.linalg.norm(du, axis=1)
    return {"x_mean": x_mean, "x_std": x_std, "d_x": d_x, "delta_norm": dn,
            "q_x99": float(np.percentile(d_x, 99)),
            "q_delta99": float(np.percentile(dn, 99))}


def ood_sigma(pools, members, device=DEVICE):
    """阶段 B（ensemble 训练后、steering 训练前）：池化样本上的 ensemble 分歧 → q_sigma99。"""
    obs = np.concatenate([p["obs"] for p in pools.values()])
    nu = np.concatenate([p["nu"] for p in pools.values()])
    obs_t = torch.tensor(obs, device=device)
    nu_t = torch.tensor(nu, device=device)
    sig_l = []
    with torch.no_grad():
        for i0 in range(0, obs_t.shape[0], 65536):
            _, s, _, _ = ensemble_predict(members, obs_t[i0:i0 + 65536], nu_t[i0:i0 + 65536])
            sig_l.append(s.cpu().numpy())
    sigma_c = np.concatenate(sig_l)
    return sigma_c, float(np.percentile(sigma_c, 99))


# ================= sanity（§5） =================
def eval_holdout(steering, members, critic_noise, obs_h, bn_h, device=DEVICE):
    """holdout 上 Δ=0 vs Δ_final 一次性对比（不早停）+ Δ 分布统计。"""
    steering.reset_stats()
    with torch.no_grad():
        delta = steering(obs_h)
        q0 = q_task_fn(critic_noise, obs_h, bn_h)
        mu0, sig0, pess0, _ = ensemble_predict(members, obs_h, bn_h)
        q1 = q_task_fn(critic_noise, obs_h, bn_h + delta)
        mu1, sig1, pess1, _ = ensemble_predict(members, obs_h, bn_h + delta)
    dn = delta.norm(dim=-1).cpu().numpy()
    d_np = delta.cpu().numpy()
    stats = steering.cumulative_stats()
    return {
        "n_holdout": int(obs_h.shape[0]),
        "q_mean_d0": float(q0.mean()), "q_mean_dfinal": float(q1.mean()),
        "d_q_pred": float((q1 - q0).mean()),
        "mu_C_d0": float(mu0.mean()), "mu_C_dfinal": float(mu1.mean()),
        "sigma_C_d0": float(sig0.mean()), "sigma_C_dfinal": float(sig1.mean()),
        "C_pess_d0": float(pess0.mean()), "C_pess_dfinal": float(pess1.mean()),
        "d_C_pess_pred": float((pess1 - pess0).mean()),
        "delta_norm_min": float(dn.min()),
        "delta_norm_p25": float(np.percentile(dn, 25)),
        "delta_norm_median": float(np.median(dn)),
        "delta_norm_p75": float(np.percentile(dn, 75)),
        "delta_norm_p90": float(np.percentile(dn, 90)),
        "delta_norm_max": float(dn.max()),
        "delta_std": float(d_np.std()),
        "delta_all_finite": bool(np.isfinite(d_np).all()),
        "delta_within_tr": bool(dn.max() <= TR + 1e-6),
        "sat_rate": stats["sat_rate"], "trunc_rate": stats["trunc_rate"],
    }


def sanity_table(per_step, ho):
    """§5 四条硬门槛。"""
    arr = np.asarray(per_step, dtype=np.float64)
    n10 = max(1, len(arr) // 10)
    first10, last10 = float(arr[:n10].mean()), float(arr[-n10:].mean())
    finite = bool(np.isfinite(arr).all())
    c1 = finite and last10 < first10
    base, final = ho["C_pess_d0"], ho["C_pess_dfinal"]
    rows = {
        "1_numeric_and_descent": {"pass": bool(c1), "finite": finite,
                                  "objective_first10_mean": first10,
                                  "objective_last10_mean": last10,
                                  "rule": "无 NaN/Inf 且 最后10% steps 均值 < 最初10% steps 均值"},
    }
    if base <= 0:
        rows["sanity"] = "not_interpretable"
        rows["reason"] = f"holdout 基线 mean(C_pess(Δ=0))={base} 非正"
        return rows
    c2 = (final <= 0.8 * base) and (final > 0)
    c3 = (ho["delta_norm_median"] >= 0.01 and ho["delta_all_finite"]
          and ho["delta_std"] > 1e-6 and ho["delta_within_tr"])
    c4_keys = ["d_q_pred", "mu_C_d0", "mu_C_dfinal", "sigma_C_d0", "sigma_C_dfinal",
               "C_pess_d0", "C_pess_dfinal", "delta_norm_median", "delta_norm_p90",
               "sat_rate"]
    c4 = all(k in ho and ho[k] is not None for k in c4_keys)
    rows.update({
        "2_cost_optimizable": {"pass": bool(c2), "C_pess_d0_mean": base,
                               "C_pess_dfinal_mean": final, "ratio": final / base,
                               "rule": "mean(C_pess(Δ_final)) ≤ 0.8·mean(C_pess(Δ=0)) 且两者均为正"},
        "3_delta_not_collapsed": {"pass": bool(c3),
                                  "median_norm": ho["delta_norm_median"],
                                  "delta_std": ho["delta_std"],
                                  "max_norm": ho["delta_norm_max"],
                                  "all_finite": ho["delta_all_finite"],
                                  "rule": "median‖Δ‖≥0.01 且元素有限 且 std(Δ)>1e-6 且范数全在 tr 内"},
        "4_logging_complete": {"pass": bool(c4),
                               "rule": "predicted Q 变化 / mu_C,sigma_C,C_pess 变化 / Δ 范数分位数 / sat 比例 齐全"},
    })
    rows["sanity"] = "pass" if all(r["pass"] for k, r in rows.items() if k != "sanity") else "fail"
    return rows


# ================= 主流程 =================
def main():
    from steering.residual import ResidualSteering
    gpu_t0 = time.time()

    # ---- 1. 数据 + 清单 + 划分 + 防泄漏（§1） ----
    log("装载 v2/v3/v4a/v5 池化 buffer ...")
    pools = load_pool()
    manifest = build_data_manifest(pools)
    json.dump(manifest, open(f"{OUTDIR}/data_manifest.json", "w"),
              ensure_ascii=False, indent=2)
    log(f"  池化 episodes={manifest['pooled']['n_episodes']} "
        f"chunks={manifest['pooled']['n_chunks']} "
        f"label mean={manifest['pooled']['label_stats']['mean']:.4f}")
    assign, split_man = make_split(pools)
    json.dump({"seed": SEED_SPLIT, "rule": "episode 级 80/20、按 run 分层、同 episode 不跨侧",
               "runs": split_man}, open(f"{OUTDIR}/split_manifest.json", "w"),
              ensure_ascii=False, indent=2)
    masks = split_masks(pools, assign)
    checks = leakage_checks(pools, assign)
    json.dump(checks, open(f"{OUTDIR}/leakage_checks.json", "w"), ensure_ascii=False, indent=2)
    assert checks["all_pass"], f"防泄漏检查未过：{checks}"
    log(f"  防泄漏检查全过；train eps="
        f"{sum(m['n_train'] for m in split_man.values())} "
        f"holdout eps={sum(m['n_holdout'] for m in split_man.values())}")

    # ---- 2. OOD 阶段 A（任何训练前冻结，§7.1） ----
    ood_a = ood_feature_stats(pools)
    log(f"  OOD-A: q_x99={ood_a['q_x99']:.4f} q_delta99={ood_a['q_delta99']:.6f}")

    # ---- 3. critic ensemble（§2）：全部合法池化数据 ----
    X_all = np.concatenate([np.concatenate([p["obs"], p["nu"]], 1) for p in pools.values()])
    y_all = np.concatenate([p["labels"] for p in pools.values()])
    members, member_logs = [], {}
    t_ens = time.time()
    for sd in ENSEMBLE_SEEDS:
        m, mlog = train_critic_member(sd, X_all, y_all)
        members.append(m)
        member_logs[str(sd)] = mlog
        if not SMOKE:
            torch.save({"state_dict": m.state_dict(), "seed": sd,
                        "arch": "CostCritic(51→256→256→1)", "loss": "Huber β=1.0 原始 FTI 尺度"},
                       f"{OUTDIR}/critic_member_{sd}.pt")
        log(f"  critic member seed={sd} final_loss={mlog['final_loss']}")
    GPU_TIMING["ensemble_s"] = round(time.time() - t_ens, 1)
    if SMOKE:   # smoke 也验证保存/加载接线
        torch.save({"state_dict": members[0].state_dict(), "seed": ENSEMBLE_SEEDS[0]},
                   f"{OUTDIR}/critic_member_{ENSEMBLE_SEEDS[0]}.pt")
        from steering.cost_critic import CostCritic
        m2 = CostCritic(obs_dim=23, noise_dim=28, hidden=256).to(DEVICE)
        m2.load_state_dict(torch.load(f"{OUTDIR}/critic_member_{ENSEMBLE_SEEDS[0]}.pt")["state_dict"])
        with torch.no_grad():
            xb = torch.tensor(X_all[:8], device=DEVICE)
            assert torch.equal(members[0](xb[:, :23], xb[:, 23:]), m2(xb[:, :23], xb[:, 23:]))
        log("  smoke: critic 保存/加载逐位一致 ✓")

    # ensemble 在池化数据上的拟合质量（参考，不作闸门）
    with torch.no_grad():
        obs_a = torch.tensor(X_all[:, :23], device=DEVICE)
        nu_a = torch.tensor(X_all[:, 23:], device=DEVICE)
        mu_l, pv_l = [], []
        for i0 in range(0, obs_a.shape[0], 65536):
            mu, sg, pess, preds = ensemble_predict(members, obs_a[i0:i0 + 65536], nu_a[i0:i0 + 65536])
            mu_l.append(mu.cpu().numpy())
            pv_l.append(preds.cpu().numpy())
    mu_all = np.concatenate(mu_l)
    mae_pool = float(np.abs(mu_all - y_all).mean())
    naive_pool = float(np.abs(y_all - y_all.mean()).mean())
    log(f"  ensemble pooled MAE={mae_pool:.4f} naive={naive_pool:.4f} "
        f"ratio={mae_pool / max(naive_pool, 1e-12):.4f}")

    # ---- 4. OOD 阶段 B（ensemble 后、steering 前冻结 q_sigma99） ----
    sigma_c, q_sigma99 = ood_sigma(pools, members)
    ood_thr = {"q_x99": ood_a["q_x99"], "q_sigma99": q_sigma99,
               "q_delta99": ood_a["q_delta99"], "n_pooled": int(X_all.shape[0]),
               "x_mean": ood_a["x_mean"].tolist(), "x_std": ood_a["x_std"].tolist(),
               "freeze_order": "d_x/q_delta99 在任何训练前；q_sigma99 在 ensemble 训练后、"
                               "steering 训练前（sigma_C 需已训练 ensemble）",
               "definition": {"d_x": "mean_j(((X-mean)/std)_j^2)，池化 51 维特征均值/标准差标准化",
                              "sigma_C": "三成员 population std（池化样本，nu=base+delta_used 输入）",
                              "delta_norm": "‖delta_used‖₂（v2-v5 池化实际干预范数）"}}
    json.dump(ood_thr, open(f"{OUTDIR}/ood_thresholds.json", "w"), ensure_ascii=False, indent=2)
    np.savez_compressed(f"{OUTDIR}/ood_pooled_samples.npz",
                        d_x=ood_a["d_x"], sigma_C=sigma_c, delta_norm=ood_a["delta_norm"])
    log(f"  OOD-B: q_sigma99={q_sigma99:.6f} → ood_thresholds.json 冻结")

    # ---- 5. 冻结 Q + steering 离线训练（§3） ----
    model, wrapper, cfg = load_frozen_q(DEVICE)
    steering = wrapper.steering
    for p in steering.parameters():
        p.requires_grad_(True)
    torch.manual_seed(STEERING_SEED)
    np.random.seed(STEERING_SEED)
    obs_tr = torch.tensor(np.concatenate([p["obs"][masks[n]["train"]] for n, p in pools.items()]),
                          device=DEVICE)
    bn_tr = torch.tensor(np.concatenate([p["base_noise"][masks[n]["train"]] for n, p in pools.items()]),
                         device=DEVICE)
    log(f"  steering 训练：全批量 n={obs_tr.shape[0]} steps={STEERING_STEPS} "
        f"λ={LAM_FIXED} β={BETA_NORM} tr={TR} seed={STEERING_SEED}")
    t_st = time.time()
    per_step, log_rows = train_steering(steering, members, model.critic_noise, obs_tr, bn_tr)
    GPU_TIMING["steering_s"] = round(time.time() - t_st, 1)
    assert ROLLOUT_CALLS == 0
    torch.save({"state_dict": steering.state_dict(), "seed": STEERING_SEED,
                "steps": STEERING_STEPS, "tr": TR, "lambda": LAM_FIXED,
                "beta_norm": BETA_NORM, "input": "obs-only 23 维（沿用 v4a/M0）",
                "note": "仅 step 2000 final checkpoint"},
               f"{OUTDIR}/steering_final_seed{STEERING_SEED}.pt")
    json.dump({"log_every": LOG_EVERY, "rows": log_rows,
               "per_step_objective": per_step},
              open(f"{OUTDIR}/steering_train_log.json", "w"), ensure_ascii=False, indent=2)
    log(f"  steering final objective={per_step[-1]:.6f} → steering_final_seed{STEERING_SEED}.pt")

    # smoke：验证 steering 保存/加载接线
    if SMOKE:
        s2 = ResidualSteering(obs_dim=23, noise_dim=28, hidden=128,
                              trust_region=TR, mode="mlp").to(DEVICE)
        s2.load_state_dict(torch.load(f"{OUTDIR}/steering_final_seed{STEERING_SEED}.pt")["state_dict"])
        with torch.no_grad():
            assert torch.equal(steering(obs_tr[:8]), s2(obs_tr[:8]))
        log("  smoke: steering 保存/加载逐位一致 ✓")

    # ---- 6. holdout sanity（§5） ----
    obs_ho = torch.tensor(np.concatenate([p["obs"][masks[n]["holdout"]] for n, p in pools.items()]),
                          device=DEVICE)
    bn_ho = torch.tensor(np.concatenate([p["base_noise"][masks[n]["holdout"]] for n, p in pools.items()]),
                         device=DEVICE)
    ho = eval_holdout(steering, members, model.critic_noise, obs_ho, bn_ho)
    san = sanity_table(per_step, ho)
    out = {"holdout_stats": ho, "sanity": san}
    json.dump(out, open(f"{OUTDIR}/sanity.json", "w"), ensure_ascii=False, indent=2)
    log(f"  sanity={san['sanity']} "
        f"(C_pess {ho['C_pess_d0']:.4f}→{ho['C_pess_dfinal']:.4f}, "
        f"median‖Δ‖={ho['delta_norm_median']:.4f}, sat={ho['sat_rate']:.3f})")

    # ---- 7. 配置 + 汇总 + checksums ----
    GPU_TIMING["total_gpu_s"] = round(time.time() - gpu_t0, 1)
    config = {
        "exec_order": "转告KimiCode_R1离线冻结critic与固定λ_2026-12-05.md（判据写死，未改）",
        "stage": "1（实现+单测+smoke+训练+sanity+OOD 统计；post-eval 属阶段 2，未执行）",
        "seeds": {"split": SEED_SPLIT, "ensemble": ENSEMBLE_SEEDS,
                  "steering": STEERING_SEED, "smoke_env": SMOKE_ENV_SEEDS},
        "lambda_fixed": LAM_FIXED, "beta_norm": BETA_NORM, "trust_region": TR,
        "critic": {"arch": "CostCritic(51→256→256→1)", "loss": "SmoothL1(Huber) β=1.0，原始 FTI 标签尺度",
                   "normalizer": "无（D2+ 实际实现不拟合任何标准化器 → R1 不加，显式写明）",
                   "steps": CRITIC_STEPS if not SMOKE else 5000, "mb": CRITIC_MB, "lr": CRITIC_LR,
                   "budget_source": "D2+ (steering/d2plus.py) 每折固定 5000 步、无内部验证选 epoch"
                                    " → §2.2 直接继承固定值 5000",
                   "train_data": "全部合法池化数据（train+holdout，§1.2.2；holdout 仅 steering sanity）",
                   "ensemble_rule": "mu=mean, sigma=population_std, C_pess=mu+1.0·sigma（原始 FTI 单位）"},
        "steering": {"arch": "ResidualSteering 23→128→128→28，末层零初始化（零残差），mode=mlp",
                     "input": "obs-only 23 维（沿用 v4a/M0 实际实现）",
                     "ambiguity_note": "执行单 §3.1 公式写 raw_delta(obs, epsilon)，但同节要求沿用 "
                                       "v4a/M0 实现（实际为 obs-only 输入）且 §4.1.2 要求零残差与 M0 "
                                       "基线一致。按沿用实现 obs-only 执行；epsilon 不进网络输入，"
                                       "仅作为被加对象 ε+Δ。",
                     "batch": f"train split 全批量 n={obs_tr.shape[0]}（v4a steering 即全批量口径）",
                     "steps": STEERING_STEPS if not SMOKE else 2000, "lr": STEERING_LR,
                     "lr_source": "v4a/M0 LR_STEERING=3e-4",
                     "log_every": LOG_EVERY, "save": "仅 step 2000 final checkpoint",
                     "removed": "adaptive Lagrangian / λ 更新 / λ EMA / rollout 反馈全部删除",
                     "init": "零残差（不加载 v2-v5 steering 权重）"},
        "frozen_q": {"ckpt": CKPT, "ckpt_sha256": sha256_file(CKPT),
                     "q_task": "min(Q1,Q2) of model.critic_noise（pilot_v5 行 347-348 口径）",
                     "freeze": "actor/critic/critic_target/critic_noise/DP 全部 requires_grad=False"},
        "task": "x_offset=+10mm（池化数据与后续 post-eval 同一任务）",
        "data_hashes": {f["file"]: f["sha256"] for r in manifest["runs"].values()
                        for f in r["files"]},
        "ood_freeze_order": ood_thr["freeze_order"],
        "rollout_calls_during_training": ROLLOUT_CALLS,
        "device": DEVICE, "torch": torch.__version__, "smoke": SMOKE,
    }
    json.dump(config, open(f"{OUTDIR}/r1_config.json", "w"), ensure_ascii=False, indent=2)
    json.dump({"member_logs": member_logs,
               "ensemble_pooled_mae": mae_pool, "ensemble_pooled_naive_mae": naive_pool,
               "ensemble_pooled_ratio": mae_pool / max(naive_pool, 1e-12),
               "gpu_timing": GPU_TIMING, "sanity": san["sanity"] if "sanity" in san else None},
              open(f"{OUTDIR}/stage1_summary.json", "w"), ensure_ascii=False, indent=2)
    # checksums
    files = sorted(f for f in os.listdir(OUTDIR)
                   if os.path.isfile(f"{OUTDIR}/{f}") and f != "checksums.sha256")
    with open(f"{OUTDIR}/checksums.sha256", "w") as f:
        for fn in files:
            f.write(f"{sha256_file(f'{OUTDIR}/{fn}')}  {fn}\n")
    log(f"[R1 stage1 DONE] sanity={san.get('sanity')} GPU≈{GPU_TIMING} → {OUTDIR}/")
    return san


if __name__ == "__main__":
    main()
