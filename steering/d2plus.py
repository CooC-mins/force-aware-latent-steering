#!/usr/bin/env python3
"""D2+ 复核诊断（全程离线：只读 steering_pilot_v2/v3/v4a/v5 产物 + d2_2026-12-05/d2_results.json）。

任务一（critic 鲁棒损失复核，闸门 0 的数据基础）：
  复用 D2 的池化数据管线与 LORO 4 折划分（val=v2/v3/v4a/v5，train=其余 3 runs），
  同架构 CostCritic(51→256→256→1)、Adam lr=3e-4、mb=8192、5000 步、seed=20261205
  （各 fold 用 fold 名派生子 seed）。三种损失并列：
    - MSE：不重跑，直接引用 d2_2026-12-05/d2_results.json 模块①的数值（注明来源）；
    - Huber：SmoothL1Loss(beta=1.0)；
    - log-label：log1p(标签) 空间训练 MSE，预测 expm1 映射回原空间评估。
  指标：val MAE（原标签空间）、naive MAE（该折训练池全局均值常数预测）、ratio、
  Spearman ρ、pairwise ranking accuracy（val 集 1e6 随机对，平局不计分母，
  逐折 bootstrap CI95 B=1000，对抽样的 pair 列表重采样）。每 250 步记 val ratio。
  闸门 0 判定（预注册写死，基于实测）：Huber 或 log-label 满足
  ① LORO MAE 4 折全部 ratio<1；② pairwise ranking accuracy 中位数 ≥0.60；
  ③ 逐折 CI 下限 >0.5 → 通过；否则不通过。

任务二（观测性杠杆诊断，探索性，不作闸门）：
  ‖Δ‖=delta_used 逐行 L2 范数 vs chunk 标签 Spearman ρ（全池 + 逐 run + 逐 run×iter 分层）；
  episode 级 realized fti=oe_sum_steps.sum()*0.05 与 ep 均值 ‖Δ‖ 的 ρ；
  按 ‖Δ‖/tr（各 run tr 归一：v2=0.5，其余 0.25）分箱 [0 / (0,0.5] / (0.5,1] / >1]
  报标签 mean/median/p90。混淆（iter 间 steering 变化、obs 未控制）在报告中写明。
  措辞纪律：仅为「池化数据中的观测性杠杆诊断」，不作因果干预结论。
"""
import os, sys, json, time, warnings, zlib
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
import numpy as np
import torch
from scipy.stats import spearmanr

SEED = 20261205
DT = 0.05
OUTDIR = "d2plus_2026-12-05"
D2_JSON = "d2_2026-12-05/d2_results.json"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
STEPS, LOG_EVERY, MB, LR = 5000, 250, 8192, 3e-4
N_PAIRS = 1_000_000   # pairwise ranking 抽样对数
BOOT_B = 1000         # 逐折 bootstrap 次数

RUNS = {
    "v2":  {"dir": "steering_pilot_v2_2026-12-04",  "tr": 0.5,  "iters": 6, "warmup": False},
    "v3":  {"dir": "steering_pilot_v3_2026-12-04",  "tr": 0.25, "iters": 4, "warmup": False},
    "v4a": {"dir": "steering_pilot_v4a_2026-12-04", "tr": 0.25, "iters": 7, "warmup": True},
    "v5":  {"dir": "steering_pilot_v5_2026-12-04",  "tr": 0.25, "iters": 5, "warmup": True},
}
os.makedirs(OUTDIR, exist_ok=True)
RESULTS = {"seed": SEED, "device": DEVICE, "tasks": {}}
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:8.1f}s] {msg}", flush=True)


# ================= 公共：数据装载与标签（与 D2 完全一致） =================
def remaining_labels(oe_sum_steps):
    """精确标签：chunk t 的 remaining episode oe_fti（同 D2）。
    oe_sum_steps: (n_ep*100, 4) —— 每个 episode 100 chunk 连续排列。"""
    n = oe_sum_steps.shape[0]
    assert n % 100 == 0, f"行数 {n} 不是 100 的整数倍（episode 边界错位）"
    out = np.empty(0, dtype=np.float64)
    for ep in range(n // 100):
        oe = oe_sum_steps[ep * 100:(ep + 1) * 100].reshape(-1)      # (400,)
        rem = oe[::-1].cumsum()[::-1] * DT                          # 剩余累计
        out = np.concatenate([out, rem.reshape(100, 4)[:, 0]])      # 每 chunk 首子步
    return out


def load_run_pool(cfg):
    """装载一个 run 的全部 buffer（含 warmup），返回 obs、nu、标签、delta_used、iter 标签。"""
    files = (["buffer_warmup.npz"] if cfg["warmup"] else []) + \
            [f"buffer_iter_{i:02d}.npz" for i in range(1, cfg["iters"] + 1)]
    obs_l, nu_l, lb_l, dl_l, it_l = [], [], [], [], []
    for f in files:
        z = np.load(f"{cfg['dir']}/{f}")
        assert z["obs"].shape[0] % 100 == 0
        obs_l.append(z["obs"].astype(np.float32))
        nu_l.append((z["base_noise"] + z["delta_used"]).astype(np.float32))
        lb_l.append(remaining_labels(z["oe_sum_steps"]))
        dl_l.append(z["delta_used"].astype(np.float32))
        it_l.append(np.full(z["obs"].shape[0], f, dtype=object))
    return (np.concatenate(obs_l), np.concatenate(nu_l),
            np.concatenate(lb_l).astype(np.float32),
            np.concatenate(dl_l), np.concatenate(it_l))


def fold_seed(name):
    """fold 名派生子 seed（可复现）。"""
    return SEED + zlib.crc32(name.encode()) % 100000


# ================= 任务一：鲁棒损失复核 =================
def train_fold(loss_type, val_name, pools):
    """训练一个 fold。loss_type ∈ {huber, loglabel}；返回指标字典（含 val 预测用于 pairwise）。"""
    from steering.cost_critic import CostCritic
    train_names = [n for n in RUNS if n != val_name]
    Xtr = np.concatenate([np.concatenate([pools[n][0], pools[n][1]], 1) for n in train_names])
    ytr = np.concatenate([pools[n][2] for n in train_names])
    Xv = np.concatenate([pools[val_name][0], pools[val_name][1]], 1)
    yv = pools[val_name][2]
    seed = fold_seed(val_name + "_" + loss_type)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CostCritic(obs_dim=23, noise_dim=28, hidden=256).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt = torch.tensor(Xtr, device=DEVICE)
    Xvt = torch.tensor(Xv, device=DEVICE)
    yvt = torch.tensor(yv, device=DEVICE)
    # log-label：训练目标变换到 log1p 空间
    if loss_type == "loglabel":
        if float(ytr.min()) < 0 or float(yv.min()) < 0:
            raise ValueError(f"发现负标签（train min={ytr.min()}, val min={yv.min()}），"
                             "log1p 不可用，停止并报告。")
        yt = torch.tensor(np.log1p(ytr), device=DEVICE)
    else:
        yt = torch.tensor(ytr, device=DEVICE)
    n_tr = Xt.shape[0]
    mbs = min(MB, n_tr)
    ratio_curve = []
    for step in range(STEPS):
        idx = torch.randint(0, n_tr, (mbs,), device=DEVICE)
        pred = model(Xt[idx, :23], Xt[idx, 23:])
        if loss_type == "huber":
            loss = torch.nn.functional.smooth_l1_loss(pred, yt[idx], beta=1.0)
        else:  # loglabel：log1p 空间 MSE
            loss = torch.nn.functional.mse_loss(pred, yt[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % LOG_EVERY == 0:
            with torch.no_grad():
                pv_ck = model(Xvt[:, :23], Xvt[:, 23:])
            if loss_type == "loglabel":
                pv_ck = torch.expm1(pv_ck)          # 映射回原标签空间
            mae_ck = float((pv_ck - yvt).abs().mean())
            naive_ck = float((yvt - float(ytr.mean())).abs().mean())
            ratio_curve.append(round(mae_ck / max(naive_ck, 1e-12), 4))
    with torch.no_grad():
        pv = model(Xvt[:, :23], Xvt[:, 23:])
    if loss_type == "loglabel":
        pv = torch.expm1(pv)
    pv_np = pv.cpu().numpy()
    val_mae = float(np.abs(pv_np - yv).mean())
    naive_mae = float(np.abs(yv - ytr.mean()).mean())
    ratio = val_mae / max(naive_mae, 1e-12)
    rho, _ = spearmanr(pv_np, yv)
    return {
        "train_runs": train_names, "n_train": int(n_tr), "n_val": int(Xv.shape[0]),
        "val_mae": round(val_mae, 6), "naive_mae": round(naive_mae, 6),
        "ratio": round(ratio, 4), "spearman_rho": round(float(rho), 4),
        "val_ratio_curve": ratio_curve, "final_loss": round(float(loss.detach().cpu()), 6),
        "seed": seed,
    }, pv_np, yv


def pairwise_ranking(pred, label, seed):
    """val 集随机抽 1e6 对 (i,j)：sign(pred_i−pred_j)==sign(lb_i−lb_j) 的比例。
    平局（pred 或 label 差为 0）不计入分母，报告平局占比。
    bootstrap CI95：B=1000，对抽样的 pair 列表（有效对指示数组）重采样。"""
    rng = np.random.default_rng(seed)
    n = len(label)
    i = rng.integers(0, n, N_PAIRS)
    j = rng.integers(0, n, N_PAIRS)
    pd = np.sign(pred[i] - pred[j])
    ld = np.sign(label[i] - label[j])
    valid = (pd != 0) & (ld != 0)
    tie_frac = float(1.0 - valid.mean())
    ind = (pd[valid] == ld[valid]).astype(np.float64)     # 有效对的命中指示
    acc = float(ind.mean())
    # bootstrap：对 pair 列表重采样（分块进行，控制内存）
    m = len(ind)
    stats = np.empty(BOOT_B, dtype=np.float64)
    CH = 50
    for b0 in range(0, BOOT_B, CH):
        b1 = min(b0 + CH, BOOT_B)
        sel = rng.integers(0, m, (b1 - b0, m), dtype=np.int64)
        stats[b0:b1] = ind[sel].mean(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"n_pairs": N_PAIRS, "n_valid": int(m), "tie_frac": round(tie_frac, 6),
            "acc": round(acc, 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6),
            "boot_B": BOOT_B}


def task1():
    log("任务一 装载 4 个 run 的池化数据 ...")
    pools = {name: load_run_pool(cfg) for name, cfg in RUNS.items()}
    # log-label 前置检查：标签须 ≥0（remaining fti 理论上非负）
    min_lb = min(float(p[2].min()) for p in pools.values())
    log(f"  全池标签 min={min_lb:.6f}（log1p 前置检查）")
    RESULTS["tasks"]["t1_label_min"] = min_lb
    if min_lb < 0:
        RESULTS["tasks"]["t1_abort"] = "发现负标签，log-label 不可用，任务一停止。"
        log("!! 负标签，停止任务一")
        return None

    # MSE：直接引用 D2 已跑结果（不重跑）
    d2 = json.load(open(D2_JSON))
    mse_folds = {}
    for name, f in d2["modules"]["m1"]["folds"].items():
        mse_folds[name] = {k: f[k] for k in ("train_runs", "n_train", "n_val", "val_mae",
                                             "naive_mae", "ratio", "spearman_rho",
                                             "val_ratio_curve", "final_loss")}
        mse_folds[name]["pairwise"] = None   # D2 未存档 val 预测值，pairwise 不可得
    mse_block = {"folds": mse_folds,
                 "source": "d2_2026-12-05/d2_results.json modules.m1（原预注册结果，未重跑）",
                 "pairwise_note": "D2 仅存档标量指标未存档 val 预测，MSE 的 pairwise ranking 不可得；"
                                  "闸门 0 仅依赖 Huber/log-label，不受影响。"}

    losses_out = {"mse": mse_block}
    for loss_type in ("huber", "loglabel"):
        folds, pair_acc_list, ci_lo_list, ratio_list = {}, [], [], []
        for val_name in RUNS:
            log(f"  [{loss_type}] fold val={val_name} 训练 ...")
            met, pv, yv = train_fold(loss_type, val_name, pools)
            pw = pairwise_ranking(pv, yv, fold_seed(val_name + "_pw"))
            met["pairwise"] = pw
            folds[val_name] = met
            ratio_list.append(met["ratio"])
            pair_acc_list.append(pw["acc"])
            ci_lo_list.append(pw["ci_lo"])
            log(f"    MAE={met['val_mae']:.4f} naive={met['naive_mae']:.4f} "
                f"ratio={met['ratio']:.4f} ρ={met['spearman_rho']:.4f} "
                f"pw_acc={pw['acc']:.4f} CI=[{pw['ci_lo']:.4f},{pw['ci_hi']:.4f}] "
                f"tie={pw['tie_frac']:.4f}")
        med_acc = float(np.median(pair_acc_list))
        cond1 = all(r < 1 for r in ratio_list)            # 4 折全部 ratio<1
        cond2 = med_acc >= 0.60                            # 中位 acc ≥0.60
        cond3 = all(c > 0.5 for c in ci_lo_list)          # 逐折 CI 下限 >0.5
        losses_out[loss_type] = {
            "folds": folds,
            "median_pairwise_acc": round(med_acc, 6),
            "median_rho": round(float(np.median([f["spearman_rho"] for f in folds.values()])), 4),
            "gate_conds": {"all_ratio_lt1": bool(cond1),
                           "median_acc_ge_0p60": bool(cond2),
                           "all_ci_lo_gt_0p5": bool(cond3)},
        }
        log(f"  [{loss_type}] ratio<1 全折={cond1} 中位acc={med_acc:.4f}≥0.60={cond2} "
            f"CI下限全>0.5={cond3}")

    # 闸门 0 判定：Huber 或 log-label 满足全部三条 → 通过
    per_loss_pass = {lt: all(losses_out[lt]["gate_conds"].values())
                     for lt in ("huber", "loglabel")}
    gate_pass = any(per_loss_pass.values())
    out = {"losses": losses_out,
           "gate0": {"rule": "Huber 或 log-label 满足：① 4 折 ratio 全<1；② pairwise acc 中位数 ≥0.60；"
                             "③ 逐折 CI 下限 >0.5 → 通过（任一条件不满足→不通过）。基于实测判定。",
                     "per_loss_pass": per_loss_pass, "pass": bool(gate_pass)}}
    RESULTS["tasks"]["t1"] = out
    log(f"任务一 闸门0 判定: pass={gate_pass} per_loss={per_loss_pass}")
    return out


# ================= 任务二：观测性杠杆诊断 =================
def task2():
    log("任务二 观测性杠杆诊断 ...")
    chunk_rows, ep_rows = [], []
    per_run, per_run_iter = {}, {}
    pooled_dn, pooled_lb = [], []
    for name, cfg in RUNS.items():
        obs, nu, lb, dl, it = load_run_pool(cfg)
        dn = np.linalg.norm(dl, axis=1)                   # ‖Δ‖ 逐 chunk
        rho, _ = spearmanr(dn, lb)
        per_run[name] = {"n": int(len(dn)), "tr": cfg["tr"],
                         "spearman_rho_dn_label": round(float(rho), 4),
                         "dn_mean": round(float(dn.mean()), 6),
                         "dn_p50": round(float(np.percentile(dn, 50)), 6),
                         "dn_p90": round(float(np.percentile(dn, 90)), 6),
                         "dn_max": round(float(dn.max()), 6),
                         "frac_dn_eq0": round(float((dn == 0).mean()), 4)}
        pooled_dn.append(dn); pooled_lb.append(lb)
        # 逐 run×iter 分层 ρ（观察 iter 间混淆）
        it_tab = {}
        for tag in np.unique(it):
            m = it == tag
            if m.sum() > 10 and dn[m].std() > 1e-12 and lb[m].std() > 1e-12:
                r2, _ = spearmanr(dn[m], lb[m])
                it_tab[tag] = {"n": int(m.sum()), "rho": round(float(r2), 4),
                               "dn_mean": round(float(dn[m].mean()), 6)}
        per_run_iter[name] = it_tab
        # 分箱（按各 run tr 归一）：r=‖Δ‖/tr ∈ {0} / (0,0.5] / (0.5,1] / >1
        r = dn / cfg["tr"]
        bins = {"r_eq_0": r == 0, "r_le_0p5": (r > 0) & (r <= 0.5),
                "r_le_1": (r > 0.5) & (r <= 1.0), "r_gt_1": r > 1.0}
        bin_tab = {}
        for bn, m in bins.items():
            if m.sum() > 0:
                bin_tab[bn] = {"n": int(m.sum()),
                               "label_mean": round(float(lb[m].mean()), 4),
                               "label_median": round(float(np.median(lb[m])), 4),
                               "label_p90": round(float(np.percentile(lb[m], 90)), 4)}
        per_run[name]["bins_by_norm_ratio"] = bin_tab
        # episode 级：realized fti 与 ep 均值 ‖Δ‖
        n_ep = len(dn) // 100
        # episode 级：realized fti = oe_sum_steps.sum()*0.05（逐 ep），ep 均值 ‖Δ‖
        files = (["buffer_warmup.npz"] if cfg["warmup"] else []) + \
                [f"buffer_iter_{i:02d}.npz" for i in range(1, cfg["iters"] + 1)]
        ep_fti_l, ep_dn_l = [], []
        off = 0
        for f in files:
            z = np.load(f"{cfg['dir']}/{f}")
            n_rows = z["obs"].shape[0]
            ne = n_rows // 100
            ep_fti_l.append(z["oe_sum_steps"].reshape(ne, 400).sum(axis=1) * DT)
            ep_dn_l.append(dn[off:off + n_rows].reshape(ne, 100).mean(axis=1))
            off += n_rows
        ep_fti = np.concatenate(ep_fti_l)
        ep_dn = np.concatenate(ep_dn_l)
        rho_ep, _ = spearmanr(ep_dn, ep_fti)
        per_run[name]["episode"] = {"n_ep": int(n_ep),
                                    "spearman_rho_epdn_epfti": round(float(rho_ep), 4),
                                    "ep_fti_mean": round(float(ep_fti.mean()), 4),
                                    "ep_fti_std": round(float(ep_fti.std()), 4)}
        chunk_rows.append((name, float(rho_ep)))
        log(f"  {name}: chunk ρ(‖Δ‖,label)={per_run[name]['spearman_rho_dn_label']:.4f} "
            f"ep ρ={rho_ep:.4f} dn_p50={per_run[name]['dn_p50']:.4f} tr={cfg['tr']}")

    dn_all = np.concatenate(pooled_dn)
    lb_all = np.concatenate(pooled_lb)
    rho_all, _ = spearmanr(dn_all, lb_all)
    pooled = {"n": int(len(dn_all)), "spearman_rho_dn_label": round(float(rho_all), 4)}
    log(f"  全池: n={pooled['n']} ρ={rho_all:.4f}")
    out = {"pooled": pooled, "per_run": per_run, "per_run_iter_stratified": per_run_iter,
           "note": "观测性分析：obs 特征未控制，iter 间 steering 参数漂移构成混淆；"
                   "分层（逐 run×iter）ρ 用于展示混淆存在，不作因果解释。"}
    RESULTS["tasks"]["t2"] = out
    return out


# ================= 报告生成 =================
def gen_report():
    t1 = RESULTS["tasks"].get("t1")
    t2 = RESULTS["tasks"]["t2"]
    if t1 is None:
        return "# D2+ 复核诊断报告\n\n任务一因发现负标签中止：" + \
               RESULTS["tasks"].get("t1_abort", "")
    L = []
    L.append("# D2+ 复核诊断报告（2026-12-05）\n")
    L.append("数据：steering_pilot_v2/v3/v4a/v5_2026-12-04 全部 buffer（含 v4a/v5 warmup），只读；"
             "全程离线，seed=20261205。任务一为闸门 0 的数据基础（鲁棒损失复核，预注册判据写死）；"
             "任务二为探索性观测性杠杆诊断（不作闸门）。\n")

    # ---- 任务一 ----
    L.append("\n## 任务一：critic 鲁棒损失复核（LORO 4 折）\n")
    L.append(f"CostCritic(51→256→256→1)，Adam lr=3e-4，minibatch 8192，{STEPS} 步，"
             f"seed=20261205（各 fold 用 fold 名派生子 seed）。标签=remaining oe_fti（全池 "
             f"min={RESULTS['tasks']['t1_label_min']:.4f} ≥0，log1p 前置检查通过）。"
             "naive=该折训练池全局均值常数预测。MSE 为原预注册结果（引自 "
             "d2_2026-12-05/d2_results.json，未重跑）；Huber（SmoothL1 β=1.0）与 "
             "log-label（log1p 空间 MSE、expm1 映回）为本次鲁棒性复核。三者并列展示。\n")
    loss_names = {"mse": "MSE（原预注册，引用 D2）", "huber": "Huber β=1.0",
                  "loglabel": "log-label（log1p 空间）"}
    for lt in ("mse", "huber", "loglabel"):
        blk = t1["losses"][lt]
        L.append(f"### {loss_names[lt]}\n")
        if lt == "mse":
            L.append(f"来源：{blk['source']}。{blk['pairwise_note']}\n")
        L.append("| val run | n_train | n_val | val MAE | naive MAE | ratio | Spearman ρ |")
        L.append("|---|---|---|---|---|---|---|")
        for name, f in blk["folds"].items():
            L.append(f"| {name} | {f['n_train']} | {f['n_val']} | {f['val_mae']:.4f} | "
                     f"{f['naive_mae']:.4f} | {f['ratio']:.4f} | {f['spearman_rho']:.4f} |")
        if lt != "mse":
            L.append(f"\nρ 中位数={blk['median_rho']:.4f}。收敛证据（每 250 步 val ratio）："
                     + "；".join(f"{n}: {['%.3f' % v for v in f['val_ratio_curve']]}"
                                 for n, f in blk["folds"].items()) + "\n")
        else:
            L.append("\n")

    L.append("\n### pairwise ranking accuracy（val 集 1e6 随机对，平局不计分母，bootstrap CI95 B=1000）\n")
    L.append("| 损失 | val run | acc | CI95 lo | CI95 hi | 平局占比 | 有效对数 |")
    L.append("|---|---|---|---|---|---|---|")
    for lt in ("mse", "huber", "loglabel"):
        blk = t1["losses"][lt]
        for name, f in blk["folds"].items():
            pw = f.get("pairwise")
            if pw is None:
                L.append(f"| {loss_names[lt]} | {name} | — | — | — | — | — |")
            else:
                L.append(f"| {loss_names[lt]} | {name} | {pw['acc']:.4f} | {pw['ci_lo']:.4f} | "
                         f"{pw['ci_hi']:.4f} | {pw['tie_frac']:.4f} | {pw['n_valid']} |")
    for lt in ("huber", "loglabel"):
        L.append(f"\n{loss_names[lt]}：pairwise acc 中位数 = {t1['losses'][lt]['median_pairwise_acc']:.4f}")

    L.append("\n### 闸门 0 判定（预注册写死，基于实测）\n")
    L.append(f"规则：{t1['gate0']['rule']}\n")
    L.append("| 条件 | Huber | log-label |")
    L.append("|---|---|---|")
    cond_rows = [("① 4 折 ratio 全 <1", "all_ratio_lt1"),
                 ("② pairwise acc 中位数 ≥0.60", "median_acc_ge_0p60"),
                 ("③ 逐折 CI 下限 >0.5", "all_ci_lo_gt_0p5")]
    for label, key in cond_rows:
        row = f"| {label} |"
        for lt in ("huber", "loglabel"):
            ok = t1["losses"][lt]["gate_conds"][key]
            row += f" {'✅' if ok else '❌'} |"
        L.append(row)
    L.append("| **判定** | " + " | ".join(f"{'**通过**' if t1['gate0']['per_loss_pass'][lt] else '**不通过**'}"
                                          for lt in ("huber", "loglabel")) + " |")
    L.append(f"\n**闸门 0 总判定：{'✅ 通过' if t1['gate0']['pass'] else '❌ 不通过'}**"
             f"（Huber {'通过' if t1['gate0']['per_loss_pass']['huber'] else '不通过'}；"
             f"log-label {'通过' if t1['gate0']['per_loss_pass']['loglabel'] else '不通过'}；"
             "「或」语义：任一鲁棒损失全条件满足即通过）。\n")
    L.append("报告纪律：MSE（原预注册）、Huber 与 log-label（鲁棒性复核）三者并列展示，"
             "未只展示翻正结果；未追加任何新门槛。\n")

    # ---- 任务二 ----
    L.append("\n## 任务二：观测性杠杆诊断（探索性，不作闸门）\n")
    L.append("**措辞纪律**：以下仅为「池化数据中的观测性杠杆诊断」。obs 特征未控制、"
             "iter 间 steering 参数漂移构成混淆；不得解读为因果干预上限，不得据此取消或支持"
             "任何后续实验；即使相关≈0 也只是校准预期。\n")
    L.append("### ‖Δ‖（delta_used 逐行 L2 范数）vs chunk 标签 Spearman ρ\n")
    L.append("| run | n | tr | ρ(chunk) | ρ(ep：ep均值‖Δ‖ vs realized fti) | ‖Δ‖ p50 | ‖Δ‖ p90 | ‖Δ‖=0 占比 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, ro in t2["per_run"].items():
        L.append(f"| {name} | {ro['n']} | {ro['tr']} | {ro['spearman_rho_dn_label']:.4f} | "
                 f"{ro['episode']['spearman_rho_epdn_epfti']:.4f} | {ro['dn_p50']:.4f} | "
                 f"{ro['dn_p90']:.4f} | {ro['frac_dn_eq0']:.4f} |")
    L.append(f"| **全池** | {t2['pooled']['n']} | — | **{t2['pooled']['spearman_rho_dn_label']:.4f}** | — | — | — | — |")
    L.append("\n### 按 ‖Δ‖/tr（各 run tr 归一）分箱的 chunk 标签统计\n")
    bin_names = {"r_eq_0": "r=0", "r_le_0p5": "0<r≤0.5", "r_le_1": "0.5<r≤1", "r_gt_1": "r>1（截断档）"}
    for name, ro in t2["per_run"].items():
        L.append(f"#### {name}（tr={ro['tr']}）\n")
        L.append("| 分箱 | n | label mean | median | p90 |")
        L.append("|---|---|---|---|---|")
        for bn, bt in ro["bins_by_norm_ratio"].items():
            L.append(f"| {bin_names[bn]} | {bt['n']} | {bt['label_mean']:.4f} | "
                     f"{bt['label_median']:.4f} | {bt['label_p90']:.4f} |")
        L.append("")
    L.append("### 分层（逐 run×iter）ρ：混淆展示\n")
    L.append("| run | iter 文件 | n | ρ | ‖Δ‖ mean |")
    L.append("|---|---|---|---|---|")
    for name, tab in t2["per_run_iter_stratified"].items():
        for tag, it in tab.items():
            L.append(f"| {name} | {tag} | {it['n']} | {it['rho']:.4f} | {it['dn_mean']:.4f} |")
    L.append("\nepisode 级 realized fti = oe_sum_steps.sum()*0.05（逐 ep）；ep 均值 ‖Δ‖ 为其 100 chunk 平均。"
             "iter 间 ‖Δ‖ 分布随 steering 参数漂移（见各 run 逐 iter ‖Δ‖ mean 变化），构成时间混淆；"
             "obs 未控制，状态分布随迭代偏移亦构成混淆。相关数值仅用于校准预期。\n")

    L.append("\n---\n")
    L.append("产物：d2plus_results.json（全部数值）+ 本报告。脚本 steering/d2plus.py。")
    return "\n".join(L)


def main():
    task1()
    task2()
    RESULTS["elapsed_s"] = round(time.time() - T0, 1)
    json.dump(RESULTS, open(f"{OUTDIR}/d2plus_results.json", "w"),
              ensure_ascii=False, indent=2, default=str)
    open(f"{OUTDIR}/d2plus_report.md", "w").write(gen_report())
    log(f"[D2+ DONE] elapsed={RESULTS['elapsed_s']}s → {OUTDIR}/d2plus_results.json + d2plus_report.md")


if __name__ == "__main__":
    main()
