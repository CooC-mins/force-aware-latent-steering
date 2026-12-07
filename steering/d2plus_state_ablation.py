#!/usr/bin/env python3
"""D2+ state-only 消融：CostCritic 只输入 23 维 obs（丢弃 28 维 nu=base_noise+delta_used）。

目的：检验「critic 只是从状态/进度推断剩余力（state-dominance）」假设。
若 C(s) 单独即可达到与 C(s,Δ) 相当的 MAE ratio(<1) 与 pairwise acc(~0.8+)，
则说明排序信号主要由状态承载；若 C(s) 明显更差，则说明 ∇_Δ C 含真实动作梯度信息。
仅限离线可学习性结论，不涉及行为 steering 有效性。

复用 steering/d2plus.py 的：
  - RUNS / load_run_pool / remaining_labels（同一池化数据与精确标签）
  - fold_seed（同一种子派生；为与冻结的 C(s,Δ) Huber 运行严格可比，
    训练种子直接复用 fold_seed(val+"_huber")，pairwise 种子复用 fold_seed(val+"_pw")）
  - pairwise_ranking（同 1e6 随机对、平局排除、bootstrap B=1000 CI95）
  - 训练超参：Huber=smooth_l1(beta=1.0)、Adam lr=3e-4、minibatch 8192、5000 步
唯一差异：模型输入仅为 obs(23)。不修改 d2plus.py。
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
import numpy as np
import torch
from scipy.stats import spearmanr

# 复用 d2plus 的数据管线 / 划分 / 种子 / pairwise / 超参（导入即执行其文件头，含 chdir 约定）
from steering.d2plus import (RUNS, SEED, DEVICE, STEPS, LOG_EVERY, MB, LR,
                             load_run_pool, fold_seed, pairwise_ranking)

from steering.cost_critic import CostCritic

OUTDIR = "m1_gate_2026-12-07"
D2PLUS_JSON = "d2plus_2026-12-05/d2plus_results.json"
os.makedirs(OUTDIR, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:8.1f}s] {msg}", flush=True)


def train_fold_state(val_name, pools):
    """与 d2plus.train_fold('huber', ...) 完全同流程，唯一差异：X 只取 obs(23)。

    CostCritic(obs_dim=23, noise_dim=0) 时第一层为 Linear(23,256)；
    forward 中 noise.reshape(n,-1) 对 (n,0) 空张量得 (n,0)，cat 后仍为 23 维，
    已验证可优雅处理空 noise。为与冻结 C(s,Δ) Huber 运行严格可比，
    训练种子复用 fold_seed(val_name+'_huber')。"""
    train_names = [n for n in RUNS if n != val_name]
    Xtr = np.concatenate([pools[n][0] for n in train_names])          # 仅 obs(23)
    ytr = np.concatenate([pools[n][2] for n in train_names])
    Xv = pools[val_name][0]
    yv = pools[val_name][2]
    seed = fold_seed(val_name + "_huber")   # 与冻结 Huber 折同种子（见 docstring）
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CostCritic(obs_dim=23, noise_dim=0, hidden=256).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt = torch.tensor(Xtr, device=DEVICE)
    Xvt = torch.tensor(Xv, device=DEVICE)
    yvt = torch.tensor(yv, device=DEVICE)
    yt = torch.tensor(ytr, device=DEVICE)
    n_tr = Xt.shape[0]
    mbs = min(MB, n_tr)
    ratio_curve = []
    empty_tr = torch.empty((mbs, 0), device=DEVICE)
    empty_v = torch.empty((Xvt.shape[0], 0), device=DEVICE)
    for step in range(STEPS):
        idx = torch.randint(0, n_tr, (mbs,), device=DEVICE)
        pred = model(Xt[idx], empty_tr)
        loss = torch.nn.functional.smooth_l1_loss(pred, yt[idx], beta=1.0)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % LOG_EVERY == 0:
            with torch.no_grad():
                pv_ck = model(Xvt, empty_v)
            mae_ck = float((pv_ck - yvt).abs().mean())
            naive_ck = float((yvt - float(ytr.mean())).abs().mean())
            ratio_curve.append(round(mae_ck / max(naive_ck, 1e-12), 4))
    with torch.no_grad():
        pv = model(Xvt, empty_v)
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


def main():
    log("装载 4 个 run 的池化数据（与 D2+ 同一管线） ...")
    pools = {name: load_run_pool(cfg) for name, cfg in RUNS.items()}

    folds, pair_acc_list, ci_lo_list, ratio_list = {}, [], [], []
    for val_name in RUNS:
        log(f"  [state-only] fold val={val_name} 训练 ...")
        met, pv, yv = train_fold_state(val_name, pools)
        pw = pairwise_ranking(pv, yv, fold_seed(val_name + "_pw"))   # 同 D2+ 种子
        met["pairwise"] = pw
        folds[val_name] = met
        ratio_list.append(met["ratio"])
        pair_acc_list.append(pw["acc"])
        ci_lo_list.append(pw["ci_lo"])
        log(f"    MAE={met['val_mae']:.4f} naive={met['naive_mae']:.4f} "
            f"ratio={met['ratio']:.4f} ρ={met['spearman_rho']:.4f} "
            f"pw_acc={pw['acc']:.4f} CI=[{pw['ci_lo']:.4f},{pw['ci_hi']:.4f}]")

    med_acc = float(np.median(pair_acc_list))
    gate_conds = {"all_ratio_lt1": bool(all(r < 1 for r in ratio_list)),
                  "median_acc_ge_0p60": bool(med_acc >= 0.60),
                  "all_ci_lo_gt_0p5": bool(all(c > 0.5 for c in ci_lo_list))}

    # 对比块：从冻结的 d2plus_results.json 程序化读取 C(s,Δ) Huber 数值
    d2p = json.load(open(D2PLUS_JSON))
    hub = d2p["tasks"]["t1"]["losses"]["huber"]
    comparison = {"source": D2PLUS_JSON + " tasks.t1.losses.huber（冻结存档，只读）",
                  "folds": {name: {"ratio": f["ratio"], "val_mae": f["val_mae"],
                                   "naive_mae": f["naive_mae"],
                                   "spearman_rho": f["spearman_rho"],
                                   "pairwise_acc": f["pairwise"]["acc"],
                                   "pairwise_ci_lo": f["pairwise"]["ci_lo"],
                                   "pairwise_ci_hi": f["pairwise"]["ci_hi"]}
                            for name, f in hub["folds"].items()},
                  "median_pairwise_acc": hub["median_pairwise_acc"],
                  "median_rho": hub["median_rho"]}

    out = {"seed": SEED, "device": DEVICE,
           "variant": "state-only C(s)：CostCritic(obs_dim=23, noise_dim=0)，其余与 D2+ Huber 完全一致",
           "folds": folds,
           "median_pairwise_acc": round(med_acc, 6),
           "median_rho": round(float(np.median([f["spearman_rho"] for f in folds.values()])), 4),
           "gate0_style_check": gate_conds,
           "gate0_style_pass": bool(all(gate_conds.values())),
           "comparison_frozen_C_s_delta_huber": comparison,
           "elapsed_s": round(time.time() - T0, 1)}
    json.dump(out, open(f"{OUTDIR}/d2plus_state_only_ablation.json", "w"),
              ensure_ascii=False, indent=2, default=str)
    log(f"[DONE] elapsed={out['elapsed_s']}s → {OUTDIR}/d2plus_state_only_ablation.json "
        f"gate0_style_pass={out['gate0_style_pass']}")


if __name__ == "__main__":
    main()
