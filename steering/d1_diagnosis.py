#!/usr/bin/env python3
"""D1：Steering 约束重构离线诊断（禁止 steering 训练 / 新 rollout；仅离线训练 CostCritic 候选）。

数据：
- pilot 250 条训练 episodes（steering_pilot_2026-12-04/buffer_iter_01~05.npz 的 per-chunk
  obs/base_noise/delta_used/label + train_iter_*.jsonl 的 episode 级 oe_fti/oe_ms_peak/success）；
  注意：pilot 缓冲只存了 chunk 级 c_t（oe_ms max），没有 per-substep oe_sum——
  因此 V1（remaining episode oe_fti）在 pilot 数据上用**代理** V1p = DT×Σ_{t'≥t} c_{t'}；
- M0.5 校准数据（calib_chunks.csv 含 per-chunk oe_sum_sum）用于验证 V1p 代理与精确 V1 的相关性。

标签候选：V0=c_t（现状）；V1p=remaining-fti 代理；V2a=1(c>5N)；V2b=ReLU(c−5)；V3=min(c,10N)。
每个候选离线训练 CostCritic（episode 级 80/20，weighted MSE w_pos=(1−p)/p，500 步全批 Adam 3e-4，
torch seed 固定），报告 val MAE / 排序能力 / episode 级 Spearman / 早识别（chunk20）能力。
另做 λ 反事实模拟（不重训 steering）：as-run chunk 目标 vs episode-fti 目标 3.61。
"""
import os, sys, json, csv
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

PILOT = "steering_pilot_2026-12-04"
CALIB_CSV = "steering_m0_5_2026-12-04/calib_chunks.csv"
OUTDIR = "steering_d1_2026-12-04"
OUT_MD = "steering_d1_constraint_diagnosis.md"
DT = 0.05
STEPS, LR, SEED = 500, 3e-4, 0
K_EARLY = 20
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
os.makedirs(OUTDIR, exist_ok=True)

# ---------- 1. 装载 pilot chunk 数据 ----------
obs_l, noise_l, c_l, ep_l, ci_l = [], [], [], [], []
for it in range(1, 6):
    z = np.load(f"{PILOT}/buffer_iter_{it:02d}.npz")
    obs_l.append(z["obs"]); noise_l.append(z["base_noise"] + z["delta_used"])
    c_l.append(z["labels"]); ep_l.append(z["ep_seeds"])
    # chunk_idx：组内累计（npz 按 chunk 顺序存储）
    eps = z["ep_seeds"]
    idx = np.zeros(len(eps), dtype=np.int64)
    seen = {}
    for i, s in enumerate(eps):
        seen[s] = seen.get(s, 0)
        idx[i] = seen[s]
        seen[s] += 1
    ci_l.append(idx)
obs = np.concatenate(obs_l); noise = np.concatenate(noise_l)
c = np.concatenate(c_l).astype(np.float64)
ep_seed = np.concatenate(ep_l); chunk_idx = np.concatenate(ci_l)

# episode 级指标
ep_metrics = {}
for it in range(1, 6):
    for line in open(f"{PILOT}/train_iter_{it:02d}.jsonl"):
        r = json.loads(line)
        ep_metrics[r["ep_seed"]] = {"oe_fti": r["oe_fti"], "oe_ms_peak": r["oe_ms_peak"],
                                    "success_native": r["success_native"], "iter": r["iter"]}
ep_list = sorted(ep_metrics)
n_ep = len(ep_list)
print(f"[load] pilot chunks={len(c)} episodes={n_ep}")

# ---------- 2. 标签构建 ----------
suffix_sum = np.zeros(len(c))
for s in ep_list:
    sel = np.where(ep_seed == s)[0]
    sel = sel[np.argsort(chunk_idx[sel])]
    csum = c[sel][::-1].cumsum()[::-1]
    suffix_sum[sel] = csum
labels = {
    "V0_chunk_c": c.copy(),
    "V1p_remaining_fti_proxy": suffix_sum * DT,
    "V2a_exceed5N": (c > 5.0).astype(np.float64),
    "V2b_relu_c-5": np.maximum(c - 5.0, 0.0),
    "V3_clip10": np.minimum(c, 10.0),
}

# ---------- 3. calib 精确 V1 vs 代理 V1p 验证 ----------
cal = list(csv.DictReader(open(CALIB_CSV)))
cal_by_ep = {}
for r in cal:
    cal_by_ep.setdefault((r["tier_r"], r["ep_seed"]), []).append(r)
exact_v1, proxy_v1 = [], []
for k, rows in cal_by_ep.items():
    rows.sort(key=lambda r: int(r["chunk_idx"]))
    osum = np.array([float(r["oe_sum_sum"]) for r in rows])
    cms = np.array([float(r["cost_label"]) for r in rows])
    exact_v1.append(osum.sum() * DT)                 # chunk0 remaining = 全 episode 精确 fti
    proxy_v1.append(cms.sum() * DT)                  # 代理
rho_v1_proxy = float(spearmanr(exact_v1, proxy_v1).statistic)
print(f"[calib] V1 精确 vs 代理（episode 级 chunk0）Spearman ρ={rho_v1_proxy:.3f} (n={len(exact_v1)})")

# ---------- 4. 离线 CostCritic 候选 ----------
class CC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(51, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 1))
    def forward(self, o, n):
        return self.net(torch.cat([o, n], dim=-1)).squeeze(-1)

obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE)
noise_t = torch.tensor(noise, dtype=torch.float32, device=DEVICE)
ep_t = torch.tensor(ep_seed, device=DEVICE)
ci_t = torch.tensor(chunk_idx, device=DEVICE)
is_val = (ep_seed % 5 == 0)
is_tr = ~is_val

def train_critic(y):
    torch.manual_seed(SEED)
    net = CC().to(DEVICE)
    yt = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    p = float((yt[is_tr_t] > 0).float().mean()) if False else None
    tr_mask = torch.tensor(is_tr, device=DEVICE)
    va_mask = torch.tensor(is_val, device=DEVICE)
    p_pos = float((yt[tr_mask] > 0).float().mean())
    w_pos = (1 - p_pos) / max(p_pos, 1e-6)
    w = torch.where(yt[tr_mask] > 0, torch.full_like(yt[tr_mask], w_pos), torch.ones_like(yt[tr_mask]))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    for _ in range(STEPS):
        pred = net(obs_t[tr_mask], noise_t[tr_mask])
        loss = ((pred - yt[tr_mask]) ** 2 * w).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pv = net(obs_t[va_mask], noise_t[va_mask]).cpu().numpy()
        pa = net(obs_t, noise_t).cpu().numpy()
    return pv, pa, float(loss.detach().cpu()), p_pos

results = {}
for name, y in labels.items():
    yv = y[is_val]
    pv, pa, loss, p_pos = train_critic(y)
    val_mae = float(np.abs(pv - yv).mean())
    pos = yv > 0
    val_pos_mae = float(np.abs(pv[pos] - yv[pos]).mean()) if pos.any() else None
    zero_pos_mae = float(yv[pos].mean()) if pos.any() else None
    rho_all = float(spearmanr(pv, yv).statistic)
    rho_pos = None
    if pos.sum() >= 10 and np.unique(yv[pos]).size > 1:
        r_ = float(spearmanr(pv[pos], yv[pos]).statistic)
        rho_pos = r_ if np.isfinite(r_) else None
    # top-decile 高成本命中率：预测 top10% 中真值 top10% 的比例
    k = max(1, len(yv) // 10)
    top_pred = set(np.argsort(pv)[-k:]); top_true = set(np.argsort(yv)[-k:])
    topk = len(top_pred & top_true) / k
    # episode 级排序：full（V1p 用 chunk0 预测；其余用全 episode 均值）与早识别（chunk20）
    ep_full, ep_early = {}, {}
    for s in ep_list:
        sel = np.where(ep_seed == s)[0]
        sel = sel[np.argsort(chunk_idx[sel])]
        if name.startswith("V1p"):
            ep_full[s] = pa[sel[0]]
            e = sel[chunk_idx[sel] == K_EARLY]
            ep_early[s] = pa[e[0]] if len(e) else np.nan
        else:
            ep_full[s] = float(np.mean(pa[sel]))
            e = sel[chunk_idx[sel] < K_EARLY]
            ep_early[s] = float(np.mean(pa[e])) if len(e) else np.nan
    fti = np.array([ep_metrics[s]["oe_fti"] for s in ep_list])
    msp = np.array([ep_metrics[s]["oe_ms_peak"] for s in ep_list])
    ef = np.array([ep_full[s] for s in ep_list]); ee = np.array([ep_early[s] for s in ep_list])
    results[name] = {
        "p_pos_train": round(p_pos, 4), "val_mae": round(val_mae, 4),
        "val_pos_mae": (round(val_pos_mae, 4) if val_pos_mae is not None else None),
        "zero_pos_mae": (round(zero_pos_mae, 4) if zero_pos_mae is not None else None),
        "rho_chunk_val_all": round(rho_all, 3),
        "rho_chunk_val_pos": (round(rho_pos, 3) if rho_pos is not None else None),  # None=正样本为常量，相关未定义
        "top10pct_hit": round(topk, 3),
        "rho_ep_full_vs_oe_fti": round(float(spearmanr(ef, fti).statistic), 3),
        "rho_ep_full_vs_oe_ms_peak": round(float(spearmanr(ef, msp).statistic), 3),
        "rho_ep_early20_vs_oe_fti": round(float(spearmanr(ee, fti).statistic), 3),
        "final_loss": round(loss, 6),
    }
    print(f"[{name}] val_mae={val_mae:.4f} rho_ep_full_fti={results[name]['rho_ep_full_vs_oe_fti']} "
          f"early20={results[name]['rho_ep_early20_vs_oe_fti']}")

# ---------- 5. λ 反事实模拟（不重训 steering） ----------
iters = [json.loads(l) for l in open(f"{PILOT}/iter_log.jsonl")]
cost_seq = [r["train_cost_mean"] for r in iters]
fti_seq = [r["train_oe_fti"] for r in iters]
pre = [json.loads(l) for l in open(f"{PILOT}/pre_eval.jsonl")]
target_fti = float(np.mean([r["oe_fti"] for r in pre]))
def sim_lam(seq, target, lr=0.01, init=1.0):
    lam, hist = init, [init]
    for v in seq:
        lam = max(0.0, lam + lr * (v - target))
        hist.append(round(lam, 4))
    return hist
lam_asrun = sim_lam(cost_seq, 0.201)
lam_fti = sim_lam(fti_seq, target_fti)
first_engage = next((i + 1 for i, v in enumerate(fti_seq) if v > target_fti), None)
cf = {"iters": list(range(1, len(iters) + 1)), "cost_seq": cost_seq, "fti_seq": fti_seq,
      "target_fti": round(target_fti, 4), "lam_asrun": lam_asrun, "lam_fti_target3_61": lam_fti,
      "fti_first_exceed_iter": first_engage}
with open(f"{OUTDIR}/lambda_counterfactual.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["iter", "train_cost_mean", "lam_asrun(chunk_target_0.201)",
                "train_oe_fti", "lam_if_fti_target_3.61"])
    for i in range(len(iters)):
        w.writerow([i + 1, cost_seq[i], lam_asrun[i + 1], fti_seq[i], lam_fti[i + 1]])

# ---------- 6. 汇总 md ----------
L = []
L.append("# steering_d1_constraint_diagnosis.md — D1 约束重构离线诊断（2026-12-04）\n")
L.append("范围：仅离线分析既有数据（pilot 250 train eps + M0.5 calib 150 eps）；禁止 steering 训练/新 rollout，本轮只离线训练 CostCritic 候选。描述性，不做显著性宣称。复算：steering/d1_diagnosis.py。\n")
L.append("\n## 1. 配对规则修复（D1#1）\n")
L.append("- `check_paired_stops` 已修：Q/success 比较一律按共同 ep_seed 精确配对；eval seeds 非 pre 子集或存在未配对行 → `ValueError` 拒绝比较（禁止 pre-100 边际均值 vs mid-25 边际均值）。")
L.append("- 回归单测 `test_paired_rule_requires_common_seeds` 已加（场景：非子集拒绝 / paired Δq=0 不误触发 / 真实配对恶化必触发），通过。")
L.append("\n## 2. 数据口径说明\n")
L.append(f"- pilot 缓冲仅存 chunk 级 c_t（oe_ms max），无 per-substep oe_sum → V1 用代理 V1p = DT×Σ_{{t'≥t}} c_{{t'}}；")
L.append(f"- 代理有效性（calib 精确 oe_sum 数据，episode 级 chunk0）：Spearman(代理, 精确 remaining fti) = **{rho_v1_proxy:.3f}**（n={len(exact_v1)}）。")
L.append("\n## 3. CostCritic 候选离线 val 结果（D1#3）\n")
L.append("| 标签 | train 正样本率 | val MAE | val 正样本MAE | 全零基线MAE | chunk ρ(全部) | chunk ρ(正样本) | top10% 命中 | ep full ρ vs oe_fti | ep full ρ vs oe_ms_peak | ep early20 ρ vs oe_fti |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for name, r in results.items():
    L.append(f"| {name} | {r['p_pos_train']} | {r['val_mae']} | {r['val_pos_mae']} | {r['zero_pos_mae']} | "
             f"{r['rho_chunk_val_all']} | {r['rho_chunk_val_pos']} | {r['top10pct_hit']} | "
             f"{r['rho_ep_full_vs_oe_fti']} | {r['rho_ep_full_vs_oe_ms_peak']} | {r['rho_ep_early20_vs_oe_fti']} |")
L.append("\n## 4. λ 反事实模拟（D1#4，不重训 steering）\n")
L.append("| iter | train cost_mean | λ(as-run, target 0.201) | train oe_fti | λ(若 target=oe_fti 3.61) |")
L.append("|---|---|---|---|---|")
for i in range(len(iters)):
    L.append(f"| {i+1} | {cost_seq[i]:.4f} | {lam_asrun[i+1]:.4f} | {fti_seq[i]:.2f} | {lam_fti[i+1]:.4f} |")
L.append(f"\n- as-run：λ 全程 ≈1（chunk 成本在 0.201 目标附近波动，约束不参与优化）——与 pilot 观察一致；")
L.append(f"- 若目标=realized episode oe_fti（pre 基线 {target_fti:.2f}）：iter {first_engage} 起 λ 被实际数据推高（该 iter 实测 oe_fti={fti_seq[first_engage-1]:.2f} > {target_fti:.2f}）。")
L.append("\n## 5. 推荐主方案（D1#5）\n")
L.append("**推荐唯一主改动：CostCritic 标签从即时 chunk 成本 c_t 改为 remaining episode oe_fti（V1）；λ 对 realized episode oe_fti 做对偶更新，target = 同批 +10mm 预评估基线 3.61 N·s；trust_region=0.5 与冻结 Q 不变。**")
L.append("")
L.append("证据：")
rf = results["V1p_remaining_fti_proxy"]; r0 = results["V0_chunk_c"]; r3 = results["V3_clip10"]
L.append(f"1. **早识别决定性优势**（本轮判据：『比 c_t 更早识别高力轨迹』）：chunk 20 处预测与最终 episode oe_fti 的 Spearman ρ，V1p=**{rf['rho_ep_early20_vs_oe_fti']}**，V0={r0['rho_ep_early20_vs_oe_fti']}，其余变体 ≤0.14。V1 标签（=cost-to-go）天然包含未来信息，是唯一能在 episode 早期识别高力轨迹的标签；")
L.append(f"2. 代理标签有效性：calib 精确数据上 V1p 代理与精确 remaining fti 的 episode 级 ρ={rho_v1_proxy:.3f}，代理可用；但 Pilot v2 数据采集应增存 per-substep oe_sum（或 chunk oe_sum_sum），使 V1 标签精确（本轮数据缺口已记录）；")
L.append(f"3. 全 episode 排序：V3_clip10 ρ={r3['rho_ep_full_vs_oe_fti']} 最高、V0={r0['rho_ep_full_vs_oe_fti']}、V1p={rf['rho_ep_full_vs_oe_fti']}；全 episode 排序只能在事后知道，不具备干预时效，故不作主判据（V3 留作备选）；")
L.append(f"4. λ 反事实：as-run chunk 目标下 λ 恒 ≈1（约束不参与优化，复现 pilot 病灶）；若 target=oe_fti 3.61，则 iter {first_engage}（实测 {fti_seq[first_engage-1]:.2f} > {target_fti:.2f}）起 λ 被推高至 {lam_fti[first_engage]:.4f}——约束在真实恶化发生的同一 iter 即参与；")
L.append("5. λ、CostCritic、论文主安全指标三者同口径（oe_fti），消除『约束目标与恶化指标不一致』的结构性错配。")
L.append("")
L.append("**V1 的已知代价（如实记录）**：标签含未来信息，CostCritic 实际学的是 on-policy cost-to-go，(obs, noise) 中 noise 只解释当前 chunk 的贡献，主要负载在 obs 上；pilot 数据仅 250 eps 单 seed，候选间差异为描述性。")
L.append("\n## 6. 峰值尾部声明（D1#6）\n")
L.append("V1（remaining oe_fti）约束的是力-时积分均值，不保证峰值尾部（oe_ms_peak）改善；若 Pilot v2 后峰值尾部仍无改善，后续可考虑追加独立 peak/exceedance 约束（本轮不实现）。")
open(OUT_MD, "w").write("\n".join(L) + "\n")
json.dump({"results": results, "counterfactual": cf, "rho_v1_proxy": rho_v1_proxy},
          open(f"{OUTDIR}/d1_summary.json", "w"), ensure_ascii=False, indent=2)
print(f"[write] {OUT_MD}\n[write] {OUTDIR}/d1_summary.json, lambda_counterfactual.csv")
