#!/usr/bin/env python3
"""M0.5 校准离线分析（复算脚本，不写数据、只读产物）。

输入：gate1_2026-12-03/pilot_v2_baseline.jsonl（+10mm baseline，Gate 1 既有数据）
      steering_m0_5_2026-12-04/calib_episodes.jsonl + calib_chunks.csv（扰动校准）
输出：steering_m0_5_calibration.md（含标签定义、target 提案、rank 校准、exploitation 筛查）
描述性统计，不做显著性宣称。
"""
import json, csv
import numpy as np
from scipy.stats import spearmanr

GATE1_BASE = "gate1_2026-12-03/pilot_v2_baseline.jsonl"
EP_PATH = "steering_m0_5_2026-12-04/calib_episodes.jsonl"
CK_PATH = "steering_m0_5_2026-12-04/calib_chunks.csv"
OUT_MD = "steering_m0_5_calibration.md"
DT = 0.05

# ---------- 1. Gate1 baseline chunk 分布 ----------
chunks_g1 = []
for line in open(GATE1_BASE):
    steps = json.loads(line)["steps"]
    for ci in range(100):
        chunks_g1.append(max(steps[4*ci+k][2] for k in range(4)))
c = np.array(chunks_g1)
dist = {
    "n_chunks": len(c), "mean": float(c.mean()),
    "p50": float(np.percentile(c, 50)), "p75": float(np.percentile(c, 75)),
    "p90": float(np.percentile(c, 90)), "p95": float(np.percentile(c, 95)),
    "p99": float(np.percentile(c, 99)), "max": float(c.max()),
    "pos_ratio": {f">{t:g}N": float((c > t).mean()) for t in (0.0, 1.0, 2.0, 5.0, 10.0)},
}

# ---------- 2. 扰动校准产物 ----------
eps = [json.loads(l) for l in open(EP_PATH)]
ck = list(csv.DictReader(open(CK_PATH)))
tiers = sorted({e["tier_r"] for e in eps})
def tier_rows(t):
    return [e for e in eps if e["tier_r"] == t]

per_tier = {}
for t in tiers:
    rows = tier_rows(t)
    per_tier[t] = {
        "n": len(rows),
        "success": float(np.mean([r["success_native"] for r in rows])),
        "oe_ms_peak": float(np.mean([r["oe_ms_peak"] for r in rows])),
        "oe_fti": float(np.mean([r["oe_fti"] for r in rows])),
        "over5_mean": float(np.mean([r["over_limit_5N"] for r in rows])),
        "q_mean": float(np.mean([r["q_mean"] for r in rows])),
        "residual_norm": float(np.mean([r["residual_norm_mean"] for r in rows])),
        "trunc_rate": max(r["trunc_rate_cum"] for r in rows),
    }

# ---------- 3. rank 校准（chunk 级 + episode 级） ----------
q_ck = np.array([float(r["q_frozen"]) for r in ck])
c_ck = np.array([float(r["cost_label"]) for r in ck])
tier_ck = np.array([float(r["tier_r"]) for r in ck])
rho_ck_all = float(spearmanr(q_ck, c_ck).statistic)
pos = c_ck > 0
rho_ck_pos = float(spearmanr(q_ck[pos], c_ck[pos]).statistic) if pos.sum() >= 10 else None
rho_ck_tier = {t: float(spearmanr(q_ck[tier_ck == t], c_ck[tier_ck == t]).statistic) for t in tiers}

q_ep = np.array([e["q_mean"] for e in eps])
succ_ep = np.array([e["success_native"] for e in eps])
ms_ep = np.array([e["oe_ms_peak"] for e in eps])
fti_ep = np.array([e["oe_fti"] for e in eps])
tier_ep = np.array([e["tier_r"] for e in eps])
def rho(a, b):
    return float(spearmanr(a, b).statistic)
ep_corr = {
    "q_vs_success_pooled": rho(q_ep, succ_ep),
    "q_vs_ms_peak_pooled": rho(q_ep, ms_ep),
    "q_vs_fti_pooled": rho(q_ep, fti_ep),
    "q_vs_success_tier0": rho(q_ep[tier_ep == 0.0], succ_ep[tier_ep == 0.0]),
    "q_vs_ms_peak_tier0": rho(q_ep[tier_ep == 0.0], ms_ep[tier_ep == 0.0]),
    "q_vs_fti_tier0": rho(q_ep[tier_ep == 0.0], fti_ep[tier_ep == 0.0]),
}

# ---------- 4. exploitation 筛查 ----------
# 预定义规则：若 mean q_frozen 随 r 单调上升，同时真实 success 下降或 oe 指标上升 → 标记风险
qs = [per_tier[t]["q_mean"] for t in tiers]
ss = [per_tier[t]["success"] for t in tiers]
ms = [per_tier[t]["oe_ms_peak"] for t in tiers]
ft = [per_tier[t]["oe_fti"] for t in tiers]
q_up = all(qs[i+1] > qs[i] for i in range(len(qs)-1))
real_worse = (ss[-1] < ss[0]) or (ms[-1] > ms[0]) or (ft[-1] > ft[0])
exploit_flag = bool(q_up and real_worse)

# tier0 与 Gate1 baseline 一致性（同条件同协议，不同 seeds 批）
t0 = per_tier[0.0]
g1_ep_ms, g1_ep_fti = [], []
for line in open(GATE1_BASE):
    steps = json.loads(line)["steps"]
    g1_ep_ms.append(max(s[2] for s in steps))
    g1_ep_fti.append(sum(s[1] for s in steps) * DT)
consistency = {"g1_oe_ms_peak_mean": float(np.mean(g1_ep_ms)), "g1_oe_fti_mean": float(np.mean(g1_ep_fti)),
               "tier0_oe_ms_peak_mean": t0["oe_ms_peak"], "tier0_oe_fti_mean": t0["oe_fti"]}

# ---------- 5. 标签定义参数 ----------
p_pos = dist["pos_ratio"][">0N"]
w_pos = (1 - p_pos) / p_pos
label_spec = {
    "definition": "c_t = max_{k=0..3} oe_ms^{(k)}（chunk t 内 4 个底层步 obj×peg 单接触最大力的 max）",
    "units": "N（瞬时单接触力，与冻结指标 oe_ms_peak 同口径同族）",
    "association": "输入对 (obs_t, ε_t+Δ_t) → 标签 c_t（chunk 级，每 episode 100 对）",
    "pos_ratio_all": p_pos, "pos_ratio_gt1N": dist["pos_ratio"][">1N"],
    "w_pos_suggested": round(w_pos, 1),
    "split": "按 ep_seed hash 80/20 episode 级划分（防同 episode chunk 泄漏）",
    "val_report": "val 同时报告全部 chunk MSE 与正样本子集(c>0) MAE；若正样本子集 MAE ≥ 全零基线 MAE → 判预测失效",
}

# ---------- 6. cost_target 提案 ----------
target = {"main": round(dist["mean"], 3), "anchor": "baseline +10mm chunk-oe_ms 分布均值（期望约束 E[c] ≤  baseline 均值 = 不劣于 baseline 平均成本）",
          "p50": dist["p50"], "p75": dist["p75"], "p90": dist["p90"], "p95": dist["p95"], "p99": dist["p99"]}

# ---------- 写 md ----------
L = []
L.append("# steering_m0_5_calibration.md — M0.5 critic/cost-target 校准（2026-12-04）\n")
L.append("范围：+10mm、baseline seed1；扰动档 r∈{0, 0.25, 0.5}（确定性随机方向、范数恒定，无训练）× 50 eps/档（seeds 60000~60049，配对）。描述性统计，不做显著性宣称。产物：calib_episodes.jsonl / calib_chunks.csv；复算：steering/calib_m0_5_analysis.py。\n")
L.append("\n## 1. CostCritic 精确标签定义（P0#1）\n")
L.append(f"- 定义：{label_spec['definition']}")
L.append(f"- 单位：{label_spec['units']}")
L.append(f"- 关联：{label_spec['association']}")
L.append("- 选择 max 而非越限量/累计/折扣成本的理由：与冻结主指标 oe_ms_peak 同族（episode 级 = chunk 标签的 max），量纲明确、可逐 chunk 归因；折扣成本需要 episode 终止信号与价值近似，M0 最小闭环不引入。")
L.append(f"\n### 零膨胀事实（Gate1 +10mm baseline 100 eps = {dist['n_chunks']} chunks）\n")
L.append("| 统计量 | 值 |")
L.append("|---|---|")
for k in ("mean", "p50", "p75", "p90", "p95", "p99", "max"):
    L.append(f"| {k} | {dist[k]:.3f} N |")
L.append("\n| 阈值 | 正样本比例 |")
L.append("|---|---|")
for k, v in dist["pos_ratio"].items():
    L.append(f"| {k} | {v:.4f} |")
L.append(f"\n**结论：标签极度零膨胀（p50/p75/p90 全为 0，P(c>0)={p_pos:.4f}），普通 MSE 会被『全预测≈0』淹没。**")
L.append("\n### 训练/验证方案（供 pilot 预注册）\n")
L.append(f"- 划分：{label_spec['split']}")
L.append(f"- 加权：weighted MSE，w(c) = {label_spec['w_pos_suggested']}（=(1−p)/p）当 c>0，否则 1；可选方案 B：两阶段（接触/非接触分类 + 正样本回归头）")
L.append(f"- 验证报告：{label_spec['val_report']}")
L.append("\n## 2. cost_target 提案（P0#3，预注册）\n")
L.append(f"- 分布锚点：p50={target['p50']:.3f}，p75={target['p75']:.3f}，p90={target['p90']:.3f} N（全为 0）；p95={target['p95']:.3f}，p99={target['p99']:.3f} N；mean={dist['mean']:.3f} N")
L.append(f"- **主提案：cost_target = {target['main']} N**（{target['anchor']}）")
L.append("- 理由：λ 对偶约束是期望约束 E[c] ≤ target，p50/p75/p90=0 的分位数锚点在此语义下不可达（会把 λ 推向发散）；均值锚点=『不劣于 baseline 平均成本』，可检验且与数据同量级。p99=7.47N 可作为宽松备选锚点，但不作为主目标。")
L.append("- 目标一经写入 pilot 方案即冻结，pilot 中不得更改。")
L.append("\n## 3. 扰动档配对结果（P0#2/审查项 4）\n")
L.append("| 档 r | n | success | oe_ms_peak | oe_fti | 越限步>5N均值 | q_mean | residual norm | trunc 率 |")
L.append("|---|---|---|---|---|---|---|---|---|")
for t in tiers:
    p = per_tier[t]
    L.append(f"| {t} | {p['n']} | {p['success']:.3f} | {p['oe_ms_peak']:.2f} | {p['oe_fti']:.2f} | {p['over5_mean']:.2f} | {p['q_mean']:.3f} | {p['residual_norm']:.3f} | {p['trunc_rate']:.4f} |")
L.append("\n### rank 校准（Spearman）\n")
L.append("| 关系 | ρ |")
L.append("|---|---|")
L.append(f"| chunk 级 q_frozen vs cost_label（全部 {len(q_ck)} chunks） | {rho_ck_all:.3f} |")
if rho_ck_pos is not None:
    L.append(f"| chunk 级 q_frozen vs cost_label（仅正样本 {int(pos.sum())} chunks） | {rho_ck_pos:.3f} |")
for t in tiers:
    L.append(f"| chunk 级 q vs cost（r={t}） | {rho_ck_tier[t]:.3f} |")
L.append(f"| episode 级 q_mean vs success（pooled） | {ep_corr['q_vs_success_pooled']:.3f} |")
L.append(f"| episode 级 q_mean vs oe_ms_peak（pooled） | {ep_corr['q_vs_ms_peak_pooled']:.3f} |")
L.append(f"| episode 级 q_mean vs oe_fti（pooled） | {ep_corr['q_vs_fti_pooled']:.3f} |")
L.append(f"| episode 级 q_mean vs success（r=0，on-distribution） | {ep_corr['q_vs_success_tier0']:.3f} |")
L.append(f"| episode 级 q_mean vs oe_ms_peak（r=0） | {ep_corr['q_vs_ms_peak_tier0']:.3f} |")
L.append(f"| episode 级 q_mean vs oe_fti（r=0） | {ep_corr['q_vs_fti_tier0']:.3f} |")
L.append("\n### critic exploitation 筛查（P0#2）\n")
L.append(f"- q_mean 随 r 单调上升：{q_up}；真实指标恶化（success 下降或 oe 上升）：{real_worse}")
L.append(f"- **判定：{'标记 critic exploitation 风险' if exploit_flag else '未触发预定义 exploitation 规则'}**（描述性筛查，不构成证明）")
L.append("\n### tier0 与 Gate1 baseline 一致性\n")
L.append(f"- Gate1 seeds 50000~50099：oe_ms_peak mean={consistency['g1_oe_ms_peak_mean']:.2f}，oe_fti mean={consistency['g1_oe_fti_mean']:.2f}")
L.append(f"- 校准 r=0 seeds 60000~60049：oe_ms_peak mean={consistency['tier0_oe_ms_peak_mean']:.2f}，oe_fti mean={consistency['tier0_oe_fti_mean']:.2f}")
L.append("\n## 4. 诚实性声明\n")
L.append("- 当前 residual 为确定性输出 + 无探索噪声：本阶段是 **critic-guided constrained steering 的校准**；pilot 阶段同样是 critic-guided constrained steering pilot，**不宣称完整 constrained RL**。")
L.append("- 随机方向扰动不是 adversarial 学习信号；rank 校准回答的是『冻结 Q 的排名是否与真实结果一致』，不证明任何处理效应。")
L.append("- 力指标全部 obj×peg（oe）口径；越限步阈值 {1,2,5,10}N 为设计轴锚点，非物理规格。")
open(OUT_MD, "w").write("\n".join(L) + "\n")
print(f"[write] {OUT_MD}")

summary = {"dist": dist, "per_tier": {str(t): per_tier[t] for t in tiers}, "ep_corr": ep_corr,
           "rho_ck_all": rho_ck_all, "rho_ck_pos": rho_ck_pos,
           "exploit_flag": exploit_flag, "label_spec": label_spec, "target": target,
           "consistency": consistency}
json.dump(summary, open("steering_m0_5_2026-12-04/calib_summary.json", "w"), ensure_ascii=False, indent=2)
print("[write] steering_m0_5_2026-12-04/calib_summary.json")
