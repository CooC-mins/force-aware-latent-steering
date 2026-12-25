#!/usr/bin/env python3
"""由冻结 JSON 自动生成 B 计划论文级英文主图（纯 CPU，matplotlib Agg，300 DPI PNG + PDF）。"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = "/data/coding/dsrl/v2_stuck_gated_2026-12-16"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

C_BASE, C_GS, C_CBF = "#4C78A8", "#59A14F", "#F28E2B"


def save_both(fig, stem):
    fig.savefig(os.path.join(HERE, f"{stem}.png"))
    fig.savefig(os.path.join(HERE, f"{stem}.pdf"))
    plt.close(fig)


def fig1_fti_forest():
    off = json.load(open(f"{V2}/gap2_offset_gen/offset_gen_analysis.json"))
    wr = json.load(open(f"{V2}/gap3_wrist_ft/wrist_analysis.json"))
    items = [
        ("Offset +5mm (new seeds, n=200)\nfrozen clf, ideal force", off["blocks"]["OFF_P5"]["d_fti"],
         off["blocks"]["OFF_P5"]["easy_ret"], C_GS),
        ("Offset +15mm (new seeds, n=200)\nfrozen clf, ideal force", off["blocks"]["OFF_P15"]["d_fti"],
         off["blocks"]["OFF_P15"]["easy_ret"], C_GS),
        ("Wrist FT, ideal force ref (n=200)\nExact-GS", wr["arms"]["Exact-GS"]["d_fti_bonf975"],
         wr["arms"]["Exact-GS"]["easy_ret"], C_BASE),
        ("Wrist FT, affine-calib wrist (n=200)\nR1c (frozen clf weights)", wr["arms"]["R1c"]["d_fti_bonf975"],
         wr["arms"]["R1c"]["easy_ret"], "#4EA8DE"),
        ("Wrist FT, retrained wrist clf (n=200)\nR2 (K=20, tau=0.8)", wr["arms"]["R2"]["d_fti_bonf975"],
         wr["arms"]["R2"]["easy_ret"], "#7B61B8"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(items))[::-1]
    for yi, (label, ci, er, col) in zip(y, items):
        ax1.errorbar(ci[0], yi, xerr=[[ci[0] - ci[1]], [ci[2] - ci[0]]], fmt="o", color=col, ecolor=col,
                     elinewidth=2.4, capsize=5, markersize=6)
        ax2.barh(yi, er, height=0.55, color=col, alpha=0.85)
        ax2.text(er + 0.005, yi, f"{er:.3f}", va="center", fontsize=9)
    ax1.axvline(0, color="black", linestyle="--", linewidth=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels([i[0] for i in items], fontsize=8.8)
    ax1.set_xlabel("Paired delta FTI vs baseline (preregistered Bonferroni CI)")
    ax1.set_title("A. Contact force-time reduction (gate: CI upper < 0)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.set_xlim(-31, 4)

    ax2.axvline(0.92, color="red", linestyle="--", linewidth=1.3, label="pre-registered gate 0.92")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(items))
    ax2.set_xlabel("Easy-set retention rate")
    ax2.set_xlim(0.80, 1.09)
    ax2.set_title("B. Easy-set protection (gate: >= 0.92)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle("Frozen GateSearch triage across offsets and realistic wrist-sensor noise", y=1.02, fontsize=12)
    fig.tight_layout()
    save_both(fig, "fig1_triage_fti_easy_forest")


def fig2_cbf_systems():
    ca = json.load(open(f"{V2}/cbff_system_compare/cbf_compare_analysis.json"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    syskeys = ["System-Baseline", "System-GS", "System-CBF"]
    cols = [C_BASE, C_GS, C_CBF]
    labels = ["Baseline\n(frozen)", "GateSearch triage\n(zero-retrain)", "CBF/ffp fine-tune\n(retrained reward)"]
    x = np.arange(3)

    ax = axes[0]
    succ = [ca["systems"][k]["succ_total"] for k in syskeys]
    easy = [ca["systems"][k]["retention_on_baseline_easy_set"] for k in syskeys]
    w = 0.36
    b1 = ax.bar(x - w/2, succ, width=w, color=cols, label="Overall success")
    b2 = ax.bar(x + w/2, easy, width=w, color=cols, alpha=0.5, hatch="//", edgecolor="black", linewidth=0.6, label="Baseline-easy retention")
    ax.axhline(0.92, color="red", linestyle="--", linewidth=1, label="Easy ref 0.92")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", fontsize=7.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("Rate")
    ax.set_title("A. CBF lifts success but drifts easy")
    ax.legend(fontsize=7.4, loc="upper center", ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    fti = [ca["systems"][k]["fti_mean"] for k in syskeys]
    rate = [ca["systems"][k]["force_rate_mean_N"] for k in syskeys]
    bars = ax.bar(x, fti, width=0.55, color=cols, alpha=0.88)
    for b, r in zip(bars, rate):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"FTI {b.get_height():.1f}\nrate {r:.2f}N", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean episode oe_fti (N*s)")
    ax.set_ylim(0, 76)
    ax.set_title("B. Both interventions cut force load")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[2]
    tr = ca["transition_by_gs_flag_and_base_outcome"]
    groups = ["gs_flag=False_base_succ=False", "gs_flag=True_base_succ=False",
              "gs_flag=False_base_succ=True", "gs_flag=True_base_succ=True"]
    gx = np.arange(4)
    gs_r = [tr[g]["gs_rate"] for g in groups]
    cbf_r = [tr[g]["cbf_rate"] for g in groups]
    w2 = 0.35
    ax.bar(gx - w2/2, gs_r, width=w2, color=C_GS, label="GS success")
    ax.bar(gx + w2/2, cbf_r, width=w2, color=C_CBF, label="CBF success")
    for i, (g1, g2) in enumerate(zip(gs_r, cbf_r)):
        ax.text(i - w2/2, g1 + 0.02, f"{g1:.2f}", ha="center", fontsize=8)
        ax.text(i + w2/2, g2 + 0.02, f"{g2:.2f}", ha="center", fontsize=8)
    # 标签从 JSON 实读 n 生成，避免写死
    glabels = []
    names = ["Unflagged\nbase-fail", "Flagged\nbase-fail", "Unflagged\nbase-easy", "Flagged\nbase-easy"]
    for nm, g in zip(names, groups):
        glabels.append(f"{nm}\n(n={tr[g]['n']})")
    ax.set_xticks(gx); ax.set_xticklabels(glabels, fontsize=7.8)
    ax.set_ylim(0, 1.14); ax.set_ylabel("Success rate on subset")
    ax.set_title("C. Subset transition (stratified)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Reward-penalty fine-tuning vs inference-time triage (+10mm, n=250 paired, preregistered branch: mixed)", y=1.03, fontsize=11.5)
    fig.tight_layout()
    save_both(fig, "fig2_cbf_vs_gate_systems")


def fig3_cutoff_curves():
    s = json.load(open(f"{V2}/bplan_offline_analysis/offline_bplan_summary.json"))
    cutoffs = [25, 30, 40, 50, 60, 80, 100]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    dev_styles = [("dev_baseline", "Step3 baseline", "#888888", "--"),
                  ("dev_adm15", "adm15 (compliance only)", C_CBF, "-"),
                  ("dev_rung1", "Rung-1 switch", "#B07AA1", "-"),
                  ("dev_rung2_fix1", "Step4 fix1 point-mean mu", "#E15759", "-"),
                  ("dev_gs_v1", "GateSearch v1", C_GS, "-")]
    for key, lab, col, ls in dev_styles:
        vals = [s["dev_cutoff_sensitivity"][key][str(c)]["base_hard_rate"] for c in cutoffs]
        ax1.plot(cutoffs, np.array(vals) * 100, marker="o", markersize=4, label=lab, color=col, linestyle=ls, linewidth=1.8)
    ax1.axvline(60, color="black", linestyle=":", linewidth=1)
    ax1.set_xlabel("Max chunk index cutoff for counting a recovery")
    ax1.set_ylabel("Hard recovery on dev (% of baseline-fail seeds)")
    ax1.set_title("A. Dev hard recovery vs time budget (n_hard=27)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=0.25)

    tr = s["train_hard_cutoff_sensitivity"]
    tr_styles = [("w0_adm15", "w=0 + adm15 control", "#888888", "--"),
                 ("stage1_hold4", "Stage 1 random hold=4", C_BASE, "-"),
                 ("FDM_A", "Stage 1b FDM_A (OU rho=.8)", C_GS, "-"),
                 ("FDM_B", "Stage 1b FDM_B (OU rho=.95)", C_CBF, "-"),
                 ("FDM_C", "Stage 1b FDM_C (OU+force guard)", "#7B61B8", "-")]
    for key, lab, col, ls in tr_styles:
        vals = [tr[key][str(c)]["rate"] for c in cutoffs]
        ax2.plot(cutoffs, np.array(vals) * 100, marker="s", markersize=4, label=lab, color=col, linestyle=ls, linewidth=1.8)
    ax2.axvline(60, color="black", linestyle=":", linewidth=1)
    ax2.set_xlabel("Max total chunk index cutoff (branch started after K=20)")
    ax2.set_ylabel("Branch hard recovery on train hard (%)")
    ax2.set_title(f"B. Training branch recovery vs time budget (n_hard={tr['FDM_A']['n_hard']})")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.25)

    fig.suptitle("Late recovery dominates stochastic-search gains (time-budget sensitivity of unsticking metrics)", y=1.02, fontsize=11.5)
    fig.tight_layout()
    save_both(fig, "fig3_time_budget_cutoff_curves")


def main():
    fig1_fti_forest()
    fig2_cbf_systems()
    fig3_cutoff_curves()
    idx = """# B 计划自动出图索引（由 `make_bplan_figures.py` 直接读冻结 JSON 生成，300 DPI PNG + 矢量 PDF）

1. `fig1_triage_fti_easy_forest`：安全哨兵泛化森林图（实验①两偏移 + Gap3 三腕力臂的 ΔFTI 预注册 Bonferroni CI 与 easy 保留，对照冻结门线）。注意两族实验 Bonferroni 分母不同（实验① M=2 档、Gap3 M=2 臂），均为各自预注册校正后 CI。
2. `fig2_cbf_vs_gate_systems`：三系统机制边界图（`+10mm` n=250 预注册混合分支）——A 总成功率 vs baseline easy 保留、B FTI/力率降载、C 按门控标记×基线成败四格的成功率对比（小分母组完整披露）。
3. `fig3_time_budget_cutoff_curves`：限时解卡 vs 迟发恢复的时间截断敏感性曲线（**事后描述性审计分析**，非预注册确证门；左 dev 27 hard、右训练 133 hard 分支）。
"""
    open(os.path.join(HERE, "FIGURES_INDEX.md"), "w").write(idx)
    print("GENERATED 3 FIGURES (PNG+PDF) OK")


if __name__ == "__main__":
    main()
