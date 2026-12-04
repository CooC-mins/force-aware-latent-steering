#!/usr/bin/env python3
"""Pilot v4a 归档分析：steering_pilot_v4a_summary.md + paired compact csv + checksums。

含指挥部 DS 纠错后措辞（2026-12-04 最终定稿）：
- success 禁写"非劣成立"：CI 下限 −0.080 越过 −5pp 非劣界，只能写"点估计 −0.010，
  CI 未排除 5 点下降，未观察到明显下降"；停止规则的点估计触发器与 v1.1 的 CI 口径非劣是两套线；
- spike 时序证据收窄：spike 发生在 critic 仍赢 naive 的 iter（iter1 全程最佳 0.826、iter4 0.991 弱赢），
  critic 崩坏发生在 spike 之后——时序上更像 spike 导致分布漂移、固定 val 变陈旧，critic 才跟丢；
- 归因收窄：只能 claim bundle effect（warmup+累积缓冲+固定步数三件套同上），组件级归因待消融；
- "两次独立运行"→"描述性复现"（同一组 eval seeds，点估计相关，不是 independent evidence）；
- FTI 改善补报 median / win rate / worst-case（不能只报 mean）。
只读产物，不改运行代码、不重跑、不续训。
"""
import os, json, glob, hashlib, subprocess
import numpy as np

OUT = "steering_pilot_v4a_2026-12-04"
MD = "steering_pilot_v4a_summary.md"
B, SEED = 2000, 20261204


def load(path):
    return [json.loads(l) for l in open(path)]


def paired(pre_rows, rows):
    pre = {r["ep_seed"]: r for r in pre_rows}
    common = sorted(set(pre) & {r["ep_seed"] for r in rows})
    cur = {r["ep_seed"]: r for r in rows}
    assert len(common) == len(rows)
    out = {"n_pairs": len(common)}
    for name, k in [("success", "success_native"), ("oe_ms_peak", "oe_ms_peak"),
                    ("oe_fti", "oe_fti"), ("q_mean", "q_mean")]:
        d = np.array([cur[s][k] - pre[s][k] for s in common], dtype=float)
        rng = np.random.default_rng(SEED)
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[f"d_{name}"] = {"point": float(d.mean()), "ci95": [float(lo), float(hi)],
                            "cross0": bool(lo < 0 < hi)}
        if name == "oe_fti":
            out["d_oe_fti_detail"] = {
                "median": float(np.median(d)), "win_rate": float((d < 0).mean()),
                "worst_case_max": float(d.max()), "best_case_min": float(d.min()),
                "n_improved": int((d < 0).sum()), "n_pairs": len(d)}
    return out, common


def fmt_d(d):
    return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {'跨0' if d['cross0'] else '不跨0'}"


def main():
    pre = load(f"{OUT}/pre_eval.jsonl")
    post = load(f"{OUT}/post_eval.jsonl")
    mid5 = load(f"{OUT}/mid_eval_iter_05.jsonl")
    iter_log = [json.loads(l) for l in open(f"{OUT}/iter_log.jsonl")]
    hdr = json.load(open(f"{OUT}/run_header.json"))
    final = json.load(open(f"{OUT}/final_summary.json"))
    stop = json.load(open(f"{OUT}/STOP.json"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    post_paired, common = paired(pre, post)
    mid5_paired, _ = paired(pre, mid5)
    det = post_paired["d_oe_fti_detail"]

    post_map = {r["ep_seed"]: r for r in post}
    csv_path = f"{OUT}/pilot_v4a_paired_compact.csv"
    cols = ["success_native", "oe_ms_peak", "oe_fti", "q_mean", "cost_mean", "first_success_env_step"]
    with open(csv_path, "w") as f:
        f.write("ep_seed," + ",".join(f"{c}_{p}" for c in cols for p in ("pre", "mid5", "post")) + "\n")
        mid5_map = {r["ep_seed"]: r for r in mid5}
        for s in common:
            pre_r = {r["ep_seed"]: r for r in pre}[s]
            row = [str(s)] + [str(pre_r.get(c, "")) for c in cols]
            row += [str(mid5_map.get(s, {}).get(c, "")) for c in cols]
            row += [str(post_map[s].get(c, "")) for c in cols]
            f.write(",".join(row) + "\n")

    traj = []
    iter_lines = [r for r in iter_log if r.get("iter", 0) > 0]
    for r in iter_lines:
        it = r["iter"]
        trec = load(f"{OUT}/train_iter_{it:02d}.jsonl")
        npre = [x["residual_norm_pre_mean"] for x in trec]
        npost = [x.get("residual_norm_post_mean", 0.0) for x in trec]
        traj.append({
            "iter": it, "train_success": r["train_success"], "realized_fti": r["realized_fti"],
            "fti_dev_from_target": r.get("fti_dev_from_target"),
            "lambda_pre": r["lambda_pre_update"], "lambda_post": r["lambda"],
            "d_lambda": r.get("d_lambda"), "sat_rate": r.get("steering_sat_rate_iter"),
            "critic_val_mae": r.get("critic_val_mae"), "critic_val_naive_mae": r.get("critic_val_naive_mae"),
            "critic_val_ratio": r.get("critic_val_ratio"),
            "val_beats_naive": r.get("critic_val_beats_naive"),
            "val_beats_naive_10pct": r.get("critic_val_beats_naive_10pct"),
            "train_q_mean": r["train_q_mean"], "n_buffer_eps": r.get("n_buffer_eps"),
            "fifo_dropped_cum": r.get("fifo_dropped_cum"), "val_n_episodes": r.get("val_n_episodes"),
            "fti_spike_gt_7p22": r.get("fti_spike_gt_7p22"),
            "norm_pre_mean": float(np.mean(npre)), "norm_pre_p90": float(np.percentile(npre, 90)),
            "norm_post_mean": float(np.mean(npost)), "norm_post_p90": float(np.percentile(npost, 90)),
        })
    warm_line = [r for r in iter_log if r.get("phase") == "warmup"][0]
    fti_hist = [t["realized_fti"] for t in traj]
    A_full = max(fti_hist) - min(fti_hist)
    A4 = max(fti_hist[:4]) - min(fti_hist[:4])
    json.dump({"paired_post": post_paired, "paired_mid5": mid5_paired, "iter_trajectory": traj,
               "warmup": warm_line, "A_full": A_full, "A4_window": A4},
              open(f"{OUT}/v4a_analysis.json", "w"), ensure_ascii=False, indent=2)

    lines = []
    A = lines.append
    A("# Steering Pilot v4a 归档分析（更新稳定化 bundle：buffer cap800 FIFO + warmup critic + 固定 400 步 minibatch）\n")
    A("**定性结论（DS 纠错后措辞）：点估计方向描述性复现转正（v3/v4a 两次），但不构成稳定信号，不进入 5-seed；"
      "spike 时序证据表明振荡主通道是批量 steering 更新本身，critic 噪声不是必要条件。**\n")
    A(f"- 归档日期：2026-12-04；代码 commit：`{commit}`（运行时代码 = commit 778b008 锁定版）")
    A(f"- 配置：trust_region={hdr['trust_region']}；critic_steps_per_iter={hdr['critic_steps_per_iter']}（整数写死，v3 N=200→2N），"
      f"minibatch={hdr['critic_minibatch']}；buffer cap={hdr['buffer_cap_eps']} recency FIFO；"
      f"warmup seeds {hdr['warmup_seeds'][0]}–{hdr['warmup_seeds'][1]} 100 eps 只训 critic；"
      f"seeds 三段不相交（{hdr['seed_segments_disjoint']}）；EMA={hdr['ema']}；N_ITERS=18（计时砍 cap 后写死）")
    A(f"- 固定验证集：warmup+iter1 episode 池 150 eps → 30 eps（20%），val_episodes.json/val_data.npz 冻结终身")
    A(f"- 规模：pre 100 + warmup 100 + train 7×50 + mid@5 25 + post 100 = 575 eps；"
      f"用时 {final['elapsed_s']:.0f}s ≈ {final['elapsed_s']/3600:.2f}h（≈2.4 元）")
    A(f"- 停止原因：`{stop['stop_reason']}`（iter 5/6/7 固定验证集 val MAE 连续 3 次不优于 naive）\n")
    A("## 1. paired post-eval（final=iter7 参数，100 pairs，bootstrap B=2000 seed=20261204）\n")
    A("| 指标 | pre | post | paired Δ [CI95] |")
    A("|---|---|---|---|")
    A(f"| success | {final['pre']['success']:.3f} | {final['post']['success']:.3f} | {fmt_d(post_paired['d_success'])} |")
    A(f"| oe_ms_peak | {final['pre']['oe_ms_peak']:.2f} | {final['post']['oe_ms_peak']:.2f} | {fmt_d(post_paired['d_oe_ms_peak'])} |")
    A(f"| oe_fti | {final['pre']['oe_fti']:.2f} | {final['post']['oe_fti']:.2f} | {fmt_d(post_paired['d_oe_fti'])} |")
    A(f"| q_mean | {final['pre']['q_mean']:.2f} | {final['post']['q_mean']:.2f} | {fmt_d(post_paired['d_q_mean'])} |")
    A(f"\n**paired Δoe_fti 分布补报（防均值被少数 seed 拉动）**：median={det['median']:+.3f}，"
      f"win rate={det['n_improved']}/{det['n_pairs']}（{det['win_rate']:.0%}），"
      f"worst-case max Δ={det['worst_case_max']:+.2f}，best-case min Δ={det['best_case_min']:+.2f}。")
    A("\n**success 口径（两套线分开）**：pilot 停止规则的 −0.05 预警/−0.10 停止是点估计触发器（管要不要停），"
      "本轮点估计 −0.010 未触发；但 v1.1 的非劣是 CI 口径（管能不能下结论）——CI 下限 −0.080 越过 −5pp 非劣界，"
      "**只能说「点估计 −0.010，CI 未排除 5 点下降，未观察到明显下降」，禁写非劣成立**。"
      "推论：100 seeds 配对 CI 约 ±7pp，天然证不了 5pp 非劣；正式 5-seed 主表若写 non-inferiority，"
      "样本量需按 CI 宽度设计（300–400 episodes/condition 量级），单独立项，本轮不改。\n")
    A("## 2. mid@5 paired（25 seeds，iter5 参数）与 final 反转\n")
    A("| 指标 | mid@5 paired Δ | post(final) paired Δ |")
    A("|---|---|---|")
    for name in ("success", "oe_ms_peak", "oe_fti", "q_mean"):
        A(f"| {name} | {fmt_d(mid5_paired[f'd_{name}'])} | {fmt_d(post_paired[f'd_{name}'])} |")
    A("\nmid@5（25 seeds，仅诊断用）：Δfti=−6.43、Δpeak=−5.44、Δq=−6.55、Δsuccess=−0.08（点估计预警线触发）；"
      "iter7 final 回到 Δfti=−1.19。**再次观察到 iter 级非单调反转**（v2 的 iter5→6、本轮 iter5→7 同型）——"
      "这是 v5（steering 参数 EMA 阻尼）的直接动因。\n")
    A("## 3. 逐 iter 轨迹与 spike-critic 时序证据（关键证据，报告曾漏读）\n")
    A("| iter | realized fti | spike>7.22 | critic val ratio | beats naive | sat | λ |")
    A("|---|---|---|---|---|---|---|")
    for t in traj:
        A(f"| {t['iter']} | {t['realized_fti']:.2f} | {'⚠' if t['fti_spike_gt_7p22'] else '—'} | "
          f"{t['critic_val_ratio']:.3f} | {'✓' if t['val_beats_naive'] else '✗'}"
          f"{'(≥10%)' if t['val_beats_naive_10pct'] else ''} | {t['sat_rate']:.3f} | {t['lambda_post']:.4f} |")
    A("\n**spike-critic 时序（因果链扳回）**：v4a 的核心假说是「critic 噪声→梯度噪声→振荡」，若成立，"
      "spike 应出现在 critic 崩掉的 iter。实测相反：**iter1 的 spike（8.96）出现在 critic 跟踪最强"
      "（ratio 0.826，赢 naive 17.4%）的时刻，iter4 的 spike（10.14）出现在 critic 仍赢（0.991）的时刻**；"
      "critic 衰减（iter5–7 ratio 1.034→1.138）发生在 iter4 spike **之后**——时序上更像 spike 导致分布漂移、"
      "固定 val 变陈旧，critic 才跟丢，而不是反过来。结论：**振荡主通道是批量 steering 更新本身，"
      "critic 噪声不是必要条件**；v4a bundle 的功劳是把 critic 早期跟踪修好，同时用反证把锅从 critic 身上卸掉。")
    A("\n**归因收窄（DS 修正）**：只能说「v4a bundle（warmup+累积缓冲+固定步数）改善了早期 critic 跟踪」"
      "（bundle effect）；组件级归因（warmup vs cap vs 固定步数各自贡献）待消融，不能写成「归因清晰」。\n")
    A("## 4. FTI 振幅与预注册判据核对\n")
    A(f"- 窗口对齐口径（前 4 iter）：A₄ = {max(fti_hist[:4]):.2f} − {min(fti_hist[:4]):.2f} = **{A4:.2f}**"
      f"（v3 基线 10.4 → −26%），> 5.2 严线；")
    A(f"- 全序列口径：A = {A_full:.2f}，同样 >5.2——两种口径都失败，不存在判据冤枉它的情况；")
    A("- spike >7.22 共 2 次（iter1=8.96、iter4=10.14）；")
    A("- critic val 连 3 次赢 naive ≥10%：**iter1–3 首次达成**（0.826/0.854/0.881），但不持久（iter5–7 连输→停止）；")
    A("- sat 0.85–0.98 仍钉边界（✗）；success 点估计未明显下降（口径见 §1）；iter7 停止（非 iter6 前早停）。\n")
    A("## 5. 结论与后续（DS 纠错后定稿）\n")
    A("- **描述性复现注记**：v3 final（Δfti=−1.22、Δsuccess=0.000）与 v4a final（Δfti=−1.19、Δsuccess=−0.010）"
      "落在同一点估计方向，CI 全跨 0——两次不显著不等于一次显著，不能合并、不能宣称显著；"
      "其作用是支撑「v5 值得跑」，不支撑任何论文 claim；")
    A("- 预注册决策树分支：「critic 稳但 spike 仍在 → v5 steering 更新阻尼」；iter1–4 critic 是稳的（3 强+1 弱），"
      "spike 两次都在这段时间内——正中该分支；")
    A("- **v5（唯一改动）**：独立 EMA network（β=0.5，每 iter 一次 θ_ema←0.5θ_ema+0.5θ_raw），"
      "rollout/eval 用 EMA，raw 正常训练（Adam 状态不动）；其余全部照 v4a；"
      "mid@5 升 100 paired（反转主证据），mid@10/15 取消；命名注记：v4b=critic EMA 保留在架子上"
      "（v5 若 critic 再次早期就崩再回来取），v4a+（加 critic steps）同架；")
    A("- 不复跑 v4a：复跑确认只对通过的 pilot 有意义，v4a 未通过；")
    A("- 注记：若 v5 稳住振荡但 sat 仍钉 0.9+，下一个要审的是目标尺度匹配（λ·C 与 −Q 的相对梯度量级是否"
      "让网络永远想要超过 tr 的扰动），不要一路加阻尼加到底。\n")
    A("## 6. 产物清单与 checksums\n")
    A("| 文件 | sha256（前16） |")
    A("|---|---|")
    files = sorted(set(glob.glob(f"{OUT}/*.jsonl") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.csv")))
    with open(f"{OUT}/checksums.sha256", "w") as cf:
        for p in files:
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            cf.write(f"{h}  {p}\n")
            A(f"| {os.path.basename(p)} | {h[:16]} |")
    A("\n（buffer_*.npz、pilot_state.pt、console.log 为大文件本地保留，未纳入表。）")
    open(MD, "w").write("\n".join(lines) + "\n")
    print(f"[OK] wrote {MD}")
    print(f"A4={A4:.2f} A_full={A_full:.2f} fti_median={det['median']:+.3f} win={det['win_rate']:.2f} "
          f"worst={det['worst_case_max']:+.2f}")


if __name__ == "__main__":
    main()
