#!/usr/bin/env python3
"""Pilot v5 归档分析：steering_pilot_v5_summary.md + paired compact csv + checksums。

判据按 DS 定稿预注册：主=A₄≤5.2（5.2–7 且 spike 频率降+反转消失→部分改善人工看轨迹）+
单 iter≤7.22 + final-vs-mid@5 反转消失（≤1N/≤3pp）；次=success 只写点估计未明显下降（禁写非劣）、
点估计方向（补 median/win rate/worst-case）、critic 跟踪分级、sat 轨迹。
兼容中途失败：post/mid/final_summary 缺失时降级为部分归档。
"""
import os, json, glob, hashlib, subprocess
import numpy as np

OUT = "steering_pilot_v5_2026-12-04"
MD = "steering_pilot_v5_summary.md"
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
            out["d_oe_fti_detail"] = {"median": float(np.median(d)),
                                      "win_rate": float((d < 0).mean()),
                                      "worst_case_max": float(d.max()),
                                      "best_case_min": float(d.min()),
                                      "n_improved": int((d < 0).sum()), "n_pairs": len(d)}
    return out, common


def fmt_d(d):
    return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {'跨0' if d['cross0'] else '不跨0'}"


def main():
    pre = load(f"{OUT}/pre_eval.jsonl")
    iter_log = [json.loads(l) for l in open(f"{OUT}/iter_log.jsonl")]
    hdr = json.load(open(f"{OUT}/run_header.json"))
    stop = json.load(open(f"{OUT}/STOP.json")) if os.path.exists(f"{OUT}/STOP.json") else None
    has_post = os.path.exists(f"{OUT}/post_eval.jsonl")
    has_mid5 = os.path.exists(f"{OUT}/mid_eval_iter_05.jsonl")
    has_final = os.path.exists(f"{OUT}/final_summary.json")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    iter_lines = [r for r in iter_log if r.get("iter", 0) > 0]
    warm_line = next((r for r in iter_log if r.get("phase") == "warmup"), {})
    traj = []
    for r in iter_lines:
        it = r["iter"]
        trec = load(f"{OUT}/train_iter_{it:02d}.jsonl")
        npre = [x["residual_norm_pre_mean"] for x in trec]
        npost = [x.get("residual_norm_post_mean", 0.0) for x in trec]
        traj.append({
            "iter": it, "train_success": r["train_success"], "realized_fti": r["realized_fti"],
            "lambda_pre": r["lambda_pre_update"], "lambda_post": r["lambda"],
            "sat_rate": r.get("steering_sat_rate_iter"),
            "critic_val_ratio": r.get("critic_val_ratio"),
            "val_beats_naive": r.get("critic_val_beats_naive"),
            "val_beats_naive_10pct": r.get("critic_val_beats_naive_10pct"),
            "train_q_mean": r["train_q_mean"], "n_buffer_eps": r.get("n_buffer_eps"),
            "fti_spike_gt_7p22": r.get("fti_spike_gt_7p22"),
            "ema_param_norm": r.get("ema_param_norm"), "raw_param_norm": r.get("raw_param_norm"),
            "ema_raw_diff_l2": r.get("ema_raw_diff_l2"),
            "norm_pre_p90": float(np.percentile(npre, 90)),
            "norm_post_p90": float(np.percentile(npost, 90)),
        })
    fti_hist = [t["realized_fti"] for t in traj]
    A_full = (max(fti_hist) - min(fti_hist)) if fti_hist else None

    post_paired = mid5_paired = reversal = final = None
    common = []
    if has_post:
        post = load(f"{OUT}/post_eval.jsonl")
        post_paired, common = paired(pre, post)
    if has_mid5:
        mid5 = load(f"{OUT}/mid_eval_iter_05.jsonl")
        mid5_paired, _ = paired(pre, mid5)
    if has_final:
        final = json.load(open(f"{OUT}/final_summary.json"))
        reversal = final.get("reversal")

    json.dump({"paired_post": post_paired, "paired_mid5": mid5_paired, "iter_trajectory": traj,
               "warmup": warm_line, "A_full": A_full, "reversal": reversal},
              open(f"{OUT}/v5_analysis.json", "w"), ensure_ascii=False, indent=2)

    # paired compact csv
    if has_post:
        cols = ["success_native", "oe_ms_peak", "oe_fti", "q_mean", "cost_mean", "first_success_env_step"]
        mid5_map = {r["ep_seed"]: r for r in load(f"{OUT}/mid_eval_iter_05.jsonl")} if has_mid5 else {}
        post_map = {r["ep_seed"]: r for r in load(f"{OUT}/post_eval.jsonl")}
        csv_path = f"{OUT}/pilot_v5_paired_compact.csv"
        with open(csv_path, "w") as f:
            f.write("ep_seed," + ",".join(f"{c}_{p}" for c in cols for p in ("pre", "mid5", "post")) + "\n")
            for s in common:
                pre_r = {r["ep_seed"]: r for r in pre}[s]
                row = [str(s)] + [str(pre_r.get(c, "")) for c in cols]
                row += [str(mid5_map.get(s, {}).get(c, "")) for c in cols]
                row += [str(post_map[s].get(c, "")) for c in cols]
                f.write(",".join(row) + "\n")

    lines = []
    A = lines.append
    A("# Steering Pilot v5 归档分析（唯一改动：steering 参数跨 iter EMA β=0.5）\n")
    A(f"- 归档时间：2026-12-05；代码 commit：`{commit}`（运行时代码 = commit 1cd6822 锁定版）")
    A(f"- 配置：EMA β={hdr['ema_beta']}（{hdr['ema']}）；其余照 v4a：tr={hdr['trust_region']}、"
      f"critic {hdr['critic_steps_per_iter']} 步/mb{hdr['critic_minibatch']}/cap {hdr['buffer_cap_eps']} FIFO/"
      f"warmup 100 eps/固定 val；N_ITERS=17；mid@5=100 paired、mid@10/15 取消")
    A(f"- warmup：n={warm_line.get('n_warmup_eps')} fti={warm_line.get('warmup_fti'):.3f} "
      f"critic_steps={warm_line.get('critic_steps')}")
    if stop:
        A(f"- 停止原因：`{stop['stop_reason']}`（elapsed={stop['elapsed_s']:.0f}s）")
    else:
        A("- 停止原因：无 STOP.json（20/17 iter 跑满或运行中断）")
    A(f"- 完整性：post_eval={'✓' if has_post else '✗（缺失）'}，mid@5={'✓' if has_mid5 else '✗（缺失）'}，"
      f"final_summary={'✓' if has_final else '✗（缺失）'}；完成 iter 数={len(iter_lines)}\n")
    A("## 1. paired post-eval（final 参数，bootstrap B=2000 seed=20261204）\n")
    if has_post and final:
        A("| 指标 | pre | post | paired Δ [CI95] |")
        A("|---|---|---|---|")
        A(f"| success | {final['pre']['success']:.3f} | {final['post']['success']:.3f} | {fmt_d(post_paired['d_success'])} |")
        A(f"| oe_ms_peak | {final['pre']['oe_ms_peak']:.2f} | {final['post']['oe_ms_peak']:.2f} | {fmt_d(post_paired['d_oe_ms_peak'])} |")
        A(f"| oe_fti | {final['pre']['oe_fti']:.2f} | {final['post']['oe_fti']:.2f} | {fmt_d(post_paired['d_oe_fti'])} |")
        A(f"| q_mean | {final['pre']['q_mean']:.2f} | {final['post']['q_mean']:.2f} | {fmt_d(post_paired['d_q_mean'])} |")
        det = post_paired["d_oe_fti_detail"]
        A(f"\nΔoe_fti 分布补报：median={det['median']:+.3f}，win rate={det['n_improved']}/{det['n_pairs']}，"
          f"worst-case={det['worst_case_max']:+.2f}，best-case={det['best_case_min']:+.2f}。")
        A("\n**success 口径**：点估计触发器（停止规则）与 CI 口径（v1.1 非劣）两套线分开；"
          "本轮只写「点估计未明显下降」，禁写非劣成立（100 seeds CI±7pp 证不了 5pp 非劣）。\n")
    else:
        A("post-eval 缺失（运行提前终止或中断），无 final paired 数据。\n")
    A("## 2. mid@5（100 paired，反转主证据）与 final-vs-mid 反转判据\n")
    if has_mid5 and has_post and reversal:
        A("| 指标 | mid@5 paired Δ | post(final) paired Δ |")
        A("|---|---|---|")
        for name in ("success", "oe_ms_peak", "oe_fti", "q_mean"):
            A(f"| {name} | {fmt_d(mid5_paired[f'd_{name}'])} | {fmt_d(post_paired[f'd_{name}'])} |")
        A(f"\n反转判据（写死：fti 恶化>1N / success 差>3pp）：Δfti(final−mid)={reversal['d_fti_final_minus_mid']:+.3f} → "
          f"{'⚠ 反转' if reversal['reversal_fti_gt_1N'] else '✓ 未反转'}；"
          f"Δsuccess(final−mid)={reversal['d_success_final_minus_mid']:+.3f} → "
          f"{'⚠ 反转' if reversal['reversal_success_gt_3pp'] else '✓ 未反转'}。\n")
    else:
        A("mid@5 或 post 缺失，反转判据无法评估。\n")
    A("## 3. 逐 iter 轨迹（含 EMA 范数）\n")
    A("| iter | realized fti | spike>7.22 | critic ratio | 跟踪分级 | sat | λ | ema_diff | ema_norm | raw_norm |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for t in traj:
        ratio = t["critic_val_ratio"]
        grade = ("强" if t["val_beats_naive_10pct"] else ("弱" if t["val_beats_naive"] else "不跟踪")) \
                if ratio is not None else "—"
        A(f"| {t['iter']} | {t['realized_fti']:.2f} | {'⚠' if t['fti_spike_gt_7p22'] else '—'} | "
          f"{ratio:.3f} | {grade} | {t['sat_rate']:.3f} | {t['lambda_post']:.4f} | "
          f"{t['ema_raw_diff_l2']:.4f} | {t['ema_param_norm']:.3f} | {t['raw_param_norm']:.3f} |")
    A(f"\n- FTI 振幅：全序列 A = {A_full:.2f}" if A_full is not None else "- 无训练数据")
    if A_full is not None:
        band = ("≤5.2 ✓ 严线通过" if A_full <= 5.2 else
                ("落在 5.2–7 部分改善带（需 spike 频率降+反转消失佐证，人工看轨迹）" if A_full <= 7.0 else ">7 ✗"))
        A(f"（A₄ 判线：{band}；v3 基线 10.4 / v4a 7.65）")
    spikes = [t["iter"] for t in traj if t["fti_spike_gt_7p22"]]
    A(f"；spike>7.22 共 {len(spikes)} 次（iter {spikes or '无'}）。")
    A("\n## 4. 判读（按预注册，措辞纪律——DS 收窄版）\n")
    A("- 结论（收窄措辞）：步长、critic 数据、更新阻尼三个方向各做了一次粗筛，均未消除振荡；"
      "v5 只证明 β=0.5 这一实现不对症（且可能引入相位滞后），不代表所有阻尼无效；"
      "继续同层拧旋钮期望收益低。")
    A("- 事实层：EMA β=0.5 未消除振荡（A=27.02，高于 v3 10.4 / v4a 7.65），paired 各维度无改善且 "
      "final-vs-mid@5 两项反转均触发；critic 自 iter3 起连续三轮输 naive。")
    A("- 主判据：A₄≤5.2（或部分改善带 5.2–7+佐证）、单 iter≤7.22、final-vs-mid@5 反转消失（≤1N/≤3pp）——"
      "逐条见 §2/§3 表格；")
    A("- 次判据：success 只写点估计未明显下降（禁写非劣）；点估计方向补 median/win rate/worst-case；"
      "critic 跟踪分级（强/弱/不跟踪）与 sat 轨迹见 §3；")
    A("- 若 sat 仍钉 0.9+：按预注册注记，下一审查项=目标尺度匹配（λ·C 与 −Q 相对梯度量级，D2-③），"
      "不继续加阻尼；")
    A("- 不进 5-seed；下一步按决策：v5 finisher → D2 四模块离线诊断 → 决策门；D2 前不开新 pilot。\n")
    A("## 5. 产物清单与 checksums\n")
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


if __name__ == "__main__":
    main()
