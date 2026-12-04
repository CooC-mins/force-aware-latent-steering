#!/usr/bin/env python3
"""Pilot v3 归档分析：steering_pilot_v3_summary.md + paired compact csv + checksums。

定性措辞（用户指定）：方向首次转正但动力学不稳定，A 路径（缩 trust region）关闭。
只读产物，不改运行代码、不重跑、不续训。v3 在 iter4 早停，无 mid-eval（iter5 未执行）。
"""
import os, json, glob, hashlib, subprocess
import numpy as np

OUT = "steering_pilot_v3_2026-12-04"
MD = "steering_pilot_v3_summary.md"
B, SEED = 2000, 20261204


def load(path):
    return [json.loads(l) for l in open(path)]


def paired(pre_rows, rows):
    pre = {r["ep_seed"]: r for r in pre_rows}
    common = sorted(set(pre) & {r["ep_seed"] for r in rows})
    cur = {r["ep_seed"]: r for r in rows}
    assert len(common) == len(rows), "存在未配对 eval 行"
    out = {"n_pairs": len(common)}
    for name, k in [("success", "success_native"), ("oe_ms_peak", "oe_ms_peak"),
                    ("oe_fti", "oe_fti"), ("q_mean", "q_mean")]:
        d = np.array([cur[s][k] - pre[s][k] for s in common], dtype=float)
        rng = np.random.default_rng(SEED)
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[f"d_{name}"] = {"point": float(d.mean()), "ci95": [float(lo), float(hi)],
                            "cross0": bool(lo < 0 < hi)}
    return out, common


def fmt_d(d):
    return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {'跨0' if d['cross0'] else '不跨0'}"


def main():
    pre = load(f"{OUT}/pre_eval.jsonl")
    post = load(f"{OUT}/post_eval.jsonl")
    iter_log = load(f"{OUT}/iter_log.jsonl")
    hdr = json.load(open(f"{OUT}/run_header.json"))
    final = json.load(open(f"{OUT}/final_summary.json"))
    stop = json.load(open(f"{OUT}/STOP.json"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    post_paired, common = paired(pre, post)

    # paired compact csv
    post_map = {r["ep_seed"]: r for r in post}
    csv_path = f"{OUT}/pilot_v3_paired_compact.csv"
    cols = ["success_native", "oe_ms_peak", "oe_fti", "q_mean", "cost_mean", "first_success_env_step"]
    with open(csv_path, "w") as f:
        f.write("ep_seed," + ",".join(f"{c}_{p}" for c in cols for p in ("pre", "post")) + "\n")
        for s in common:
            pre_r = {r["ep_seed"]: r for r in pre}[s]
            row = [str(s)] + [str(pre_r.get(c, "")) for c in cols] + [str(post_map[s].get(c, "")) for c in cols]
            f.write(",".join(row) + "\n")

    # 逐 iter 轨迹（含 residual norm_pre/norm_post 分布）
    traj = []
    for r in iter_log:
        it = r["iter"]
        trec = load(f"{OUT}/train_iter_{it:02d}.jsonl")
        npre = [x["residual_norm_pre_mean"] for x in trec]
        npost = [x.get("residual_norm_post_mean", 0.0) for x in trec]
        traj.append({
            "iter": it, "train_success": r["train_success"], "realized_fti": r["realized_fti"],
            "fti_dev_from_target": round(r["realized_fti"] - hdr["cost_target"], 4),
            "lambda_pre": r["lambda_pre_update"], "lambda_post": r["lambda"],
            "d_lambda": round(r["lambda"] - r["lambda_pre_update"], 6),
            "sat_rate": r.get("steering_sat_rate_iter"),
            "critic_val_mae": r.get("critic_val_mae"), "critic_val_naive_mae": r.get("critic_val_naive_mae"),
            "val_beats_naive": r.get("critic_val_beats_naive"), "train_q_mean": r["train_q_mean"],
            "norm_pre_mean": float(np.mean(npre)), "norm_pre_p90": float(np.percentile(npre, 90)),
            "norm_post_mean": float(np.mean(npost)), "norm_post_p90": float(np.percentile(npost, 90)),
        })
    json.dump({"paired_post": post_paired, "iter_trajectory": traj},
              open(f"{OUT}/v3_analysis.json", "w"), ensure_ascii=False, indent=2)

    lines = []
    A = lines.append
    A("# Steering Pilot v3 归档分析（单变量 trust_region 0.5→0.25）\n")
    A("**定性结论（预注册措辞）：点估计方向首次转正，但动力学不稳定，不构成稳定信号，不进入 5-seed；步长假说排除（tr 减半不改振荡形态）。**\n")
    A(f"- 归档日期：2026-12-04；代码 commit：`{commit}`（运行时代码 = commit 66b53f3 锁定版）")
    A(f"- 配置：trust_region={hdr['trust_region']}（v3 唯一改动），其余与 v2 相同："
      f"cost_target={hdr['cost_target']}，λ_lr={hdr['lam_lr']}，普通MSE critic/{hdr['critic_updates']}更新，"
      f"steering/{hdr['steering_updates']}更新，lr={hdr['lr_critic']}，+10mm/baseline seed1")
    A(f"- 规模：pre 100 + train 4 iter × 50 + post 100 = 400 eps；用时 {final['elapsed_s']:.0f}s ≈ {final['elapsed_s']/3600:.2f}h（≈1.3元）")
    A(f"- 停止原因：`{stop['stop_reason']}`（iter 4 起 critic val MAE 连续 3 次不优于 naive；iter 5 未执行故无 mid-eval 数据）\n")
    A("## 1. paired post-eval（final=iter4 参数，100 pairs，bootstrap B=2000 seed=20261204）\n")
    A("| 指标 | pre | post | paired Δ [CI95] |")
    A("|---|---|---|---|")
    A(f"| success | {final['pre']['success']:.3f} | {final['post']['success']:.3f} | {fmt_d(post_paired['d_success'])} |")
    A(f"| oe_ms_peak | {final['pre']['oe_ms_peak']:.2f} | {final['post']['oe_ms_peak']:.2f} | {fmt_d(post_paired['d_oe_ms_peak'])} |")
    A(f"| oe_fti | {final['pre']['oe_fti']:.2f} | {final['post']['oe_fti']:.2f} | {fmt_d(post_paired['d_oe_fti'])} |")
    A(f"| q_mean | {final['pre']['q_mean']:.2f} | {final['post']['q_mean']:.2f} | {fmt_d(post_paired['d_q_mean'])} |")
    n_up = sum(1 for s in common if post_map[s]["success_native"] > {r['ep_seed']: r for r in pre}[s]["success_native"])
    n_dn = sum(1 for s in common if post_map[s]["success_native"] < {r['ep_seed']: r for r in pre}[s]["success_native"])
    n_fti = sum(1 for s in common if post_map[s]["oe_fti"] < {r['ep_seed']: r for r in pre}[s]["oe_fti"])
    A(f"\n配对分布：success {n_up} 升 / {n_dn} 降 / {len(common)-n_up-n_dn} 持平；oe_fti {n_fti}/{len(common)} seeds 改善。")
    A("**首次出现 success 完全保持（Δ=0.000）+ 力指标点估计改善方向（fti −33.8%、peak −1.77N）的 final 结果**"
      "（v1: fti +98%、v2: +109% 均为恶化方向）。措辞边界：CI 全跨 0，以上为点估计描述，不做显著性宣称；"
      "tail 保护线按点估计判定——本轮点估计未越线。\n")
    A("## 2. 逐 iter 轨迹\n")
    A("| iter | train succ | realized fti | fti−target | λ pre→post（Δλ） | sat | critic val / naive | beats | train q_mean |")
    A("|---|---|---|---|---|---|---|---|---|")
    for t in traj:
        A(f"| {t['iter']} | {t['train_success']:.3f} | {t['realized_fti']:.2f} | {t['fti_dev_from_target']:+.2f} | "
          f"{t['lambda_pre']:.4f}→{t['lambda_post']:.4f}（{t['d_lambda']:+.4f}） | {t['sat_rate']:.3f} | "
          f"{t['critic_val_mae']:.2f} / {t['critic_val_naive_mae']:.2f} | {'✓' if t['val_beats_naive'] else '✗'} | {t['train_q_mean']:.2f} |")
    A("\n| iter | norm_pre mean | norm_pre p90 | norm_post mean | norm_post p90 |")
    A("|---|---|---|---|---|")
    for t in traj:
        A(f"| {t['iter']} | {t['norm_pre_mean']:.4f} | {t['norm_pre_p90']:.4f} | {t['norm_post_mean']:.4f} | {t['norm_post_p90']:.4f} |")
    A("\n轨迹解读：")
    A("- **振荡未减弱**：realized fti 3.42 → 13.80 → 5.35 → 8.28（v2: 3.42 → 17.26 → …）；iter2 spike 仅 −20%，"
      "模式与 v2 相同。Δ 范数上限减半（0.25）未能消除第一次批量更新后的失稳；")
    A("- **residual 仍钉边界**：norm_post p90 恒等于 0.2500（=tr），sat 0.95–0.997；norm_pre p90=0.31–0.44 仅略超 tr——"
      "原始范数需求已随 tr 减半而降低，但梯度方向仍把 residual 推到边界；")
    A("- **critic 失败更早**：iter 2 起 val MAE 连续 3 次不优于 naive（v2 从 iter 4 起）→ iter 4 早停，mid-eval 未执行；")
    A("- **λ 激活正常**：1.0 → 1.164（realized fti 高于 target 时单调上升）。")
    A("\n## 3. 冻结 Q 与真实 success/FTI 对照\n")
    A(f"- paired Δq_mean=−0.31（CI 跨 0），Δsuccess=0.000，Δfti=−1.22：Q 基本持平、success 持平、力改善——")
    A("本轮没有出现 v1 的 frozen-Q exploitation（Q 升+success 降），也没有 v2 的 Q/力同恶化；")
    A("描述性事实：v2 的 iter5 参数（mid-eval Δfti=−5.07）与本轮 iter4 参数同呈改善方向，而 v2 的 iter6 单次批量更新将其反转——"
      "**失稳源头指向「每 iter 一次的批量 steering 更新」本身**，而非 critic 标签或 λ 规则。\n")
    A("## 4. 结论与后续（用户已批准）\n")
    A("- 点估计方向首次转正但不稳定 → **不构成「稳定且方向正确」信号，不进 5-seed**（预注册硬性规则）；")
    A("- **步长假说排除（tr 减半不改振荡形态）**：不再换 trust region 第三档；")
    A("- 下一步 = Pilot v4a（B 路径，稳定化三改动）：① 缓冲跨 iter 累积 cap 800 episodes recency FIFO；"
      "② 独立 warmup seeds 61000–61099 跑 100 eps 只训 critic（不碰 pre-eval 数据）；"
      "③ 每 iter critic 固定步数 = 2×v3（400 步）minibatch 采样，不随缓冲增长。EMA 不开（v4a 失败归因后由 v4b 单独加）。"
      "trust_region=0.25、steering/λ/停止规则/配对评估协议全部不动。\n")
    A("## 5. 产物清单与 checksums\n")
    A("| 文件 | sha256（前16） |")
    A("|---|---|")
    files = sorted(set(glob.glob(f"{OUT}/*.jsonl") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.csv")))
    with open(f"{OUT}/checksums.sha256", "w") as cf:
        for p in files:
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            cf.write(f"{h}  {p}\n")
            A(f"| {os.path.basename(p)} | {h[:16]} |")
    A("\n（buffer_iter_*.npz、pilot_state.pt、console.log 为大文件本地保留，未纳入表。）")
    open(MD, "w").write("\n".join(lines) + "\n")
    print(f"[OK] wrote {MD}")


if __name__ == "__main__":
    main()
