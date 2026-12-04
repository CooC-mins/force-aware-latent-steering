#!/usr/bin/env python3
"""Pilot v2 归档分析：生成 steering_pilot_v2_summary.md + paired compact csv + checksums。

只读 steering_pilot_v2_2026-12-04/ 产物，不改任何运行代码、不重跑、不续训。
"""
import os, json, glob, hashlib, subprocess
import numpy as np

OUT = "steering_pilot_v2_2026-12-04"
MD = "steering_pilot_v2_summary.md"
B, SEED = 2000, 20261204


def load(path):
    return [json.loads(l) for l in open(path)]


def paired(pre_rows, rows):
    pre = {r["ep_seed"]: r for r in pre_rows}
    common = sorted(set(pre) & {r["ep_seed"] for r in rows})
    cur = {r["ep_seed"]: r for r in rows}
    assert len(common) == len(rows), "存在未配对 eval 行"
    keys = [("success", "success_native"), ("oe_ms_peak", "oe_ms_peak"),
            ("oe_fti", "oe_fti"), ("q_mean", "q_mean")]
    out = {"n_pairs": len(common)}
    for name, k in keys:
        d = np.array([cur[s][k] - pre[s][k] for s in common], dtype=float)
        rng = np.random.default_rng(SEED)
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[f"d_{name}"] = {"point": float(d.mean()), "ci95": [float(lo), float(hi)],
                            "cross0": bool(lo < 0 < hi)}
    return out, common


def main():
    pre = load(f"{OUT}/pre_eval.jsonl")
    post = load(f"{OUT}/post_eval.jsonl")
    mid5 = load(f"{OUT}/mid_eval_iter_05.jsonl")
    iter_log = load(f"{OUT}/iter_log.jsonl")
    hdr = json.load(open(f"{OUT}/run_header.json"))
    final = json.load(open(f"{OUT}/final_summary.json"))
    stop = json.load(open(f"{OUT}/STOP.json"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    post_paired, common = paired(pre, post)
    mid5_paired, _ = paired(pre, mid5)

    # paired compact csv（pre/mid5/post 逐 seed）
    mid5_map = {r["ep_seed"]: r for r in mid5}
    post_map = {r["ep_seed"]: r for r in post}
    csv_path = f"{OUT}/pilot_v2_paired_compact.csv"
    cols = ["success_native", "oe_ms_peak", "oe_fti", "q_mean", "cost_mean", "first_success_env_step"]
    with open(csv_path, "w") as f:
        f.write("ep_seed," + ",".join(f"{c}_{p}" for c in cols for p in ("pre", "mid5", "post")) + "\n")
        for s in common:
            pre_r = {r["ep_seed"]: r for r in pre}[s]
            row = [str(s)]
            for c in cols:
                row.append(str(pre_r.get(c, "")))
            for c in cols:
                row.append(str(mid5_map.get(s, {}).get(c, "")))
            for c in cols:
                row.append(str(post_map[s].get(c, "")))
            f.write(",".join(row) + "\n")

    # 逐 iter 轨迹（含 train jsonl 聚合的 residual norm 分布）
    traj = []
    for r in iter_log:
        it = r["iter"]
        trec = load(f"{OUT}/train_iter_{it:02d}.jsonl")
        norm_pre = [x["residual_norm_pre_mean"] for x in trec]
        row = {
            "iter": it, "n_train": len(trec),
            "train_success": r["train_success"], "realized_fti": r["realized_fti"],
            "fti_dev_from_target": round(r["realized_fti"] - hdr["cost_target"], 4),
            "lambda_pre": r["lambda_pre_update"], "lambda_post": r["lambda"],
            "d_lambda": round(r["lambda"] - r["lambda_pre_update"], 6),
            "sat_rate": r.get("steering_sat_rate_iter"),
            "critic_val_mae": r.get("critic_val_mae"),
            "critic_val_naive_mae": r.get("critic_val_naive_mae"),
            "val_beats_naive": r.get("critic_val_beats_naive"),
            "train_q_mean": r["train_q_mean"],
            "norm_pre_mean": float(np.mean(norm_pre)),
            "norm_pre_p90": float(np.percentile(norm_pre, 90)),
        }
        traj.append(row)
    json.dump({"paired_post": post_paired, "paired_mid5": mid5_paired, "iter_trajectory": traj},
              open(f"{OUT}/v2_analysis.json", "w"), ensure_ascii=False, indent=2)

    def fmt_d(d):
        return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {'跨0' if d['cross0'] else '不跨0'}"

    lines = []
    A = lines.append
    A("# Steering Pilot v2 归档分析（remaining-FTI 约束重构）\n")
    A(f"- 归档日期：2026-12-04；代码 commit：`{commit}`（运行时代码与 commit 0306302 一致）")
    A(f"- 运行配置：trust_region={hdr['trust_region']}，cost_target={hdr['cost_target']}（realized episode oe_fti），"
      f"λ_init=1.0/λ_lr={hdr['lam_lr']}，critic=普通MSE/{hdr['critic_updates']}更新，steering/{hdr['steering_updates']}更新，"
      f"lr={hdr['lr_critic']}，torch_seed={hdr['torch_seed']}，+10mm/baseline seed1")
    A(f"- 规模：pre 100 + train 6 iter × 50 + mid25（iter5）+ post 100 = 475 eps；用时 {final['elapsed_s']:.0f}s ≈ {final['elapsed_s']/3600:.2f}h（≈1.8元）")
    A(f"- 停止原因：`{stop['stop_reason']}`（iter 6，critic val MAE 连续 3 次不优于 naive 全局均值基线，预注册规则）\n")
    A("## 1. paired post-eval（final 参数，100 pairs，bootstrap B=2000 seed=20261204）\n")
    A("| 指标 | pre | post | paired Δ [CI95] |")
    A("|---|---|---|---|")
    A(f"| success | {final['pre']['success']:.3f} | {final['post']['success']:.3f} | {fmt_d(post_paired['d_success'])} |")
    A(f"| oe_ms_peak | {final['pre']['oe_ms_peak']:.2f} | {final['post']['oe_ms_peak']:.2f} | {fmt_d(post_paired['d_oe_ms_peak'])} |")
    A(f"| oe_fti | {final['pre']['oe_fti']:.2f} | {final['post']['oe_fti']:.2f} | {fmt_d(post_paired['d_oe_fti'])} |")
    A(f"| q_mean | {final['pre']['q_mean']:.2f} | {final['post']['q_mean']:.2f} | {fmt_d(post_paired['d_q_mean'])} |")
    A("\n**判定：第三类——paired oe_fti 点估计 +3.95（相对 +109.5%）触发预注册 tail 保护线（>10%），停止扩展，不进 5-seed。**"
      "CI 跨 0 仅作描述性辅助；tail 保护线按点估计判定（与 v1 一致）。Δsuccess=−0.040 未过 −0.05 预警线；Δoe_ms_peak=+0.13 未过 +1N 线。\n")
    A("## 2. paired mid-eval @iter5（25 pairs，iter5 参数）\n")
    A("| 指标 | paired Δ [CI95] |")
    A("|---|---|")
    for name in ("success", "oe_ms_peak", "oe_fti", "q_mean"):
        A(f"| {name} | {fmt_d(mid5_paired[f'd_{name}'])} |")
    A("\n**mid5 改善、final 反转说明**：iter 5 参数下 paired Δoe_fti=−5.07、Δoe_ms_peak=−5.30（力指标改善方向）、"
      "Δsuccess=−0.08（触发预警线但未过 −0.10 停止线）；iter 6 的批量更新（该 iter train realized fti=11.86，λ 升至 1.3058）"
      "使 final 参数反转为 Δoe_fti=+3.95。即单个 iter 的批量 steering 更新即可造成从「改善」到「恶化」的非单调跳变，"
      "是更新动力学不稳定的直接证据；也再次验证「只评估 final、不挑最佳 iter」的预注册纪律是必要的（若按 iter5 挑点会得出误导性结论）。\n")
    A("## 3. 逐 iter 轨迹\n")
    A("| iter | train succ | realized fti | fti−target | λ pre→post（Δλ） | sat | critic val / naive | beats naive | train q_mean |")
    A("|---|---|---|---|---|---|---|---|---|")
    for t in traj:
        A(f"| {t['iter']} | {t['train_success']:.3f} | {t['realized_fti']:.2f} | {t['fti_dev_from_target']:+.2f} | "
          f"{t['lambda_pre']:.4f}→{t['lambda_post']:.4f}（{t['d_lambda']:+.4f}） | {t['sat_rate']:.3f} | "
          f"{t['critic_val_mae']:.2f} / {t['critic_val_naive_mae']:.2f} | {'✓' if t['val_beats_naive'] else '✗'} | {t['train_q_mean']:.2f} |")
    A("\n轨迹解读：")
    A("- **λ 激活机制工作正常**（v1 核心缺陷已修复）：iter 2 realized fti=17.26（偏离 target +13.65）→ λ 从 0.9981 升至 1.1346，"
      "此后随 realized fti 高于 target 持续上升至 1.3058。约束确实参与 steering loss 加权。")
    A("- **realized fti 剧烈振荡**：3.42 → 17.26 → 9.61 → 6.08 → 4.00 → 11.86。λ 每次修正伴随 overshoot 反弹，"
      "对偶更新（每 iter 一次批量）+ critic 滞后形成振荡回路。")
    A("- **residual 全程钉在 trust region 边界**：饱和率 0.80 → 0.99 → 0.92–0.95；norm_pre p90 见下表。"
      "说明 steering 梯度方向始终要求超过 tr=0.5 的步长——每 iter 行为偏移过大。")
    A("- **critic 追不上分布漂移**：标签均值随行为漂移从 ~2.4 跳到 ~17 再回落到 ~10，"
      "val MAE 在 iter 4/5/6 连续 3 次不优于 naive 全局均值基线 → 按预注册停止。")
    A("\n| iter | residual norm_pre mean | norm_pre p90 |")
    A("|---|---|---|")
    for t in traj:
        A(f"| {t['iter']} | {t['norm_pre_mean']:.4f} | {t['norm_pre_p90']:.4f} |")
    A("\n## 4. 冻结 Q 预测与真实 success/FTI 对照\n")
    A("| 阶段 | q_mean | success | oe_fti | 说明 |")
    A("|---|---|---|---|---|")
    A(f"| pre | {final['pre']['q_mean']:.2f} | {final['pre']['success']:.3f} | {final['pre']['oe_fti']:.2f} | Δ=0 基线 |")
    A(f"| mid5 | {mid5_paired and final['pre']['q_mean'] + mid5_paired['d_q_mean']['point']:.2f} | 0.680 | 2.63 | paired Δq=−5.27，Δfti=−5.07（同向） |")
    A(f"| post | {final['post']['q_mean']:.2f} | {final['post']['success']:.3f} | {final['post']['oe_fti']:.2f} | paired Δq=−3.07，Δfti=+3.95（反向） |")
    A("\n- mid5 阶段 Δq 与 Δfti 同向下降（Q 降、力也降）：该 iter 参数下冻结 Q 排序与力约束不冲突；")
    A("- post 阶段 Δq=−3.07 且 Δfti=+3.95：**本次不是 frozen-Q exploitation 模式**（Q 没有上升），steering 同时伤害任务 Q 与力指标，"
      "说明恶化来源是更新动力学（过大步长下的过冲），而非目标冲突；")
    A("- 措辞边界：paired Δ 的 CI 均跨 0，以上为点估计描述，不做显著性宣称。\n")
    A("## 5. 结论与后续（用户已批准）\n")
    A("- v2 证明 remaining-FTI 约束机制**能激活**（λ 随 realized fti 上升），但暴露**更新动力学不稳定**"
      "（振荡 + critic 跟踪失败 + residual 钉在边界）。")
    A("- 下一步（预注册）：Pilot v3 **单变量改动 trust_region 0.5 → 0.25**，其余全部不变；")
    A("- 判读：振荡明显减弱且 success 不恶化 → 证实步长过大是主因；振荡减弱但无收益 → 进入 B（critic 稳定化）；"
      "振荡未减弱 → 检查 λ 更新/批量更新/critic 标签，不换第三档 trust region；任何情况下不进 5-seed。")
    A("\n## 6. 产物清单与 checksums\n")
    files = sorted(glob.glob(f"{OUT}/*.jsonl") + glob.glob(f"{OUT}/*.json")
                   + glob.glob(f"{OUT}/*.csv") + [csv_path])
    seen = set()
    A("| 文件 | sha256（前16） |")
    A("|---|---|")
    with open(f"{OUT}/checksums.sha256", "w") as cf:
        for p in files:
            if p in seen or not os.path.exists(p):
                continue
            seen.add(p)
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            cf.write(f"{h}  {p}\n")
            A(f"| {os.path.basename(p)} | {h[:16]} |")
    A("\n（buffer_iter_*.npz 与 pilot_state.pt 为大文件，本地保留，未纳入 checksums 表；console.log 同。）")
    open(MD, "w").write("\n".join(lines) + "\n")
    print(f"[OK] wrote {MD}")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
