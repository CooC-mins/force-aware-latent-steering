#!/usr/bin/env python3
"""Steering pilot 收尾分析：生成 steering_pilot_summary.md + compact csv + checksums。
只读 steering_pilot_2026-12-04/ 产物；paired bootstrap（B=2000, seed=20261204）描述性，不做显著性宣称。
"""
import json, csv, subprocess, os
import numpy as np

OUT = "steering_pilot_2026-12-04"
B, rng = 2000, np.random.default_rng(20261204)

def load_jsonl(p):
    return [json.loads(l) for l in open(p)]

def boot_ci(diffs):
    diffs = np.asarray(diffs, float)
    if len(diffs) == 0:
        return None
    boots = [float(diffs[rng.integers(0, len(diffs), len(diffs))].mean()) for _ in range(B)]
    return float(diffs.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

pre = load_jsonl(f"{OUT}/pre_eval.jsonl")
post = load_jsonl(f"{OUT}/post_eval.jsonl")
mid5 = load_jsonl(f"{OUT}/mid_eval_iter_05.jsonl")
iters = load_jsonl(f"{OUT}/iter_log.jsonl")
stop = json.load(open(f"{OUT}/STOP.json"))
final = json.load(open(f"{OUT}/final_summary.json"))
header = json.load(open(f"{OUT}/run_header.json"))

pre_d = {r["ep_seed"]: r for r in pre}
post_d = {r["ep_seed"]: r for r in post}
common = sorted(set(pre_d) & set(post_d))
# init hash 配对验证
hash_ok = all(pre_d[s]["init_state_hash"] == post_d[s]["init_state_hash"] for s in common)

METRICS = ["success_native", "oe_ms_peak", "oe_fti", "q_mean", "cost_mean", "contact_steps_oe"]
paired = {}
for m in METRICS:
    paired[m] = boot_ci([post_d[s][m] - pre_d[s][m] for s in common])
# 首次成功步配对（双方均成功）
fs = [(post_d[s]["first_success_env_step"], pre_d[s]["first_success_env_step"])
      for s in common if pre_d[s]["first_success_env_step"] is not None and post_d[s]["first_success_env_step"] is not None]
paired["first_success_env_step"] = boot_ci([a - b for a, b in fs]) if fs else None

# mid5 paired（25 seeds，mid5 与 post 同参数，评估随机性差异见 summary）
mid_d = {r["ep_seed"]: r for r in mid5}
common_mid = sorted(set(pre_d) & set(mid_d))
paired_mid = {m: boot_ci([mid_d[s][m] - pre_d[s][m] for s in common_mid]) for m in METRICS}

# compact csv
with open(f"{OUT}/pilot_compact.csv", "w", newline="") as f:
    w = csv.writer(f)
    hdr = ["phase", "iter", "ep_seed", "success_native", "first_success_env_step", "contact_steps_oe",
           "oe_ms_peak", "oe_fti", "over_limit_1N", "over_limit_2N", "over_limit_5N", "over_limit_10N",
           "q_mean", "cost_mean", "residual_norm_pre_mean", "residual_sat_rate_cum", "lambda"]
    w.writerow(hdr)
    for phase, rows in [("pre", pre), ("mid5", mid5), ("post", post)]:
        for r in sorted(rows, key=lambda x: x["ep_seed"]):
            w.writerow([phase, r.get("iter"), r["ep_seed"], r["success_native"], r["first_success_env_step"],
                        r["contact_steps_oe"], r["oe_ms_peak"], r["oe_fti"], r["over_limit_1N"],
                        r["over_limit_2N"], r["over_limit_5N"], r["over_limit_10N"], r["q_mean"],
                        r["cost_mean"], r["residual_norm_pre_mean"], r["residual_sat_rate_cum"], r["lambda"]])
    for it in range(1, 6):
        p = f"{OUT}/train_iter_{it:02d}.jsonl"
        if os.path.exists(p):
            for r in load_jsonl(p):
                w.writerow(["train", it, r["ep_seed"], r["success_native"], r["first_success_env_step"],
                            r["contact_steps_oe"], r["oe_ms_peak"], r["oe_fti"], r["over_limit_1N"],
                            r["over_limit_2N"], r["over_limit_5N"], r["over_limit_10N"], r["q_mean"],
                            r["cost_mean"], r["residual_norm_pre_mean"], r["residual_sat_rate_cum"], r["lambda"]])

def fmt(t, nd=3):
    if t is None:
        return "n/a"
    m, lo, hi = t
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"

L = []
L.append("# steering_pilot_summary.md — Steering Pilot 汇总（2026-12-04）\n")
L.append("身份：critic-guided constrained steering pilot（不宣称完整 constrained RL）。单 seed（baseline seed1 ckpt）、+10mm、配对 eval seeds 60000~60099。paired bootstrap（B=2000）为描述性辅助线，不做显著性宣称。\n")
L.append("\n## 0. 运行事实\n")
L.append(f"- 启动于锁定工作树（内容=commit `394a884`/`ec2b6b2`，见 §6 哈希映射）；规格见 steering_pilot_plan.md")
L.append(f"- **第 5 iter 后触发停止条件**：`{stop['stop_reason']}`，elapsed={stop['elapsed_s']:.0f}s；总时长 {final['elapsed_s']:.0f}s ≈ {final['elapsed_s']/3600:.2f} GPU-h ≈ {final['elapsed_s']/3600*1.38:.1f} 元（预算上限 3.5h/4.8 元）")
L.append(f"- 完成 episodes：pre 100 + train 250（5 iter × 50）+ mid 25 + post 100 = 475 / 1275 上限")
L.append(f"- 只评估 final 参数（iter 5 结束态）；init hash 配对验证：{'全部一致' if hash_ok else '存在不一致！'}（n_pairs={len(common)}）")
L.append("\n## 1. pre/post paired 结果（100 配对 eps，post−pre）\n")
L.append("| 指标 | pre 均值 | post 均值 | paired 差 [boot 95%CI] |")
L.append("|---|---|---|---|")
pre_s, post_s = final["pre"], final["post"]
L.append(f"| success_native | {pre_s['success']:.3f} | {post_s['success']:.3f} | {fmt(paired['success_native'])} |")
L.append(f"| oe_ms_peak (N) | {pre_s['oe_ms_peak']:.2f} | {post_s['oe_ms_peak']:.2f} | {fmt(paired['oe_ms_peak'], 2)} |")
L.append(f"| oe_fti (N·s) | {pre_s['oe_fti']:.2f} | {post_s['oe_fti']:.2f} | {fmt(paired['oe_fti'], 2)} |")
L.append(f"| q_mean（冻结 Q） | {pre_s['q_mean']:.2f} | {post_s['q_mean']:.2f} | {fmt(paired['q_mean'], 2)} |")
L.append(f"| cost_mean（chunk 标签均值） | {pre_s['cost_mean']:.4f} | {post_s['cost_mean']:.4f} | {fmt(paired['cost_mean'], 4)} |")
if paired["first_success_env_step"]:
    L.append(f"| 首次成功步（双方成功 n={len(fs)}） | — | — | {fmt(paired['first_success_env_step'], 1)} |")
L.append("\n## 2. 训练逐 iter 轨迹\n")
L.append("| iter | train success | oe_ms_peak | oe_fti | cost_mean | q_mean | λ | steering 饱和率 | critic val 正样本MAE | 全零基线MAE |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for r in iters:
    L.append(f"| {r['iter']} | {r['train_success']:.3f} | {r['train_oe_ms_peak']:.2f} | {r['train_oe_fti']:.2f} | "
             f"{r['train_cost_mean']:.4f} | {r['train_q_mean']:.2f} | {r['lambda']:.4f} | {r['steering_sat_rate_iter']:.3f} | "
             f"{r.get('critic_val_pos_mae')} | {r.get('critic_val_zero_pos_mae')} |")
L.append("\nmid5（25 配对 seeds，与 post 同参数）paired："
         + f"Δsuccess={fmt(paired_mid['success_native'])}，Δoe_ms_peak={fmt(paired_mid['oe_ms_peak'],2)}，Δoe_fti={fmt(paired_mid['oe_fti'],2)}，Δq_mean={fmt(paired_mid['q_mean'],2)}")
L.append("\n## 3. 停止条件审计（重要：含实现缺陷披露）\n")
L.append("- **触发规则**：`frozen_q_up_but_success_down`（冻结 Q 改善但真实 paired success 恶化）。")
L.append("- **实现缺陷（如实披露）**：该规则的 Q 比较误用**非配对**均值（pre 100 seeds vs mid 25 seeds），而非预注册意图的同 seed paired 比较。实际 paired 数据：Δq_mean=−3.83 [CI 见上]（Q 在同 seeds 上**下降**而非改善），Δsuccess=−0.080（达 0.05 预警线、未达 0.10 停止线）。**按配对语义，该条件不应触发**；属误触发（false trigger）。")
L.append("- 其余条件状态：λ 始终 ≈1.0（无发散）；residual 饱和率 iter2~5 连续 >0.8（0.88~0.93，已达 4 连续，再 1 iter 即触发饱和停止）；critic val 正样本 MAE iter2/3 差于全零基线、iter4/5 转好（未达连续 3 次）。")
L.append("- 注：评估协议含 SAC actor 随机采样（deterministic=False），同一参数在不同 RNG 流位置结果有波动——mid5（25 seeds，fti Δ−4.52）与 post（100 seeds，fti Δ+3.56）的差异即源于此。与 Gate 1 评估协议同源。")
L.append("\n## 4. 按预注册三类结论的解释\n")
L.append(f"- post-eval：**success 近似保持**（Δ{paired['success_native'][0]:+.3f}，CI 跨 0），**oe_ms_peak 略降**（Δ{paired['oe_ms_peak'][0]:+.2f}N，CI {fmt(paired['oe_ms_peak'],2)}），但 **oe_fti 明显恶化**：Δ{paired['oe_fti'][0]:+.2f} N·s（相对 {paired['oe_fti'][0]/pre_s['oe_fti']*100:+.0f}%，CI {fmt(paired['oe_fti'],2)}，远超 +10% 阈值）。")
L.append("- **判定：第三类——力指标恶化 → 停止扩展，回到 cost/Q/trust-region 设计诊断。**")
L.append("- 机制线索（描述性）：λ 几乎不动（实测成本均值≈target 0.201，约束处于临界），steering 损失里 −Q_task 项主导 → residual 被钉在 trust-region 边界（饱和率 0.88~0.93）追逐冻结 Q；M0.5 已示冻结 Q 与高接触力正相关（ρ≈+0.5），与 fti 恶化方向一致。critic 级联链条（cost critic 对零膨胀标签的判别力有限）进一步削弱约束效力。")
L.append("\n## 5. 产物清单\n")
L.append("| 文件 | 内容 |")
L.append("|---|---|")
L.append("| pre_eval.jsonl / post_eval.jsonl / mid_eval_iter_05.jsonl | 配对评估原始记录（含 init_state_hash） |")
L.append("| train_iter_01~05.jsonl | 训练 rollout 逐 episode 记录 |")
L.append("| iter_log.jsonl | 逐 iter 日志（loss/λ/饱和率/critic val/停止条件） |")
L.append("| pilot_compact.csv | pre/mid/post/train 全部 episode 紧凑合并 |")
L.append("| buffer_iter_*.npz / pilot_state.pt | 断点恢复状态（非评估对象） |")
L.append("| final_summary.json / STOP.json / run_header.json | 终态摘要 / 停止记录 / 运行配置 |")
L.append("| checksums.sha256 | 本目录产物校验和 |")
L.append("\n## 6. 哈希映射说明\n")
L.append("pilot 批准后曾为 GitHub 推送清洗历史（移除误入库的 210MB conda 安装包），commit 哈希重写：执行单中 `b3b8f5d`→`fd4aca3`（M0.5）、`ec2b6b2`→`394a884`（pilot 锁定）。**文件内容逐字节未变**，本 pilot 即从该工作树运行。")
L.append("\n## 7. 状态\n")
L.append("**已暂停，等待人工审查。**未进入 5-seed、未扫参、未改任何训练代码。")
open("steering_pilot_summary.md", "w").write("\n".join(L) + "\n")
print("[write] steering_pilot_summary.md")

# checksums
files = sorted(f for f in os.listdir(OUT) if f != "checksums.sha256")
with open(f"{OUT}/checksums.sha256", "w") as f:
    subprocess.run(["sha256sum"] + files, cwd=OUT, stdout=f)
print("[write] checksums.sha256")
print(json.dumps({m: paired[m] for m in ("success_native", "oe_ms_peak", "oe_fti")}, indent=1))
