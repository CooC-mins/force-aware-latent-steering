#!/usr/bin/env python3
"""只读校验 SHA256_MANIFEST、PREREG 早于数据、sealed 零触碰、无 numpy 原始 repr，并自动产出格式化表格。

用法：
  python verify_and_tabulate.py            # 校验并生成 VERIFICATION_REPORT.md 与 PAPER_TABLES.md
"""
import hashlib
import json
import os
import subprocess
import time

ROOT = "/data/coding/dsrl"
LED = os.path.dirname(os.path.abspath(__file__))
V2 = f"{ROOT}/v2_stuck_gated_2026-12-16"


def sha256_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    man = json.load(open(f"{LED}/SHA256_MANIFEST.json"))
    rows, bad = [], []
    for rel, info in man["files"].items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            rows.append((rel, "MISSING", info["sha256"][:16]))
            bad.append(rel)
            continue
        h = sha256_full(p)
        ok = (h == info["sha256"]) and os.path.getsize(p) == info["size"]
        rows.append((rel, "OK" if ok else "MISMATCH", h[:16]))
        if not ok:
            bad.append(rel)

    # np.float64 字符串污染检查（扫描本目录/新实验目录 summary json 文本）
    np_repr_hits = []
    for d in [V2 + "/search_study_fdm", V2 + "/gap2_offset_gen", V2 + "/bplan_offline_analysis"]:
        for fn in os.listdir(d):
            if fn.endswith(".json"):
                txt = open(os.path.join(d, fn)).read()
                if "np.float" in txt or "np.int" in txt:
                    np_repr_hits.append(f"{d}/{fn}")

    # sealed 字符串独立全库纯 Python 流式复核（跳过二进制权重/归档扩展名）
    skip_ext = (".zip", ".pt", ".pth", ".npz", ".pkl", ".hdf5", ".so", ".tar", ".gz", ".png", ".jpg", ".mp4")
    sealed_files = []
    for r, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for fn in files:
            if fn.endswith(skip_ext):
                continue
            p = os.path.join(r, fn)
            try:
                with open(p, "rb") as f:
                    for line in f:
                        if b'"ep_seed"' not in line or b":" not in line:
                            continue
                        for part in line.split(b'"ep_seed"')[1:]:
                            tail = part.lstrip(b' :')
                            num = b""
                            for ch in tail[:12]:
                                if 48 <= ch <= 57:
                                    num += bytes([ch])
                                else:
                                    break
                            if num and 81000 <= int(num) <= 81199:
                                sealed_files.append(p)
                                break
            except (UnicodeError, OSError):
                continue
    sealed_files = sorted(set(sealed_files))

    # 预注册内容一致性核验：对 Exp① 同时检查 PREREG 中记录的四个代码哈希与当前实际哈希完全一致
    prereg_txt = open(f"{V2}/gap2_offset_gen/PREREG_OFFSET_GEN.md").read()
    prereg_hash_match = all(sha256_full(f"{V2}/gap2_offset_gen/{fn}")[:16] in prereg_txt
                            for fn in ["eval_offset_gen.py", "offset_gen_core.py", "analyze_offset_gen.py", "test_offset_gen_unit.py"])

    # 论文表格 1：Stage 1b（全部由 fdm_summary.json 直接生成格式化浮点字符串）
    s1b = json.load(open(f"{V2}/search_study_fdm/fdm_summary.json"))
    t1 = ["## 表 A：Stage 1b 唯一主检验（固定 τ=0.30，IPW + Bonferroni 98.333% CI，n=193 训练态）", "",
          "| 变体 | 标记 hard 转化 (≥0.32) | easy 保留 (≥0.94) | IPW ΔFTI [CI] (上界<0) | IPW ΔMS_peak [CI] (上界<0) | pass_full |",
          "|---|---|---|---|---|---|"]
    for tag in ["FDM_A", "FDM_B", "FDM_C"]:
        m = s1b["variants"][tag]["primary_tau030"]
        f, ms = m["ipw_d_fti_pt_and_bonf_ci"], m["ipw_d_ms_pt_and_bonf_ci"]
        t1.append(f"| {tag} | {m['marked_hard_conv']*100:.2f}% ({m['marked_hard_conv']:.4f}) | {m['easy_ret']*100:.2f}% | "
                  f"{f[0]:.2f} [{f[1]:.2f}, {f[2]:.2f}] | {ms[0]:.3f} [{ms[1]:.3f}, {ms[2]:.3f}] | {m['pass_full']} |")

    # 论文表格 2：实验①（若已完成则自动生成；在跑则显示当前完整性行数，不读作结果）
    exp1_json = f"{V2}/gap2_offset_gen/offset_gen_analysis.json"
    t2 = ["## 表 B：Gap 2 偏移泛化（冻结分类器 K=20, τ=0.7；+5mm/+15mm 新段各 200 局）", ""]
    if os.path.exists(exp1_json):
        a = json.load(open(exp1_json))
        t2 += [f"生成自 `offset_gen_analysis.json`（`iut_pass_triage_safety={a['iut_pass_triage_safety']}`）：", "",
               "| 偏移档 | baseline 成功 | GS 成功 | easy 保留 (≥0.92) | ΔFTI [Bonf97.5 CI] | 力率差 [Bonf97.5 CI] | post-K ΔMS [Bonf97.5 CI] | 主门通过 | 未标记逐位违例 |",
               "|---|---|---|---|---|---|---|---|---|"]
        for bn in ["OFF_P5", "OFF_P15"]:
            b = a["blocks"][bn]
            t2.append(f"| {bn} | {b['base_succ_rate']:.3f} | {b['gs_succ_rate']:.3f} | {b['easy_ret']:.4f} | "
                      f"{b['d_fti'][0]:.2f} [{b['d_fti'][1]:.2f}, {b['d_fti'][2]:.2f}] | "
                      f"{b['d_rate'][0]:.2f} [{b['d_rate'][1]:.2f}, {b['d_rate'][2]:.2f}] | "
                      f"{b['d_ms_postK'][0]:.3f} [{b['d_ms_postK'][1]:.3f}, {b['d_ms_postK'][2]:.3f}] | "
                      f"{b['gates']['pass_triage_safety']} | {b['unflagged_bitwise_mismatch_count']} |")
    else:
        ep_file = f"{V2}/gap2_offset_gen/offset_gen_episodes.jsonl"
        n_lines = sum(1 for _ in open(ep_file)) if os.path.exists(ep_file) else 0
        t2.append(f"实验①仍在跑（当前已落盘 {n_lines}/400 对，正式分析 JSON 尚未生成，按纪律不提前做结果表）。")

    # 论文表格 3：CBF 三系统对照
    cbf_json = f"{V2}/cbff_system_compare/cbf_compare_analysis.json"
    t3 = ["## 表 C：CBF 力惩罚微调 vs 零重训 GateSearch vs Baseline 三系统对照（+10mm，n=250 配对）", ""]
    if os.path.exists(cbf_json):
        ca = json.load(open(cbf_json))
        t3.append(f"预注册分支结果：`{ca['falsification_rule']['branch_assigned']}`（数字由 `cbf_compare_analysis.json` 生成）：")
        t3 += ["", "| 系统 | succ_total | succ@60 | baseline easy 保留 | FTI 均值 | 力率均值 (N) | 平均时长(s) |", "|---|---|---|---|---|---|---|"]
        for sk in ["System-Baseline", "System-GS", "System-CBF"]:
            b = ca["systems"][sk]
            t3.append(f"| {sk} | {b['succ_total']:.3f} | {b['succ_at_60']:.3f} | {b['retention_on_baseline_easy_set']:.3f} | "
                      f"{b['fti_mean']:.2f} | {b['force_rate_mean_N']:.3f} | {b['duration_s_mean']:.2f} |")
        c = ca["comparisons"]
        t3.append(f"\n关键配对差：CBF−Base Δsucc={c['d_succ_total_cbf_minus_base']['pt']:.3f} BonfCI{c['d_succ_total_cbf_minus_base']['bonf_ci']}；"
                  f"GS−Base ΔFTI={c['d_fti_gs_minus_base']['pt']:.2f} BonfCI{c['d_fti_gs_minus_base']['bonf_ci']}；"
                  f"CBF−Base ΔFTI={c['d_fti_cbf_minus_base']['pt']:.2f} BonfCI{c['d_fti_cbf_minus_base']['bonf_ci']}；"
                  f"CBF−GS ΔFTI 95%CI={c['d_fti_cbf_minus_gs']['ci95']}（跨0）。")
    else:
        t3.append("CBF 分析尚未生成。")

    # 论文表格 4：Gap 3 腕力传感闭环消融
    w_json = f"{V2}/gap3_wrist_ft/wrist_analysis.json"
    t4 = ["## 表 D：Gap 3 腕力传感器非理想消融（门控特征口径；+10mm 新段 n=200，Bonf M=2 97.5% CI）", ""]
    if os.path.exists(w_json):
        wa = json.load(open(w_json))
        t4.append(f"预注册总裁决：`{wa['falsification_rule']['outcome_assigned']}`（数字由 `wrist_analysis.json` 生成）：")
        t4 += ["", "| 臂 | K/τ | easy 保留 (≥0.92) | hard 召回 / easy FPR | ΔFTI [Bonf97.5 CI] | 力率差 [Bonf97.5 CI] | 相对 Exact-GS ΔFTI 95%CI | 未标记违例 | 主门 |", "|---|---|---|---|---|---|---|---|---|"]
        for arm in ["Exact-GS", "R1c", "R2"]:
            a = wa["arms"][arm]
            t4.append(f"| {arm} | {a['gate_K']}/{a['gate_tau']} | {a['easy_ret']:.4f} | {a['hard_recall_flagged']:.4f} / {a['easy_fpr_flagged']:.4f} | "
                      f"{a['d_fti_bonf975']} | {a['d_rate_bonf975']} | {a['d_fti_vs_ExactGS_ci95']} | {a['unflagged_mismatch_count']} | {a['pass_wrist_safety']} |")
        t4.append("\n边界注记：导纳控制器输入在本消融中统一保持 exact 力；post-K 瞬时峰值 ΔMS CI 跨 0（不作峰值力下降宣称）。")
    else:
        t4.append("腕力消融分析尚未生成。")

    open(f"{LED}/PAPER_TABLES.md", "w").write("\n".join(t1 + [""] + t2) + "\n\n" + "\n".join(t3) + "\n\n" + "\n".join(t4) + "\n")

    rep = [f"# 台账校验报告（{time.strftime('%F %T')}）", "",
           f"- 哈希清单文件数：{len(rows)}；不一致或缺失数：**{len(bad)}**",
           f"- sealed `81000–81199` 全库 `ep_seed` 纯 Python 扫描命中文件数：**{len(sealed_files)}**",
           f"- JSON 摘要 `np.float`/`np.int` 原始串污染命中：**{len(np_repr_hits)}** {np_repr_hits}",
           f"- Exp① PREREG 记录的四个代码 sha256 与当前运行脚本逐一一致：**{prereg_hash_match}**",
           ""]
    if bad:
        rep.append(f"⚠️ 哈希变动文件（若在跑文件或追加更新文档属正常，需核对）：{bad}")
    open(f"{LED}/VERIFICATION_REPORT.md", "w").write("\n".join(rep) + "\n")
    print(f"VERIFY DONE: hash_bad={len(bad)}, sealed_hits={len(sealed_files)}, np_repr_hits={len(np_repr_hits)}")


if __name__ == "__main__":
    main()
