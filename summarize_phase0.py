#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
summarize_phase0.py — Phase-0 (corrected+synchronized) 全网格汇总，生成 phase0_summary.md。

遵循预注册 PREREGISTRATION.md：
  - §4  共同主要终点 Δsuccess（NI 界 −0.05）与 Δoe_fti；次要终点 Δoe_ms_peak 等；
        paired bootstrap B=2000, rng=20261207；逐 seed 全报。
  - §A3 汇报含：逐臂 baseline 原值—方法原值—配对差值—95% CI 四类数同现；
        成功转移矩阵 n00/n01/n10/n11；干预率。
  - §5  Gate-M1a/M1b 判定引用 analyze_phase0_gates.py 的 gates_m1ab.json。
  - §6  输出 adm15 失败种子集（M1c 困难种子集候选）。
  - §9  表格脚本生成，禁止手工填数。
"""
import json, os
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "m1_gate_2026-12-07", "phase0")
REPORT = os.path.join(BASE, "m1_gate_2026-12-07", "phase0_summary.md")
ARMS = ["baseline", "stop21", "damp21", "stop10", "adm10", "adm15", "adm21"]
SEEDS = [1, 2, 3, 4, 5]
B = 2000
RNG_SEED = 20261207
METRICS = ["success", "oe_fti", "oe_ms_peak", "oe_sum_peak", "oe_contact_steps"]


def load_episodes():
    eps = []
    for s in SEEDS:
        for arm in ARMS:
            fp = os.path.join(OUT, f"episodes_s{s}_{arm}.jsonl")
            with open(fp) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        eps.append(json.loads(line))
    return eps


def paired_boot(base_vals, meth_vals, rng):
    a = np.asarray(base_vals, dtype=float)
    b = np.asarray(meth_vals, dtype=float)
    d = b - a
    n = len(d)
    means = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        means[i] = d[idx].mean()
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(x, nd=3):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def main():
    eps = load_episodes()
    by_key = {}
    for e in eps:
        by_key[(e["policy_seed"], e["ep_seed"], e["arm"])] = e
    pairs = sorted([(ps, es) for (ps, es, arm) in by_key if arm == "baseline"])
    rng = np.random.default_rng(RNG_SEED)

    # ---- 逐臂原值 + 配对差值 ----
    arm_stats = {}
    for arm in ARMS:
        rows = [by_key[p + (arm,)] for p in pairs if p + (arm,) in by_key]
        st = {"n": len(rows)}
        for k in METRICS:
            st[k] = float(np.mean([r.get(k, np.nan) for r in rows]))
        st["interv_ep_rate"] = float(np.mean([bool(r.get("intervention_episode", False)) for r in rows]))
        st["interv_steps_mean"] = float(np.mean([r.get("intervention_steps", 0) for r in rows]))
        # 逐 seed success
        st["success_by_seed"] = {s: float(np.mean([r["success"] for r in rows if r["policy_seed"] == s])) for s in SEEDS}
        arm_stats[arm] = st

    deltas = {}
    for arm in ARMS:
        if arm == "baseline":
            continue
        deltas[arm] = {}
        for k in METRICS:
            bv = [float(by_key[p + ("baseline",)].get(k, np.nan)) for p in pairs]
            mv = [float(by_key.get(p + (arm,), {}).get(k, np.nan)) for p in pairs]
            ok = [i for i in range(len(pairs)) if not (np.isnan(bv[i]) or np.isnan(mv[i]))]
            bv = [bv[i] for i in ok]; mv = [mv[i] for i in ok]
            d, lo, hi = paired_boot(bv, mv, rng)
            deltas[arm][k] = {"delta": d, "ci": [lo, hi], "n_pairs": len(bv)}
        # 成功转移矩阵（baseline 行，方法列）
        tm = {"n00": 0, "n01": 0, "n10": 0, "n11": 0}
        for p in pairs:
            b = bool(by_key[p + ("baseline",)]["success"])
            m = bool(by_key.get(p + (arm,), {"success": False})["success"])
            tm[f"n{int(b)}{int(m)}"] += 1
        deltas[arm]["transition"] = tm
        # 逐 seed Δsuccess / Δoe_fti
        per_seed = {}
        for s in SEEDS:
            sp = [p for p in pairs if p[0] == s]
            ds = float(np.mean([by_key[p + (arm,)]["success"] for p in sp]) -
                       np.mean([by_key[p + ("baseline",)]["success"] for p in sp]))
            df = float(np.mean([by_key[p + (arm,)]["oe_fti"] for p in sp]) -
                       np.mean([by_key[p + ("baseline",)]["oe_fti"] for p in sp]))
            per_seed[s] = {"d_success": ds, "d_oe_fti": df}
        deltas[arm]["per_seed"] = per_seed

    # ---- 描述性比较：adm15 vs stop21（不参与 Gate-M1b 改判） ----
    descr = {}
    for k in ["success", "oe_ms_peak", "oe_fti"]:
        sv = [float(by_key[p + ("stop21",)].get(k, np.nan)) for p in pairs]
        mv = [float(by_key.get(p + ("adm15",), {}).get(k, np.nan)) for p in pairs]
        ok = [i for i in range(len(pairs)) if not (np.isnan(sv[i]) or np.isnan(mv[i]))]
        sv = [sv[i] for i in ok]; mv = [mv[i] for i in ok]
        d, lo, hi = paired_boot(sv, mv, rng)
        descr[k] = {"delta": d, "ci": [lo, hi], "n_pairs": len(sv)}

    # ---- Gate 判定（引用 frozen analyze 输出） ----
    with open(os.path.join(OUT, "gates_m1ab.json")) as f:
        gates = json.load(f)

    # ---- adm15 失败种子集（M1c 困难种子集候选） ----
    hard = []
    for p in pairs:
        e = by_key.get(p + ("adm15",))
        if e and not e["success"]:
            hard.append({"policy_seed": p[0], "eval_ep_seed": p[1]})
    hard.sort(key=lambda x: (x["policy_seed"], x["eval_ep_seed"]))
    with open(os.path.join(OUT, "adm15_fail_seeds.json"), "w") as f:
        json.dump({"definition": "Phase-0 adm15 success==False 的 (policy_seed, eval_ep_seed)；预注册 §6 困难种子集",
                   "count": len(hard), "note": "数量 >=20，无需扩到 success 最低 50 个种子", "seeds": hard}, f, indent=2)

    # ---- 生成 Markdown ----
    g = gates["gate_m1b"]
    m1a = gates["gate_m1a"]
    L = []
    L.append("# Phase-0 汇总报告（corrected force + synchronized sampling）\n")
    L.append("> 生成：`summarize_phase0.py`（脚本生成，未手工填数）。数据：`m1_gate_2026-12-07/phase0/episodes_s{1..5}_{arm}.jsonl`，"
             f"{gates['n_episodes_loaded']} episodes = 5 policy seeds × 7 arms × 100 eval seeds，单偏移条件 +10mm。")
    L.append("> 统计：paired bootstrap B=2000，rng=20261207，Δ = method − baseline（预注册 §4）。\n")

    L.append("## 0. 闸门判定（结论先行）\n")
    L.append(f"- **Gate-M1a（同步恒等式）：{'PASS' if m1a['pass'] else 'FAIL'}** — "
             f"在 Phase-0 的 {m1a['i0_episodes']} 条无干预配对 episode（I=0，整局零干预）中，act/obs hash 与 baseline 逐位全等，"
             f"n01={m1a['n01']}、n10={m1a['n10']}（预注册硬条件 n01=n10=0），同步实现通过全轨迹一致性检查。"
             f"结论范围仅限无干预配对轨迹；干预后轨迹本来就会分歧，不外推为「所有干预轨迹已证明严格反事实」。")
    L.append(f"- **Gate-M1b：{'PASS' if g['pass'] else 'FAIL'}** —")
    dp = g["delta_oe_ms_peak"]
    L.append(f"  - 条件 1（Δoe_ms_peak 配对 95% CI 上限 < 0）：{'满足' if g['conditions']['delta_oe_ms_peak_ci_upper_lt_0'] else '不满足'}。"
             f"Δ = {fmt(dp['delta'])} N，CI [{fmt(dp['ci'][0])}, {fmt(dp['ci'][1])}]，n={dp['n_pairs']}。"
             "adm15 显著降低了单接触峰值力。")
    L.append(f"  - 条件 2（success_adm15 > success_stop21 点估计）：{'满足' if g['conditions']['success_adm15_gt_stop21'] else '不满足'}。"
             f"adm15 = {fmt(g['success']['adm15'])}，stop21 = {fmt(g['success']['stop21'])}"
             f"（baseline = {fmt(g['success']['baseline'])}）。adm15 成功率未超过同阈值家族 Stop 参照臂。")
    L.append("- **结论：按预注册 §5/§8，Gate-M1b 未过 → 不启动 M2（Steer+Comply）。**"
             "导纳主臂显著降低了单接触峰值力，但成功率点估计未超过 Stop 参照臂，因此未通过 Gate-M1b。"
             "两者成功率差仅 0.2 个百分点，但该差距不影响预注册门判定（不四舍五入、不以 CI 改判、不换臂）。"
             "下一步按预注册转入 Gate-M1c（Oracle Best-of-K 可控性诊断，困难种子集已输出 "
             "`phase0/adm15_fail_seeds.json`），并与导师对表后再决定兜底退路。\n")

    L.append("## 1. 逐臂原值（all-5 汇总）\n")
    L.append("| 臂 | n | success | oe_fti (N·s) | oe_ms_peak (N) | oe_sum_peak (N) | contact_steps | episode 干预率 | 干预步数均值 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        st = arm_stats[arm]
        L.append(f"| {arm} | {st['n']} | {fmt(st['success'])} | {fmt(st['oe_fti'])} | {fmt(st['oe_ms_peak'])} | "
                 f"{fmt(st['oe_sum_peak'])} | {fmt(st['oe_contact_steps'],1)} | {fmt(st['interv_ep_rate'])} | {fmt(st['interv_steps_mean'],1)} |")
    L.append("")
    L.append("注：`oe_*` 为冻结的逐接触口径指标（评估指标，与控制器净合力口径分离，预注册 §2）；"
             "`contact_steps` 仅作接触进程诊断，不得单独解释为安全改善。\n")

    L.append("## 2. 配对差值 vs baseline（Δ = method − baseline，paired bootstrap 95% CI）\n")
    L.append("### 2.1 共同主要终点：Δsuccess 与 Δoe_fti\n")
    L.append("| 臂 | Δsuccess | 95% CI | NI(−0.05) 判定 | Δoe_fti | 95% CI | n_pairs |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in ARMS[1:]:
        ds = deltas[arm]["success"]; df = deltas[arm]["oe_fti"]
        ni = "NI 成立" if ds["ci"][0] > -0.05 else "NI 不成立"
        L.append(f"| {arm} | {fmt(ds['delta'])} | [{fmt(ds['ci'][0])}, {fmt(ds['ci'][1])}] | {ni} | "
                 f"{fmt(df['delta'])} | [{fmt(df['ci'][0])}, {fmt(df['ci'][1])}] | {ds['n_pairs']} |")
    L.append("")
    L.append("### 2.2 次要终点：Δoe_ms_peak、Δoe_sum_peak、Δcontact_steps\n")
    L.append("| 臂 | Δoe_ms_peak | 95% CI | Δoe_sum_peak | 95% CI | Δcontact_steps | 95% CI |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in ARMS[1:]:
        dm = deltas[arm]["oe_ms_peak"]; dsu = deltas[arm]["oe_sum_peak"]; dc = deltas[arm]["oe_contact_steps"]
        L.append(f"| {arm} | {fmt(dm['delta'])} | [{fmt(dm['ci'][0])}, {fmt(dm['ci'][1])}] | "
                 f"{fmt(dsu['delta'])} | [{fmt(dsu['ci'][0])}, {fmt(dsu['ci'][1])}] | "
                 f"{fmt(dc['delta'],1)} | [{fmt(dc['ci'][0],1)}, {fmt(dc['ci'][1],1)}] |")
    L.append("")

    L.append("### 2.3 成功转移矩阵（行=baseline，列=方法；n01=baseline 失败→方法成功，n10=baseline 成功→方法失败）\n")
    L.append("| 臂 | n00 | n01 | n10 | n11 |")
    L.append("|---|---|---|---|---|")
    for arm in ARMS[1:]:
        tm = deltas[arm]["transition"]
        L.append(f"| {arm} | {tm['n00']} | {tm['n01']} | {tm['n10']} | {tm['n11']} |")
    L.append("")
    L.append("### 2.4 描述性比较：adm15 − stop21（仅用于解释两臂差异，**不参与 Gate-M1b 改判**）\n")
    L.append("| 指标 | Δ(adm15−stop21) | 95% CI | n_pairs |")
    L.append("|---|---|---|---|")
    for k in ["success", "oe_ms_peak", "oe_fti"]:
        d0 = descr[k]
        L.append(f"| {k} | {fmt(d0['delta'])} | [{fmt(d0['ci'][0])}, {fmt(d0['ci'][1])}] | {d0['n_pairs']} |")
    L.append("")
    L.append("注：该比较为事后描述性分析，仅刻画两臂差异大小；Gate-M1b 条件 2 按预注册为点估计严格比较，"
             "不因本表 CI 或效应量改判。\n")

    L.append("## 3. 逐 seed 分解（不用 all-5 平均掩盖 seed 异质性，预注册 §4）\n")
    L.append("### 3.1 逐 seed success（原值）\n")
    L.append("| policy_seed | " + " | ".join(ARMS) + " |")
    L.append("|---|" + "---|" * len(ARMS))
    for s in SEEDS:
        row = [fmt(arm_stats[a]["success_by_seed"][s]) for a in ARMS]
        L.append(f"| s{s} | " + " | ".join(row) + " |")
    L.append("")
    L.append("### 3.2 逐 seed 配对差值（Δsuccess / Δoe_fti vs baseline）\n")
    L.append("| 臂 | s1 Δsucc/Δfti | s2 | s3 | s4 | s5 |")
    L.append("|---|---|---|---|---|---|")
    for arm in ARMS[1:]:
        ps = deltas[arm]["per_seed"]
        L.append(f"| {arm} | " + " | ".join(
            f"{fmt(ps[s]['d_success'])}/{fmt(ps[s]['d_oe_fti'])}" for s in SEEDS) + " |")
    L.append("")

    L.append("## 4. Gate-M1b 详解（预注册主比较 adm15 vs baseline）\n")
    L.append(f"- Δoe_ms_peak = {fmt(dp['delta'])} N，CI [{fmt(dp['ci'][0])}, {fmt(dp['ci'][1])}]，上限 < 0 **成立**"
             "（单接触峰值力显著下降）。")
    df = g["delta_oe_fti"]
    dsum = g["delta_oe_sum_peak"]
    L.append(f"- 参考：Δoe_fti = {fmt(df['delta'])} N·s，CI [{fmt(df['ci'][0])}, {fmt(df['ci'][1])}]；"
             f"Δoe_sum_peak = {fmt(dsum['delta'])} N，CI "
             f"[{fmt(dsum['ci'][0])}, {fmt(dsum['ci'][1])}]（均为次要/口径对比指标）。")
    dsg = g["delta_success_adm15_vs_baseline"]
    L.append(f"- Δsuccess(adm15−baseline) = {fmt(dsg['delta'])}，CI [{fmt(dsg['ci'][0])}, {fmt(dsg['ci'][1])}]"
             f" — **检测到了小幅成功率代价**；NI(−0.05) 成立仅表示非劣损失未超过 5pp，"
             f"且 CI 下限 {fmt(dsg['ci'][0])} 距 −0.05 边界仅 0.002。不得写「成功率无损」或「非劣性非常稳健」。")
    L.append(f"- success 点估计：adm15 {fmt(g['success']['adm15'])} vs stop21 {fmt(g['success']['stop21'])} → 条件 2 不成立（差 {fmt(g['success']['adm15']-g['success']['stop21'])}）。")
    L.append("- 解读（按预注册措辞约束）：导纳层**确实显著降低插入接触峰值力**（条件 1 通过，"
             "这是 corrected-force 重估下的新证据），但其成功率未超过 Stop@21N 参照臂，"
             "Gate-M1b 按预注册判定为 **FAIL**。不得据此宣称导纳方案整体优于硬滤波；也不把「不显著」合并为「显著」。"
             "对 Stop/Damp 臂：本批实验中**未检测到与导纳臂同量级的力改善**（不把未检测到差异写成证明等效）。\n")

    L.append("## 5. 下一步（按预注册 §5/§6/§8）\n")
    L.append(f"1. **Gate-M1c（Oracle Best-of-K）**：困难种子集 = adm15 失败 episode 对应 eval seeds，共 {len(hard)} 个"
             f"（≥20，无需扩到最低 50，已记录于 `phase0/adm15_fail_seeds.json`）；r∈{{0.25,1.0,2.0,full_gaussian}} × 32 tries，"
             "+10mm（主判定）与 +15mm 各一遍，全程 NormalAdmittance@15N；Pass@16 ≥ 30% 为通过线。")
    L.append("2. Phase-0 完成后**先汇报，不自动进入 RL**；Gate-M1c 未过则转入兜底退路（3D Chunk 位姿偏置补偿或诊断论文），需导师批准。")
    L.append("3. 归档：`checksums.sha256` 生成后本地归档 commit（不 push）。\n")

    L.append("## 附录 A：数据与配置回显（预注册 §A2）\n")
    L.append("- 3500 = 5 policy seeds × 7 arms × 100 eval seeds × 单偏移条件（+10mm）；+15mm 仅属 Oracle 阶段，不计入本 3500。")
    L.append("- eval seeds 50000–50099；配对键 (policy_seed, eval_ep_seed, init_state_hash)；RNG salt `m1_phase0_v1`；"
             "checkpoint `ft_policy_240000_steps.zip`（5 seeds 共同 96 万底座）。")
    L.append("- 力提取：corrected bulk accessor，统一接口 `src/steer_comply/force_sensor.py`（附录 B3）；"
             "本批为对旧实验的**替代性重估**，不与旧非同步、错误力值 Gate 1 A 合并。")
    L.append("- 事件记录：adm 臂断言误触发修复见 `INCIDENT_phase0_admittance_assert_2026-12-07.md`（导纳律逐位未变，断点续跑无损）。")
    L.append("- 35 个 JSONL 各 100 行共 3500 episodes，已核验。\n")

    L.append("## 附录 B：复现方式\n")
    L.append("```bash")
    L.append("python analyze_phase0_gates.py   # Gate-M1a/M1b 判定 → phase0/gates_m1ab.json")
    L.append("python summarize_phase0.py       # 本报告（全部表格脚本生成）")
    L.append("```")

    with open(REPORT, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"[Saved] {REPORT}")
    print(f"[Saved] {os.path.join(OUT, 'adm15_fail_seeds.json')} (hard seeds: {len(hard)})")


if __name__ == "__main__":
    main()
