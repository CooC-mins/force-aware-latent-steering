#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analyze_oracle_m1c.py — Gate-M1c Oracle 结果分析（Pass@K + 冻结判定 + 报告生成）。

输入：m1_gate_2026-12-07/oracle/tries_{offset}_{radius}.jsonl（逐 try 记录）
输出：m1_gate_2026-12-07/oracle/gate_m1c.json + m1_gate_2026-12-07/m1c_summary.md

冻结判定（oracle_run_header.json，数据产生前固定）：
  逐种子恢复率（前 16 tries 内 ≥1 成功即恢复）在 r=2.0 与 full_gaussian 两个放开半径上
  均 ≥30% → Gate-M1c PASS；主判定 +10mm，+15mm 单列报告。

解释边界（写入报告，遵照 PI 2026-12-08 裁决）：
  - 高 Pass@K：只说明在这 141 个 adm15 失败种子、当前候选族和 K 预算下 Oracle 能找到
    满足条件的候选；不证明在线 steering 能学会，也不证明总体成功率会提高。
  - 低 Pass@K：只说明本次候选预算下没有找到；不证明动作支撑集不可达，也不证明底层
    导纳方向无效。
  - 这是困难失败种子上的条件诊断，不能外推为全部 3500 局或全部任务状态的 Oracle 水平。
"""
import json, os, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.join(BASE, "m1_gate_2026-12-07", "oracle")
REPORT = os.path.join(BASE, "m1_gate_2026-12-07", "m1c_summary.md")
OFFSETS = ["10mm", "15mm"]
RADII = ["0.25", "1.0", "2.0", "full_gaussian"]
KS = [1, 4, 8, 16, 32]
GATE_RADII = ["2.0", "full_gaussian"]   # 放开半径 r≥1.5
BOOT_B = 2000
RNG_SEED = 20261208
GATE_K = 16
GATE_THRESH = 0.30


def fname(offset, radius):
    return os.path.join(ORACLE, f"tries_{offset}_{radius.replace('.', 'p')}.jsonl")


def load_tries():
    data = {}
    for o in OFFSETS:
        data[o] = {}
        for r in RADII:
            fp = fname(o, r)
            recs = []
            if os.path.exists(fp):
                with open(fp) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            recs.append(json.loads(line))
            # 同一 (ps,es,try_idx) 只保留第一条（resume 去重）
            seen, uniq = set(), []
            for d in recs:
                k = (d["policy_seed"], d["ep_seed"], d["try_idx"])
                if k not in seen:
                    seen.add(k)
                    uniq.append(d)
            data[o][r] = uniq
    return data


def pass_at_k(data, offset, radius):
    """返回 {(ps,es): {K: pass@K}}, 及成功 try 的指标列表。"""
    tries = {}
    for d in data[offset][radius]:
        key = (d["policy_seed"], d["ep_seed"])
        tries.setdefault(key, []).append(d)
    out = {}
    succ_metrics = []
    for key, lst in tries.items():
        lst.sort(key=lambda x: x["try_idx"])
        flags = [bool(x["success"]) for x in lst][:max(KS)]
        pk = {K: float(np.mean(flags[:K])) if len(flags) >= K else None for K in KS}
        out[key] = pk
        for x in lst:
            if x["success"]:
                succ_metrics.append({"key": key, "try_idx": x["try_idx"],
                                     "oe_fti": x["oe_fti"], "oe_ms_peak": x["oe_ms_peak"]})
    return out, succ_metrics


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    data = load_tries()
    result = {"n_tries_loaded": {o: {r: len(data[o][r]) for r in RADII} for o in OFFSETS}}
    tables = {}
    for o in OFFSETS:
        tables[o] = {}
        for r in RADII:
            pk_map, succ_m = pass_at_k(data, o, r)
            n_seeds = len(pk_map)
            mean_pk = {}
            rec = {}
            for K in KS:
                vals = [v[K] for v in pk_map.values() if v[K] is not None]
                mean_pk[K] = float(np.mean(vals)) if vals else None
                # AMENDMENT 2026-12-09: 修复恢复率公式——np.mean([1,...]) 恒为 1，
                # 应为「恢复种子数/n_seeds」（len 而非 mean）。原始数据未动，主 Gate/候选顺序/恢复定义未动。
                rec[K] = (float(len([1 for v in pk_map.values()
                                     if v[K] is not None and v[K] > 0]) / n_seeds)
                          if n_seeds else None)
            # 逐 policy_seed 描述性分解（恢复率@16）
            per_ps = {}
            for ps in [1, 2, 3, 4, 5]:
                ks = [v[GATE_K] for k2, v in pk_map.items() if k2[0] == ps and v[GATE_K] is not None]
                n_ps = len([k2 for k2 in pk_map if k2[0] == ps])
                per_ps[ps] = {"n_seeds": n_ps,
                              "recovery16": float(len([1 for x in ks if x > 0]) / n_ps) if n_ps else None}
            # 恢复率@16 的 seed 聚类 bootstrap CI（统计单元=困难种子，B=2000）
            rng = np.random.default_rng(RNG_SEED)
            rec_flags = np.array([1.0 if (v[GATE_K] is not None and v[GATE_K] > 0) else 0.0
                                  for v in pk_map.values()])
            boot = None
            if n_seeds > 0:
                means = np.empty(BOOT_B)
                for i in range(BOOT_B):
                    idx = rng.integers(0, n_seeds, n_seeds)
                    means[i] = rec_flags[idx].mean()
                boot = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
            tables[o][r] = {
                "n_seeds": n_seeds,
                "n_tries": len(data[o][r]),
                "mean_pass_at_k": mean_pk,
                "recovery_rate": rec,     # 逐种子：≥1 成功在前 K tries 的比例
                "recovery16_boot_ci": boot,
                "recovery16_by_policy_seed": per_ps,
                "succ_oe_fti_mean": float(np.mean([m["oe_fti"] for m in succ_m])) if succ_m else None,
                "succ_oe_ms_peak_mean": float(np.mean([m["oe_ms_peak"] for m in succ_m])) if succ_m else None,
                "n_succ_tries": len(succ_m),
            }
    # Gate-M1c（主判定 +10mm）
    g10 = {r: tables["10mm"][r]["recovery_rate"][GATE_K] for r in GATE_RADII}
    conds = {r: bool(v is not None and v >= GATE_THRESH) for r, v in g10.items()}
    gate_pass = bool(all(conds.values()) and all(v is not None for v in g10.values()))
    result["gate_m1c"] = {
        "rule_frozen": f"逐种子恢复率（前 {GATE_K} tries ≥1 成功）在 r=2.0 与 full_gaussian 均 ≥{GATE_THRESH:.0%} → PASS；主判定 +10mm",
        "main_offset": "10mm",
        "recovery_at_16_10mm": g10,
        "conditions": conds,
        "pass": gate_pass,
        "tables": tables,
    }
    fp = os.path.join(ORACLE, "gate_m1c.json")
    with open(fp, "w") as f:
        json.dump(result, f, indent=2)

    # ---- Markdown 报告 ----
    L = []
    L.append("# Gate-M1c Oracle（Best-of-K）结果报告\n")
    L.append("> 生成：`analyze_oracle_m1c.py`（脚本生成，未手工填数）。数据：`oracle/tries_{offset}_{radius}.jsonl`。"
             "困难种子集 141 个（Phase-0 adm15 失败种子，`phase0/adm15_fail_seeds.json`）。"
             "候选族：w=r·u 固定范数半径（r∈{0.25,1.0,2.0}）+ full_gaussian=N(0,I)；"
             "每种子每半径 32 tries；全程 NormalAdmittance@15N；底座 BC DP 直接注入 w（无 SAC actor）。\n")
    L.append(f"## 0. Gate-M1c 判定\n")
    L.append(f"- 冻结规则（数据产生前固定）：逐种子恢复率（前 {GATE_K} tries ≥1 成功即恢复）在 "
             f"r=2.0 与 full_gaussian 两个放开半径上均 ≥{GATE_THRESH:.0%} → PASS；主判定 +10mm，+15mm 单列。")
    for r in GATE_RADII:
        ci = tables["10mm"][r]["recovery16_boot_ci"]
        L.append(f"- +10mm r={r}：恢复率 = {fmt(g10[r]) if g10[r] is not None else '—'}"
                 f"，seed 聚类 bootstrap 95% CI [{fmt(ci[0])}, {fmt(ci[1])}]"
                 f"（{'≥30% 满足' if conds[r] else '<30% 不满足'}；CI 仅描述不确定性，**不用于改判 Gate**）。")
    L.append(f"- **Gate-M1c：{'PASS' if gate_pass else 'FAIL'}**（+15mm 结果见 §2，仅单列报告，不参与主判定）。\n")
    L.append("### 解释边界（遵照裁决，不可逾越）\n")
    L.append("- 高 Pass@K：只说明在这 141 个 adm15 失败种子、当前候选族和 K 预算下，Oracle 能找到满足条件的候选；"
             "**不证明在线 steering 能学会，也不证明总体成功率会提高**。")
    L.append("- 低 Pass@K：只说明本次候选预算下没有找到；**不证明动作支撑集不可达，也不证明底层导纳方向无效**。")
    L.append("- 这是困难失败种子上的**条件诊断**，不能外推为全部 3500 局或全部任务状态的 Oracle 水平。")
    L.append("- 「恢复」定义为至少一次任务成功（native is_success），只说明**任务成功可达性**；"
             "表中同时报告恢复样本的 oe_fti / oe_ms_peak，但**没有单独力安全判据支持时，不得写成「力安全成功可达」"
             "或「Oracle 已证明安全转向可学」**。")
    L.append("- 恢复率的统计单元是**困难种子**（同一 seed 下的 tries 不作独立样本）；"
             "CI 采用逐 seed 聚类 bootstrap（B=2000，rng=20261208），并保留逐 policy seed 描述性分解（§1/§2 表下方）。")
    L.append("- 按裁决：M1c 无论结果如何都**不自动重新放行 M2**；M2 保持冻结。\n")
    for o in OFFSETS:
        L.append(f"## {'1' if o=='10mm' else '2'}. +{o[0:2]}mm 条件结果{ '（主判定）' if o=='10mm' else '（单列报告）'}\n")
        L.append("| 半径 | seeds | tries | 恢复率@1 | 恢复率@4 | 恢复率@8 | 恢复率@16 | 恢复率@32 | 平均Pass@16 | 成功 tries | 成功样本 oe_fti | 成功样本 oe_ms_peak |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in RADII:
            t = tables[o][r]
            rr = t["recovery_rate"]
            L.append(f"| {r} | {t['n_seeds']} | {t['n_tries']} | {fmt(rr[1])} | {fmt(rr[4])} | {fmt(rr[8])} | "
                     f"{fmt(rr[16])} | {fmt(rr[32])} | {fmt(t['mean_pass_at_k'][16])} | {t['n_succ_tries']} | "
                     f"{fmt(t['succ_oe_fti_mean'])} | {fmt(t['succ_oe_ms_peak_mean'])} |")
        L.append("")
        L.append(f"+{o[0:2]}mm 逐 policy seed 恢复率@16（描述性分解）：")
        L.append("| policy_seed | r=0.25 | r=1.0 | r=2.0 | full_gaussian |")
        L.append("|---|---|---|---|---|")
        for ps in [1, 2, 3, 4, 5]:
            row = []
            for r in RADII:
                t = tables[o][r]["recovery16_by_policy_seed"][ps]
                row.append(f"{fmt(t['recovery16'])} (n={t['n_seeds']})")
            L.append(f"| s{ps} | " + " | ".join(row) + " |")
        L.append("")
    L.append("## 3. 附注\n")
    L.append("- 逐种子逐候选明细保存于 `oracle/tries_*.jsonl`（含 try_seed，可逐位复现）；判定 JSON 为 `oracle/gate_m1c.json`。")
    L.append("- 完整数量：141 seeds × 4 半径 × 32 tries × 2 offsets = 36,096 tries；断点续跑按 (policy_seed, ep_seed, try_idx) 去重。")
    L.append("- 对照说明（预注册 §6）：本阶段走底座 BC DP 高斯基底直接注入，SAC actor 起点噪声（±1.5 截断、饱和）未参与采样；"
             "两类噪声分布差异留档于 oracle_run_header.json，供 M2 决策参考（M2 当前冻结）。")
    L.append("\n## 复现方式\n")
    L.append("```bash")
    L.append("/data/miniconda/envs/dsrl/bin/python run_oracle_m1c.py --offset <10mm|15mm> --radius <r>  # 8 lanes")
    L.append("/data/miniconda/envs/dsrl/bin/python analyze_oracle_m1c.py")
    L.append("```")
    with open(REPORT, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"[Saved] {fp}")
    print(f"[Saved] {REPORT}")
    print(f"Gate-M1c: {'PASS' if gate_pass else 'FAIL'} (recovery@16 +10mm: {g10})")


if __name__ == "__main__":
    main()
