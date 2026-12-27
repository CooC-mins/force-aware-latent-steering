#!/usr/bin/env python3
"""正式 pilot 完成后的纯 CPU 事后诊断（exploratory，零新仿真，不作预注册确证）。

对已完成 120 行 `feas_branches.jsonl` 解释 `none_pass` 根因：检验分类器 `p_fail`
与 CBF actor 从 K=20 快照接管恢复率的关系，并做纯描述性门控阈值扫描。
任何后续门/阈值都须在新纯训练段预注册验证，严禁据此直接碰 dev。
"""
import json
import os
import numpy as np
from handoff_core import assemble_counterfactual

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "handoff_posthoc_diagnosis.json")
OUT_MD = os.path.join(HERE, "POSTHOC_DIAGNOSIS.md")


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "feas_branches.jsonl"))]
    assert len(rows) == 120, f"expected 120 completed rows, got {len(rows)}"
    assert all(760500 <= r["ep_seed"] <= 760619 for r in rows)
    hard_mask = np.array([not r["base"]["success"] for r in rows])
    easy_mask = ~hard_mask
    b_succ = np.array([r["base"]["success"] for r in rows], float)
    pfail = np.array([r["p_fail"] for r in rows], float)
    branch_exec = np.array([r["branch_executed"] for r in rows], bool)
    n_branch = int(branch_exec.sum())

    out = dict(
        study_type="posthoc_cpu_only_exploratory_diagnosis_of_completed_feas_pilot",
        source_data="feas_branches.jsonl (120/120 completed pre-registered rows)",
        new_simulations=0, dev_exposure_count="0 new dev simulations",
        sealed_exposure_count="0 sealed simulations", not_confirmatory=True,
        n_rows=len(rows), n_branch_executed=n_branch,
        n_hard=int(hard_mask.sum()), n_easy=int(easy_mask.sum()),
        baseline_succ_rate=round(float(b_succ.mean()), 4),
        p_fail_vs_raw_branch_spearman_on_hard={}, hard_by_pfail_bin={},
        easy_by_pfail_bin={}, tau_sweep_exploratory={}, tau0_policy={},
    )

    for v in ("H_CBF", "H_CBF_ADM"):
        raw_s = np.array([
            (r[f"branch_{v}_raw"]["success"] if r[f"branch_{v}_raw"] is not None else r["base"]["success"])
            for r in rows
        ], bool)
        out["p_fail_vs_raw_branch_spearman_on_hard"][v] = round(spearman(pfail[hard_mask], raw_s[hard_mask]), 4)

        for lo, hi in [(0.0, 0.3), (0.3, 0.7), (0.7, 1.01)]:
            key = f"[{lo},{hi})"
            for name, gm, dst in (("hard", hard_mask, out["hard_by_pfail_bin"]),
                                  ("easy", easy_mask, out["easy_by_pfail_bin"])):
                m = gm & (pfail >= lo) & (pfail < hi)
                dst.setdefault(key, {})[v] = dict(
                    n=int(m.sum()), base_succ=round(float(b_succ[m].mean()), 4) if m.sum() else None,
                    raw_branch_succ=round(float(raw_s[m].mean()), 4) if m.sum() else None,
                    raw_branch_succ_n=int(raw_s[m].sum()),
                )

        sweep = []
        for k in range(0, 21):
            tau = round(k * 0.05, 2)
            flag = (pfail >= tau) & branch_exec
            cf_succ = np.where(flag, raw_s, b_succ)
            hr, er, st = float(cf_succ[hard_mask].mean()), float(cf_succ[easy_mask].mean()), float(cf_succ.mean())
            sweep.append(dict(
                tau=tau, flag_n=int(flag.sum()), flag_hard_n=int((flag & hard_mask).sum()),
                flag_easy_n=int((flag & easy_mask).sum()), succ_total=round(st, 4),
                hard_rec_e2e=round(hr, 4), easy_ret=round(er, 4),
                pt_g1g2_items_met=bool(hr >= 0.25 and er >= 0.92 and st >= float(b_succ.mean()) + 0.02 - 1e-12),
            ))
        out["tau_sweep_exploratory"][v] = sweep

        # tau=0：所有到 K 未成功者一律切 CBF actor（branch_executed=False 的 K 前成功局恒等 baseline）
        cf_succ_t0 = np.where(branch_exec, raw_s, b_succ)
        asm0 = [assemble_counterfactual(r["base"], True, r[f"branch_{v}_raw"], 20) if r["branch_executed"]
                else dict(success=r["base"]["success"], oe_fti=r["base"]["oe_fti"], oe_ms_peak=r["base"]["oe_ms_peak"])
                for r in rows]
        h_fti_l = [a["oe_fti"] - r["base"]["oe_fti"] for a, r in zip(asm0, rows)]
        h_ms_l = [a["oe_ms_peak"] - r["base"]["oe_ms_peak"] for a, r in zip(asm0, rows)]
        rng = np.random.default_rng(20261226)
        idx = rng.integers(0, len(rows), size=(10000, len(rows)))
        df = np.asarray(h_fti_l)[idx].mean(axis=1)
        dm = np.asarray(h_ms_l)[idx].mean(axis=1)
        out["tau0_policy"][v] = dict(
            note="tau=0 即 K=20 未成功者全部交接给 CBF actor（无分类器门控）；纯事后描述，非预注册结论",
            succ_total=round(float(cf_succ_t0.mean()), 4),
            hard_rec_e2e=round(float(cf_succ_t0[hard_mask].mean()), 4),
            easy_ret=round(float(cf_succ_t0[easy_mask].mean()), 4),
            d_fti_pt=round(float(np.mean(h_fti_l)), 4),
            d_fti_95_ci=[round(float(np.quantile(df, 0.025)), 4), round(float(np.quantile(df, 0.975)), 4)],
            d_ms_pt=round(float(np.mean(h_ms_l)), 4),
            d_ms_95_ci=[round(float(np.quantile(dm, 0.025)), 4), round(float(np.quantile(dm, 0.975)), 4)],
        )

    json.dump(out, open(OUT_JSON, "w"), ensure_ascii=False, indent=2)

    md = [
        "# Handoff `none_pass` 事后根因诊断（纯 CPU 探索性，非预注册确证）", "",
        f"- 数据源：已完成的 120/120 正式 pilot 行（新仿真 **0**，dev/sealed 触碰 **0**）。",
        f"- `branch_executed=True` 行数：**{out['n_branch_executed']}/120**（即到 K=20 时仍未成功的行数）。",
        "- **严禁**把本页阈值扫描当作确证结果或据此直接进 dev；任何新门/阈值必须另立纯训练段预注册并换新种子。", "",
        "## 1. 核心发现：分类器 `p_fail` 与 CBF 接管恢复率呈负相关", "",
    ]
    for v in ("H_CBF", "H_CBF_ADM"):
        rho = out["p_fail_vs_raw_branch_spearman_on_hard"][v]
        b1 = out["hard_by_pfail_bin"]["[0.0,0.3)"][v]
        b2 = out["hard_by_pfail_bin"]["[0.3,0.7)"][v]
        b3 = out["hard_by_pfail_bin"]["[0.7,1.01)"][v]
        t0 = out["tau0_policy"][v]
        md.append(f"- `{v}`：hard 上 `p_fail` 与 raw branch 成败的 Spearman ρ = **{rho:.4f}**。")
        md.append(f"  - hard 分层 raw 转化：`[0,0.3)` = {b1['raw_branch_succ_n']}/{b1['n']}，"
                  f"`[0.3,0.7)` = {b2['raw_branch_succ_n']}/{b2['n']}，"
                  f"`[0.7,1.01)` = {b3['raw_branch_succ_n']}/{b3['n']}。")
        md.append(f"  - 事后 τ=0 全交接（描述）：succ_total={t0['succ_total']:.4f}、hard_rec_e2e={t0['hard_rec_e2e']:.4f}、"
                  f"easy_ret={t0['easy_ret']:.4f}；d_FTI={t0['d_fti_pt']:.2f} (95%CI {t0['d_fti_95_ci']})，"
                  f"d_MS={t0['d_ms_pt']:.3f} (95%CI {t0['d_ms_95_ci']})。")
    md += ["", "## 2. 含义", "",
           "1. 冻结 GateSearch 分类器预测的是“baseline 会不会失败”，而不是“CBF 潜 actor 接管能不能救活”。高 `p_fail` 的 hard 更接近深度卡死，CBF actor 同样难救；而中低 `p_fail` 的 hard 反而是 CBF 接管的甜区。",
           "2. 预注册的 `τ=0.7` 只放行标记 hard（其中 CBF 转化极低），同时把大量 CBF 本可救活的未标记 hard 锁死在 baseline 0% 恢复，这是 `hard_rec_e2e` 远低于 0.25 的直接原因。",
           "3. 合规出路（若继续做正向原型）：不碰 dev/sealed，不在 760500–760619 调参确证；可设计“CBF 接管收益预测器”（训练标签为 `CBF_branch_succ` 或相对 baseline 的条件优势，而非 baseline 失败标签），另起全新未用纯训练种子段做预注册验证，并重新评估 G3 峰值口径（须用户/导师拍板）。"]
    open(OUT_MD, "w").write("\n".join(md) + "\n")
    print("POSTHOC DIAGNOSIS DONE")
    for line in md:
        if "Spearman" in line or "分层" in line or "事后 τ=0" in line or "branch_executed=True" in line:
            print(line)


if __name__ == "__main__":
    main()
