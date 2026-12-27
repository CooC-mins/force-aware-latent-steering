#!/usr/bin/env python3
"""Recoverability-Gate Handoff 可行性统计（纯离线读冻结 JSONL，输出两级预注册判据与是否入选 dev 候选）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from recgate_core import (REC_SEED0, REC_N, REC_BLOCK, VARIANTS, K, LO_Q, HI_Q,
                          GATE_PARAMS_SHA16, assert_rec_seed, compute_flags,
                          assemble_counterfactual, feas_gate_flags)

B = 10000
BOOT_SEED = 20261226

WORDING = dict(
    has_full_candidate="至少一个 Recoverability-Gate Handoff 执行器变体在全新未用纯训练段种子（760702–760851）上同时达到预注册的 G1 基础项（succ≥baseline+0.02、easy≥0.92）/G2（hard≥0.25）成功率预演门与 G3（FTI 与全程 MS_peak 配对 Bonf 97.5% CI 上界<0）力安全预演门。这仅是申请进入 dev 单次确认的入场券，不构成 dev 或封箱结论；仍须用户单独批准并另写 dev 预注册（含完整全程 adm15 臂）后才可跑 dev 79500–79599。",
    only_succ_feas="至少一个候选在成功率预演门（G2 hard≥0.25、easy≥0.92、总体≥baseline+0.02）上通过，但 G3 力指标（FTI 或全程 MS_peak 的 Bonf 97.5% CI 上界<0）未过：按预注册纪律不授予 dev 候选资格，如实向用户报告成功率正信号与力指标缺口供决策（如需调整 G3 考核口径必须另行书面报批，不得自动改门）。",
    none_pass="两个 Recoverability-Gate Handoff 候选变体均未通过成功率预演门：说明从可恢复性导向门控（p_fail<=t）切入仍不足以在 K=20 事后接管上同时达成 hard 恢复与 easy 保留/净增益，如实封存负结果，不触碰 dev/sealed。",
)


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - s) / d, 4), round((c + s) / d, 4)]


def boot_ci(arr, idx, qlo, qhi):
    a = np.asarray(arr, dtype=np.float64)
    m = a[idx].mean(axis=1)
    return [round(float(np.percentile(m, qlo)), 4), round(float(np.percentile(m, qhi)), 4)]


def main():
    if "--self-test" in sys.argv:
        assert feas_gate_flags(0.3, 0.95, 0.76, 0.72, [-5, -1], [-1, -0.1]) == (True, True)
        assert feas_gate_flags(0.3, 0.95, 0.76, 0.72, [-5, 0.0], [-1, -0.1]) == (True, False)
        assert compute_flags(0.5, 0.5, 0.6) == (True, True)
        assert compute_flags(0.55, 0.5, 0.6) == (False, True)
        assert compute_flags(None, 0.5, 0.6) == (False, False)
        b = dict(success=True, oe_fti=10.0, oe_ms_peak=5.0)
        br = dict(success=False, pre_fti=4.0, pre_ms=3.0, branch_fti=6.0, branch_ms=8.0)
        assert assemble_counterfactual(b, False, None, 20) == b
        assert assemble_counterfactual(b, True, br, 20) == dict(success=False, oe_fti=10.0, oe_ms_peak=8.0)
        print("RECGATE ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(os.path.join(HERE, "recgate_branches.jsonl"))]
    meta = json.load(open(os.path.join(HERE, "recgate_meta.json")))
    assert len(rows) == REC_N and sorted(r["ep_seed"] for r in rows) == list(range(REC_SEED0, REC_SEED0 + REC_N))
    assert all(r["block"] == REC_BLOCK for r in rows)
    for s in (r["ep_seed"] for r in rows):
        assert_rec_seed(s)
    prereg_ok = abs(os.path.getmtime(os.path.join(HERE, "PREREG_RECGATE_FEAS.md")) - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_ok, "PREREG_RECGATE_FEAS.md modified!"

    gate_path = os.path.join(HERE, "gate_thresholds.json")
    gate_obj = json.load(open(gate_path))
    t_cbf, t_adm = float(gate_obj["thresholds"]["t_cbf"]), float(gate_obj["thresholds"]["t_adm"])
    assert meta["gate_params_sha256_16"] == GATE_PARAMS_SHA16 == sha16(gate_path)
    assert abs(meta["t_cbf"] - t_cbf) < 1e-12 and abs(meta["t_adm"] - t_adm) < 1e-12
    assert meta["script_sha256_16"] == sha16(os.path.join(HERE, "eval_recgate.py"))
    assert meta["core_sha256_16"] == sha16(os.path.join(HERE, "recgate_core.py"))
    assert meta["analyze_sha256_16"] == sha16(os.path.abspath(__file__))

    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))

    b_succ = np.array([1.0 if r["base"]["success"] else 0.0 for r in rows])
    b_fti = np.array([float(r["base"]["oe_fti"]) for r in rows])
    b_ms = np.array([float(r["base"]["oe_ms_peak"]) for r in rows])
    easy = b_succ == 1.0
    hard = ~easy
    n_easy, n_hard = int(easy.sum()), int(hard.sum())
    base_rate = float(b_succ.mean())

    def summarize_cf(key, bonf=False):
        s = np.array([1.0 if r[key]["success"] else 0.0 for r in rows])
        ft = np.array([float(r[key]["oe_fti"]) for r in rows])
        ms = np.array([float(r[key]["oe_ms_peak"]) for r in rows])
        d = dict(succ_total=round(float(s.mean()), 4),
                 hard_rec=round(float(s[hard].mean()), 4) if n_hard else None,
                 easy_ret=round(float(s[easy].mean()), 4) if n_easy else None,
                 d_fti=[round(float((ft - b_fti).mean()), 4)] + boot_ci(ft - b_fti, idx, 2.5, 97.5),
                 d_ms=[round(float((ms - b_ms).mean()), 4)] + boot_ci(ms - b_ms, idx, 2.5, 97.5))
        return d

    base_summary = dict(
        succ_total=round(base_rate, 4), n_easy=n_easy, n_hard=n_hard,
        n_branch_executed=int(sum(bool(r["branch_executed"]) for r in rows)),
        descriptive_U_CBF_unconditional_handoff=summarize_cf("cf_U_CBF"),
        descriptive_U_ADM_K_unconditional_adm15_from_K=summarize_cf("cf_U_ADM_K"),
    )
    adm_ref_succ = base_summary["descriptive_U_ADM_K_unconditional_adm15_from_K"]["succ_total"]

    var_out = {}
    for v in VARIANTS:
        flag = np.array([bool(r[f"flagged_{v}"]) for r in rows])
        # 交叉核验 eval 写出的 flag 与冻结阈值重算完全一致（正式数据 p_fail 无 force 覆盖）
        assert all(r["gate_p_fail"] == r["p_fail"] for r in rows), "force_pfail override found in formal data!"
        recomputed = np.array([compute_flags(r["p_fail"], t_cbf, t_adm)[0 if v == "R_CBF" else 1]
                              if r["branch_executed"] else False for r in rows])
        assert np.array_equal(flag, recomputed), f"flag mismatch in {v}"

        h_succ = np.array([1.0 if r[f"handoff_{v}"]["success"] else 0.0 for r in rows])
        h_fti = np.array([float(r[f"handoff_{v}"]["oe_fti"]) for r in rows])
        h_ms = np.array([float(r[f"handoff_{v}"]["oe_ms_peak"]) for r in rows])

        fl_hard_n = int((flag & hard).sum())
        hard_rec = float(h_succ[hard].mean()) if n_hard else 0.0
        easy_ret = float(h_succ[easy].mean()) if n_easy else 0.0
        succ_tot = float(h_succ.mean())
        mhc = float(h_succ[flag & hard].mean()) if fl_hard_n else 0.0
        dfti_pt = float((h_fti - b_fti).mean())
        dms_pt = float((h_ms - b_ms).mean())
        dfti_bonf = [round(dfti_pt, 4)] + boot_ci(h_fti - b_fti, idx, LO_Q, HI_Q)
        dms_bonf = [round(dms_pt, 4)] + boot_ci(h_ms - b_ms, idx, LO_Q, HI_Q)
        dfti_95 = [round(dfti_pt, 4)] + boot_ci(h_fti - b_fti, idx, 2.5, 97.5)
        dms_95 = [round(dms_pt, 4)] + boot_ci(h_ms - b_ms, idx, 2.5, 97.5)
        dsucc_ci = boot_ci(h_succ - b_succ, idx, 2.5, 97.5)

        pass_g12, pass_full = feas_gate_flags(hard_rec, easy_ret, succ_tot, base_rate,
                                              dfti_bonf[1:], dms_bonf[1:])
        # 纯描述 post-K FTI 差（仅标记局替换 K 后 FTI，未标记为 0）
        suffix = "CBF" if v == "R_CBF" else "CBF_ADM"
        d_postk_fti = np.zeros(n, dtype=float)
        raw_hard_conv = []
        for i, r in enumerate(rows):
            if r[f"branch_{suffix}_raw"] is not None:
                if not r["base"]["success"]:
                    raw_hard_conv.append(bool(r[f"branch_{suffix}_raw"]["success"]))
                if flag[i]:
                    base_post_fti = r["base"]["oe_fti"] - r[f"branch_{suffix}_raw"]["pre_fti"]
                    d_postk_fti[i] = r[f"branch_{suffix}_raw"]["branch_fti"] - base_post_fti

        var_out[v] = dict(
            t_gate=t_cbf if v == "R_CBF" else t_adm,
            pass_succ_feas=pass_g12, pass_full_feas=pass_full,
            flagged_n=int(flag.sum()), n_flag_hard=fl_hard_n, n_flag_easy=int((flag & easy).sum()),
            hard_flag_recall=round(fl_hard_n / n_hard, 4) if n_hard else None,
            easy_fpr=round(int((flag & easy).sum()) / n_easy, 4) if n_easy else None,
            succ_total=round(succ_tot, 4), succ_minus_base_pt=round(succ_tot - base_rate, 4), d_succ_ci95=dsucc_ci,
            hard_rec_e2e=round(hard_rec, 4), hard_wilson95=wilson(int(round(hard_rec * n_hard)), n_hard),
            easy_ret=round(easy_ret, 4), easy_wilson95=wilson(int(round(easy_ret * n_easy)), n_easy),
            marked_hard_conv=round(mhc, 4) if fl_hard_n else 0.0, n_marked_hard=fl_hard_n,
            d_fti_bonf975=dfti_bonf, d_ms_bonf975=dms_bonf, d_fti_95=dfti_95, d_ms_95=dms_95,
            descriptive_d_postK_fti_95=[round(float(d_postk_fti.mean()), 4)] + boot_ci(d_postk_fti, idx, 2.5, 97.5),
            descriptive_raw_branch_hard_rec_all_hard=round(float(np.mean(raw_hard_conv)), 4) if raw_hard_conv else None,
            pass_g1_adm_fromK_ref_plus05_supplementary=bool(succ_tot >= adm_ref_succ + 0.05 - 1e-12),
            adm_ref_minus_succ_diff_note=f"succ - CF_U_ADM_K = {round(succ_tot - adm_ref_succ, 4):+.4f}（参照为 K 后 adm15，非 t=0 全程 adm15）",
        )

    full_ok = [v for v in VARIANTS if var_out[v]["pass_full_feas"]]
    succ_only = [v for v in VARIANTS if var_out[v]["pass_succ_feas"] and not var_out[v]["pass_full_feas"]]
    selected = None
    if full_ok:
        selected = max(full_ok, key=lambda v: (var_out[v]["hard_rec_e2e"], var_out[v]["easy_ret"]))
    w_key = "has_full_candidate" if selected is not None else ("only_succ_feas" if succ_only else "none_pass")

    analysis = dict(
        created=time.strftime("%F %T"),
        study_type="pre_registered_pure_training_feasibility_branch_study_for_recoverability_gated_handoff",
        seed_segment=f"{REC_SEED0}-{REC_SEED0 + REC_N - 1} (fresh pure training segment; disjoint from gate_clf train 760000-760499, pilot1 760500-760619, snapshot bank; offset +0.01)",
        dev_exposure_count="0 new dev simulations",
        determinism_mode="same_proc_cublas_locked_shared_base_dp",
        code_and_ckpt_sha256_16=dict(run=meta["script_sha256_16"], core=meta["core_sha256_16"],
                                    analyze=meta["analyze_sha256_16"], gate_params=meta["gate_params_sha256_16"],
                                    gate_clf=meta["gate_clf_sha256_16"], base_dp_ckpt=meta["base_dp_ckpt_sha256"][:16]),
        metric_scope=dict(
            g12_gate="point: hard_rec_e2e>=0.25 & easy_ret>=0.92 & succ_total>=baseline+0.02; supplementary flag vs CF_U_ADM_K (adm15 from K only, NOT full-episode adm15 from t=0)",
            g3_feas="d_fti and d_ms_peak paired mean Bonferroni M=2 97.5% CI upper<0 (ordinary 95% CI also reported); oe_ms_peak for flagged = max(pre_ms, branch_ms) includes pre-K max (unflagged diff=0)",
            counterfactual_exactness="unflagged handoff uses baseline metrics verbatim (I=0); flagged uses pre-FTI/peak + branch with shared branch_seed per seed so online handoff re-seeding at K matches branch",
            t_grid_freeze=f"R_CBF uses p_fail<={t_cbf}; R_CBF_ADM uses p_fail<={t_adm}; fixed from prior pure-training pilot before fresh seeds",
        ),
        falsification_rule=dict(pass_full_candidates=full_ok, pass_succ_only_candidates=succ_only,
                                selected_for_dev_candidate=selected, auto_run_dev=False,
                                requires_user_approval_for_dev=True, wording=WORDING[w_key]),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], prereg_unmodified=bool(prereg_ok),
        B=B, boot_seed=BOOT_SEED, baseline=base_summary, variants=var_out,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(os.path.join(HERE, "recgate_feas_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# Recoverability-Gate Handoff（可恢复性门控潜交接）纯训练段可行性正式报告（{analysis['created']}）", "",
          "## 0. 预注册与协议核验", "",
          f"- PREREG 未改动：`{analysis['prereg_unmodified']}`；`seed_segment`：`{analysis['seed_segment']}`",
          f"- 共享同一个冻结底座扩散策略对象：`base_dp_sha16={meta['base_dp_ckpt_sha256'][:16]}`；`determinism_mode`：`{analysis['determinism_mode']}`",
          f"- `dev_exposure_count`：`{analysis['dev_exposure_count']}`；sealed 未触碰；代码与门参 sha 核验全部一致。",
          f"- baseline：`succ={base_summary['succ_total']:.4f}`（easy={n_easy}，hard={n_hard}，到 K 未成功={base_summary['n_branch_executed']}）。",
          f"- 预注册描述对照（不占主检验族 M）：`U_CBF`（到 K 未成功者全部切 CBF actor）`{base_summary['descriptive_U_CBF_unconditional_handoff']}`；"
          f"`U_ADM_K`（到 K 未成功者全部 baseline actor+adm15）`{base_summary['descriptive_U_ADM_K_unconditional_adm15_from_K']}`", "",
          "## 1. 两个候选的门控反事实组装结果（门阈值在采集本段前已冻结）", "",
          "| 变体 | 门规则 | 标记数(hard/easy) | Gated succ_total | G2 hard_rec (≥0.25) | easy 保留 (≥0.92) | 标记 hard 转化 | d_FTI [Bonf97.5 CI] | d_MS_peak [Bonf97.5 CI] | pass_succ | pass_full |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        m = var_out[v]
        md.append(f"| `{v}` | p_fail≤{m['t_gate']} | {m['flagged_n']} ({m['n_flag_hard']}/{m['n_flag_easy']}) | "
                  f"{m['succ_total']:.3f} ({m['succ_minus_base_pt']:+.3f}) | {m['hard_rec_e2e']:.4f} | {m['easy_ret']:.4f} | "
                  f"{m['marked_hard_conv']:.4f} | {m['d_fti_bonf975']} | {m['d_ms_bonf975']} | {m['pass_succ_feas']} | **{m['pass_full_feas']}** |")
    md += ["", "## 2. 补充与描述性指标（不作主门放宽依据）", ""]
    for v in VARIANTS:
        m = var_out[v]
        md.append(f"- `{v}`：post-K FTI 差 95%CI `{m['descriptive_d_postK_fti_95']}`；无门控该分支在全部 hard 上的 raw 恢复率 "
                  f"`{m['descriptive_raw_branch_hard_rec_all_hard']}`；对 `CF_U_ADM_K`（{adm_ref_succ:.4f}）的参考项 "
                  f"`pass_g1_adm_fromK_ref_plus05_supplementary={m['pass_g1_adm_fromK_ref_plus05_supplementary']}`（{m['adm_ref_minus_succ_diff_note']}）。")
    md += ["", "## 3. 预注册推进裁决", "",
           f"- `pass_full_feas` 候选：`{full_ok}`；仅成功率预演过：`{succ_only}`",
           f"- **`selected_for_dev_candidate` = `{selected}`**（`auto_run_dev=False`，sealed 严禁触碰；进 dev 须用户单独批准并另写 dev 预注册）", "",
           f"> {WORDING[w_key]}", "",
           "注：本试验 G3 的 `oe_ms_peak` 为全程峰值（标记局含 pre-K 最大峰值）；普通 95% CI 与 post-K 描述指标见 `recgate_feas_analysis.json`。"]
    open(os.path.join(HERE, "RECGATE_FEAS_REPORT.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(selected=selected, full_ok=full_ok, succ_only=succ_only), indent=2, ensure_ascii=False), flush=True)
    for v in VARIANTS:
        print(v, json.dumps(var_out[v], ensure_ascii=False), flush=True)
    print("RECGATE_FEAS_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
