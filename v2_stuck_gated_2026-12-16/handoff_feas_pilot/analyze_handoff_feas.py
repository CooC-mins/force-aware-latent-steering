#!/usr/bin/env python3
"""Gated Latent Handoff 可行性分支统计（纯离线读冻结 JSONL，输出两级预注册判据与是否入选 dev 候选）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from handoff_core import (FEAS_SEED0, FEAS_N, FEAS_BLOCK, VARIANTS, K, ACT, DT, M_CAND, LO_Q, HI_Q,
                          G1_BASE_GAIN, G1_EASY_MIN, G2_HARD_MIN, feas_gate_flags)

B = 10000
BOOT_SEED = 20261223

WORDING = dict(
    has_full_candidate="至少一个 Gated Latent Handoff 执行器变体在纯训练段留出种子（分类器与 CBF 权重均未见过）上同时达到预注册的 G1(基线+0.02 净收益与 easy≥0.92)/G2(hard≥0.25) 成功率预演门和 G3(FTI 与全程 MS_peak 配对 Bonf 97.5% CI 上界<0) 力安全预演门。这仅是进入 dev 单次确认的入场券，不构成 dev 或封箱结论；须用户单独批准并另写 dev 预注册后才跑 dev 79500–79599。",
    only_succ_feas="候选在成功率侧预演门（G2 hard≥0.25、easy≥0.92、总体≥baseline+0.02）上过了训练 pilot，但 G3 力指标（FTI 或 MS_peak 的 Bonf 97.5% CI）未过：说明门控交接带来了成功率正收益方向但力指标口径尚有缺口。按预注册纪律不自动进 dev，如实向用户报告该局部正向信号与力瓶颈供决策。",
    none_pass="两个 Gated Latent Handoff 执行器变体均未在训练留出种子上通过成功率预演门（hard 转化或 easy 保留或净增益未过线）：说明 CBF 训练好的潜 actor 在 baseline 已卡死的 chunk-20 状态上同样难以高效接管解卡（或交接损伤 easy），如实作为 CBF 事前重塑与事后接手的边界证据封存，不触碰 dev/sealed。",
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
        print("HANDOFF ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(f"{HERE}/feas_branches.jsonl")]
    meta = json.load(open(f"{HERE}/feas_meta.json"))
    assert len(rows) == FEAS_N and sorted(r["ep_seed"] for r in rows) == list(range(FEAS_SEED0, FEAS_SEED0 + FEAS_N))
    assert all(r["block"] == FEAS_BLOCK for r in rows)
    prereg_ok = abs(os.path.getmtime(os.path.join(HERE, "PREREG_HANDOFF_FEAS.md")) - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_ok, "PREREG_HANDOFF_FEAS modified!"

    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))

    b_succ = np.array([1.0 if r["base"]["success"] else 0.0 for r in rows])
    b_fti = np.array([float(r["base"]["oe_fti"]) for r in rows])
    b_ms = np.array([float(r["base"]["oe_ms_peak"]) for r in rows])
    flag = np.array([bool(r["flagged"]) for r in rows])
    easy = b_succ == 1.0
    hard = ~easy
    n_easy, n_hard = int(easy.sum()), int(hard.sum())
    fl_hard_n = int((flag & hard).sum())

    base_rate = float(b_succ.mean())
    base_summary = dict(succ_total=round(base_rate, 4), n_easy=n_easy, n_hard=n_hard,
                        flagged_n=int(flag.sum()), n_flag_hard=fl_hard_n, n_flag_easy=int((flag & easy).sum()),
                        hard_flag_recall=round(fl_hard_n / n_hard, 4) if n_hard else None,
                        easy_fpr=round(int((flag & easy).sum()) / n_easy, 4) if n_easy else None)

    var_out = {}
    for v in VARIANTS:
        h_succ = np.array([1.0 if r[f"handoff_{v}"]["success"] else 0.0 for r in rows])
        h_fti = np.array([float(r[f"handoff_{v}"]["oe_fti"]) for r in rows])
        h_ms = np.array([float(r[f"handoff_{v}"]["oe_ms_peak"]) for r in rows])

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
        # 未门控全交接分支自身诊断（纯描述）：直接看分支在 baseline hard 上的恢复
        raw_succ_h = np.array([bool(r[f"branch_{v}_raw"]["success"]) if r[f"branch_{v}_raw"] is not None else r["base"]["success"] for r in rows])
        raw_branch_conv_all_hard = round(float(raw_succ_h[hard].mean()), 4) if n_hard else None

        var_out[v] = dict(
            pass_succ_feas=pass_g12, pass_full_feas=pass_full,
            succ_total=round(succ_tot, 4), succ_minus_base_pt=round(succ_tot - base_rate, 4), d_succ_ci95=dsucc_ci,
            hard_rec_e2e=round(hard_rec, 4), hard_wilson95=wilson(int(round(hard_rec * n_hard)), n_hard),
            easy_ret=round(easy_ret, 4), easy_wilson95=wilson(int(round(easy_ret * n_easy)), n_easy),
            marked_hard_conv=round(mhc, 4), n_marked_hard=fl_hard_n,
            d_fti_bonf975=dfti_bonf, d_ms_bonf975=dms_bonf, d_fti_95=dfti_95, d_ms_95=dms_95,
            descriptive_unconditional_branch_hard_rec=raw_branch_conv_all_hard,
        )

    full_ok = [v for v in VARIANTS if var_out[v]["pass_full_feas"]]
    succ_only = [v for v in VARIANTS if var_out[v]["pass_succ_feas"] and not var_out[v]["pass_full_feas"]]
    selected = None
    if full_ok:
        selected = max(full_ok, key=lambda v: (var_out[v]["hard_rec_e2e"], var_out[v]["easy_ret"]))
    if selected is not None:
        w_key = "has_full_candidate"
    elif succ_only:
        w_key = "only_succ_feas"
    else:
        w_key = "none_pass"

    analysis = dict(
        created=time.strftime("%F %T"),
        study_type="pre_registered_pure_training_feasibility_branch_study_for_gated_latent_handoff",
        seed_segment=f"{FEAS_SEED0}-{FEAS_SEED0+FEAS_N-1} (pure training segment, outside gate_clf training 760000-760499; offset +0.01)",
        dev_exposure_count="0 new dev simulations", determinism_mode="same_proc_cublas_locked_shared_base_dp",
        code_and_ckpt_sha256_16=dict(run=meta["script_sha256_16"], core=meta["core_sha256_16"], analyze=sha16(os.path.abspath(__file__)),
                                    gate_clf=meta["gate_clf_sha256_16"], base_dp_ckpt=meta["base_dp_ckpt_sha256"][:16]),
        metric_scope=dict(g12_gate="point: hard_rec_e2e>=0.25 & easy_ret>=0.92 & succ_total>=baseline+0.02 (G1 adm15+0.05 ref item not in this 2-branch pilot, deferred to dev prereg)",
                          g3_feas="d_fti and d_ms_peak paired mean Bonferroni M=2 97.5% CI upper<0 (ordinary 95% CI also reported); note oe_ms_peak includes pre-K max for flagged rows (unflagged diff=0)",
                          counterfactual_exactness="unflagged handoff uses baseline metrics verbatim (I=0); flagged uses pre-FIT/peak + branch with identical branch_seed so online handoff with same seeding at K matches branch"),
        falsification_rule=dict(pass_full_candidates=full_ok, pass_succ_only_candidates=succ_only,
                                selected_for_dev_candidate=selected, auto_run_dev=False,
                                requires_user_approval_for_dev=True, wording=WORDING[w_key]),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], prereg_unmodified=bool(prereg_ok),
        B=B, boot_seed=BOOT_SEED, baseline=base_summary, variants=var_out,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(f"{HERE}/handoff_feas_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# Gated Latent Handoff 纯训练段可行性分支正式报告（{analysis['created']}）", "",
          "## 0. 预注册与协议核验", "",
          f"- PREREG 未改动：`{analysis['prereg_unmodified']}`；`seed_segment`：`{analysis['seed_segment']}`",
          f"- 共享同一个冻结底座扩散策略对象：`base_dp_sha16={meta['base_dp_ckpt_sha256'][:16]}`；`determinism_mode`：`{analysis['determinism_mode']}`",
          f"- `dev_exposure_count`：`{analysis['dev_exposure_count']}`；sealed 未触碰。",
          f"- 分类器门控在 120 个留出训练种子上的情况：{json.dumps(base_summary, ensure_ascii=False)}", "",
          "## 1. 两个交接执行器的门控反事实组装结果（τ=0.7 冻结门）", "",
          "| 变体 | Gated succ_total (base+0.02 门) | G2 hard_rec (≥0.25) | easy 保留 (≥0.92) | 标记 hard 转化 | d_FTI [Bonf97.5 CI] | d_MS_peak [Bonf97.5 CI] | pass_succ_feas | pass_full_feas |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        m = var_out[v]
        md.append(f"| `{v}` | {m['succ_total']:.3f} ({m['succ_minus_base_pt']:+.3f}, base={base_rate:.3f}) | {m['hard_rec_e2e']:.4f} | {m['easy_ret']:.4f} | {m['marked_hard_conv']:.4f} ({m['n_marked_hard']} 标记 hard) | "
                  f"{m['d_fti_bonf975']} | {m['d_ms_bonf975']} | {m['pass_succ_feas']} | **{m['pass_full_feas']}** |")
    md += ["", "## 2. 预注册推进裁决", "",
           f"- `pass_full_feas` 候选：`{full_ok}`；仅成功率预演过：`{succ_only}`",
           f"- **`selected_for_dev_candidate` = `{selected}`**（`auto_run_dev=False`，sealed 严禁触碰；进 dev 须用户单独批准并另写 dev 预注册）", "",
           f"> {WORDING[w_key]}", "",
           f"注：本试验 G3 的 `oe_ms_peak` 为全程峰值（含未标记恒等的 pre-K 与门控后峰值）；普通 95% CI 见 `handoff_feas_analysis.json`。"]
    open(f"{HERE}/HANDOFF_FEAS_REPORT.md", "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(selected=selected, full_ok=full_ok, succ_only=succ_only), indent=2, ensure_ascii=False), flush=True)
    for v in VARIANTS:
        print(v, json.dumps(var_out[v], ensure_ascii=False), flush=True)
    print("HANDOFF_FEAS_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
