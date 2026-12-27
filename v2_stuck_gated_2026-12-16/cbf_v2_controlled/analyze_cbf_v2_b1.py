#!/usr/bin/env python3
"""Controlled-OE-DSRL B1 离线配对统计与固定顺序层级裁决（纯 CPU，不启动任何仿真）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cv2_core import (B1_PS, B1_N, B1_R1_SEED0, B1_R1_BLOCK, B1_OFFSET_DX, MAX_CHUNKS, ARMS,
                      FIXED_SEQ_CANDIDATES, REF_ARMS, EASY_RET_FLOOR, MS_NI_DELTA, LO_95, HI_95,
                      assert_b1_eval_seed, expected_b1_ps, update_switched, candidate_flags)

B = 10000
BOOT_SEED = 20261229

WORDING = dict(
    single_cbf_v2_pareto_pass="固定顺序第 1 候选 CBF_v2_t0（受控 oe 力正则暖启动新专家从头全程跑）通过层级主门（Δsucc 95%CI 下界>0 且 easy_ret>=0.94）。按预注册固定顺序层级规则，优先主推单策略新专家 SOTA（Route_v2 按层级规则未进入确证检验，只作描述报告）。这是纯训练零暴露新段（非 dev/sealed）证据；不自动启动后续仿真，后续 B2/B3 须新 PREREG 与预算确认。",
    route_v2_pareto_after_single_fails="固定顺序第 1 候选 CBF_v2_t0 未过主门，第 2 候选 Route_v2（稀疏物理门路由 baseline→CBF_v2）通过层级主门（Δsucc 95%CI 下界>0、easy_ret>=0.94 且对 CBF_v2_t0 的 base-easy 优势 CI 下界>0）。按预注册固定顺序规则唯一胜者为 Route_v2，证明物理门路由在单策略从头跑未达标时具备增量价值。不自动跑新仿真，不碰 dev/sealed。",
    easy_protection_only_no_sig_succ_gain="两候选均未过固定顺序主门，但至少一个 easy_ret>=0.94。如实报告 easy 保护但成功率显著增益未过主门（B1 视为未选出胜者）。不自动扩 5-seed，不触碰 dev/sealed。",
    none_pass_b1="两候选均未过主门且 easy_ret 保护亦未达标。按终路线 B1 止损纪律本轮记为 none_pass（第 2 轮若启用须另立 PREREG 并只用全新预留段 764800–764999）。不自动启动任何新仿真，不触碰 dev/sealed。",
)


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - s) / d, 4), round((c + s) / d, 4)]


def boot_ci(arr, idx, qlo=LO_95, qhi=HI_95):
    a = np.asarray(arr, dtype=np.float64)
    m = a[idx].mean(axis=1)
    return [round(float(np.percentile(m, qlo)), 4), round(float(np.percentile(m, qhi)), 4)]


def recomputed_switch_ci(arm, chunks):
    sw = False
    first_ci = None
    for ci in range(len(chunks)):
        sw = update_switched(arm, ci, chunks[:ci], sw, None)
        if sw and first_ci is None:
            first_ci = ci
    return first_ci


def main():
    if "--self-test" in sys.argv:
        f = candidate_flags("CBF_v2_t0", [0.01, 0.1], 0.95, [-0.5, 0.1], [-5, -1], [-0.2, 0.1])
        assert f["pass_primary_pareto"] and f["tested_in_fixed_sequence"]
        fr = candidate_flags("Route_v2", [0.02, 0.1], 0.96, [0.01, 0.2], [-5, -1], [-0.2, 0.1],
                             tested_in_sequence=False)
        assert not fr["pass_primary_pareto"] and not fr["tested_in_fixed_sequence"]
        ch = [[i, 0.85, 0.1, (3.0 if 12 <= i <= 19 else 0.0), False] for i in range(100)]
        assert recomputed_switch_ci("Route_v2", ch) == 20
        assert recomputed_switch_ci("baseline", ch) is None
        print("B1 ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(os.path.join(HERE, "b1_episodes.jsonl"))]
    meta = json.load(open(os.path.join(HERE, "b1_meta.json")))
    tdone = json.load(open(os.path.join(HERE, "b1_train_done.json")))
    ckpt_file = tdone["ckpt_path"]
    ckpt_sha = hashlib.sha256(open(ckpt_file, "rb").read()).hexdigest()
    assert ckpt_sha == tdone["ckpt_sha256"], "trained ckpt file changed after training!"

    assert len(rows) == B1_N and sorted(r["ep_seed"] for r in rows) == list(range(B1_R1_SEED0, B1_R1_SEED0 + B1_N))
    assert all(r["block"] == B1_R1_BLOCK and r["early_stop"] is False and r["max_chunks"] == MAX_CHUNKS for r in rows)
    assert tdone["locked_sha16_map"] == meta["locked_sha16_map"]
    cur_map = dict(meta["locked_sha16_map"])
    cur_map["analyze"] = sha16(os.path.abspath(__file__))
    cur_map["eval"] = sha16(os.path.join(HERE, "eval_cbf_v2_b1.py"))
    cur_map["core"] = sha16(os.path.join(HERE, "cv2_core.py"))
    cur_map["wrapper"] = sha16(os.path.join(HERE, "oe_penalty_wrapper.py"))
    cur_map["train"] = sha16(os.path.join(HERE, "train_cbf_v2_warm.py"))
    cur_map["run_sh"] = sha16(os.path.join(HERE, "run_b1_formal.sh"))
    assert cur_map == meta["locked_sha16_map"], "frozen script sha16 mismatch in analysis"

    for r in rows:
        s = r["ep_seed"]
        assert_b1_eval_seed(s)
        assert r["policy_seed"] == expected_b1_ps(s) and r["policy_seed"] == B1_PS
        assert r["offset_dx"] == B1_OFFSET_DX and r["script_sha256_16"] == meta["locked_sha16_map"]["eval"]
        assert r.get("new_cbf_ckpt_sha16") == tdone["ckpt_sha16"]
        assert sorted(r["arms"].keys()) == sorted(ARMS)
        for arm in ARMS:
            a = r["arms"][arm]
            assert a["n_steps"] == 400 and a["n_chunks"] == MAX_CHUNKS and a["nan_free"] and len(a["chunks"]) == MAX_CHUNKS
            assert np.isfinite(a["oe_fti"]) and np.isfinite(a["oe_ms_peak"])

    prereg_ok = abs(os.path.getmtime(os.path.join(HERE, "PREREG_CBF_V2_B1.md")) - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_ok, "PREREG_CBF_V2_B1.md modified!"

    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))

    b_succ = np.array([1.0 if r["arms"]["baseline"]["success"] else 0.0 for r in rows])
    c_old = np.array([1.0 if r["arms"]["CBF_old_t0"]["success"] else 0.0 for r in rows])
    c_v2 = np.array([1.0 if r["arms"]["CBF_v2_t0"]["success"] else 0.0 for r in rows])
    b_fti = np.array([float(r["arms"]["baseline"]["oe_fti"]) for r in rows])
    b_ms = np.array([float(r["arms"]["baseline"]["oe_ms_peak"]) for r in rows])
    easy = b_succ == 1.0
    hard = ~easy
    n_easy, n_hard = int(easy.sum()), int(hard.sum())
    easy_idx = np.random.default_rng(BOOT_SEED + 1).integers(0, max(n_easy, 1), size=(B, max(n_easy, 1)))

    arms_summary = {}
    for arm in ARMS:
        s = np.array([1.0 if r["arms"][arm]["success"] else 0.0 for r in rows])
        ft = np.array([float(r["arms"][arm]["oe_fti"]) for r in rows])
        ms = np.array([float(r["arms"][arm]["oe_ms_peak"]) for r in rows])
        sw_cis = [r["arms"][arm]["switch_ci"] for r in rows]
        sw_cnt = sum(1 for x in sw_cis if x is not None)
        is_sw = arm == "Route_v2"
        arms_summary[arm] = dict(
            succ_rate=round(float(s.mean()), 4),
            hard_rec_on_base_hard=round(float(s[hard].mean()), 4) if n_hard else None,
            easy_ret_on_base_easy=round(float(s[easy].mean()), 4) if n_easy else None,
            fti_mean=round(float(ft.mean()), 2), ms_peak_mean=round(float(ms.mean()), 3),
            switch_rate=(round(sw_cnt / n, 4) if is_sw else None),
            median_switch_ci=(float(np.median([x for x in sw_cis if x is not None])) if (is_sw and sw_cnt) else None),
            unswitched_n=(int(n - sw_cnt) if is_sw else None),
        )

    # CBF_old_t0 盆地参照 vs baseline（描述性）
    c_old_succ = np.array([1.0 if r["arms"]["CBF_old_t0"]["success"] else 0.0 for r in rows])
    c_old_fti = np.array([float(r["arms"]["CBF_old_t0"]["oe_fti"]) for r in rows])
    old_ref = dict(
        d_succ_old_vs_base_95=[round(float((c_old_succ - b_succ).mean()), 4)] + boot_ci(c_old_succ - b_succ, idx),
        d_fti_old_vs_base_95=[round(float((c_old_fti - b_fti).mean()), 4)] + boot_ci(c_old_fti - b_fti, idx),
        note="CBF_old_t0 is Indep-DSRL basin reference only (Q11/Q12 errata); not a force-regularized expert and not a candidate",
    )

    var_out = {}
    for v in FIXED_SEQ_CANDIDATES:
        h_s = np.array([1.0 if r["arms"][v]["success"] else 0.0 for r in rows])
        h_fti = np.array([float(r["arms"][v]["oe_fti"]) for r in rows])
        h_ms = np.array([float(r["arms"][v]["oe_ms_peak"]) for r in rows])

        i0_mism = pre_sw_mism = unswitched_n = easy_i0_done = 0
        if v == "Route_v2":
            for r in rows:
                a, b = r["arms"][v], r["arms"]["baseline"]
                sc = a["switch_ci"]
                assert isinstance(a["switched"], bool) and (a["switched"] is False) == (sc is None)
                assert sc == recomputed_switch_ci(v, a["chunks"]), "Route_v2 switch_ci offline replay mismatch"
                if sc is None:
                    unswitched_n += 1
                    if (a["success"] != b["success"] or a["oe_fti"] != b["oe_fti"]
                            or a["oe_ms_peak"] != b["oe_ms_peak"] or a["chunks"] != b["chunks"]):
                        i0_mism += 1
                else:
                    assert a["n_cbf_chunks"] == MAX_CHUNKS - sc
                    if a["chunks"][:sc] != b["chunks"][:sc]:
                        pre_sw_mism += 1
                if b["success"]:
                    fsc = b["first_succ_chunk"]
                    if sc is None or (fsc is not None and fsc < sc):
                        easy_i0_done += 1
            assert i0_mism == 0 and pre_sw_mism == 0, f"I=0 violation: {i0_mism}, {pre_sw_mism}"
        else:
            # CBF_v2_t0 从头跑新专家，记录其离线轨迹自洽性（100 个 chunk 标记与 n_cbf_chunks=100）
            assert all(r["arms"][v]["switched"] is None and r["arms"][v]["n_cbf_chunks"] == MAX_CHUNKS for r in rows)

        d_succ_95 = [round(float((h_s - b_succ).mean()), 4)] + boot_ci(h_s - b_succ, idx)
        d_succ_vs_cbf_v2_95 = [round(float((h_s - c_v2).mean()), 4)] + boot_ci(h_s - c_v2, idx)
        d_easy_diff = (h_s - c_v2)[easy] if n_easy else np.zeros(1)
        d_easy_cbf_v2_95 = [round(float(d_easy_diff.mean()), 4)] + boot_ci(d_easy_diff, easy_idx)
        easy_ret = float(h_s[easy].mean()) if n_easy else 0.0
        hard_rec = float(h_s[hard].mean()) if n_hard else 0.0
        dfti_95 = [round(float((h_fti - b_fti).mean()), 4)] + boot_ci(h_fti - b_fti, idx)
        dms_95 = [round(float((h_ms - b_ms).mean()), 4)] + boot_ci(h_ms - b_ms, idx)
        var_out[v] = dict(
            succ_total=round(float(h_s.mean()), 4), easy_ret=round(easy_ret, 4),
            hard_rec=round(hard_rec, 4), hard_wilson95=wilson(int(round(hard_rec * n_hard)), n_hard),
            easy_wilson95=wilson(int(round(easy_ret * n_easy)), n_easy),
            d_succ_vs_base_95=d_succ_95, d_succ_vs_cbf_v2_t0_95=d_succ_vs_cbf_v2_95,
            d_easy_vs_cbf_v2_t0_on_base_easy_95=d_easy_cbf_v2_95,
            d_fti_95=dfti_95, d_ms_95=dms_95,
            unswitched_n=(unswitched_n if v == "Route_v2" else None),
            unswitched_i0_mismatch_count=(i0_mism if v == "Route_v2" else None),
            easy_strict_i0_protected_frac=(round(easy_i0_done / n_easy, 4) if (v == "Route_v2" and n_easy) else None),
        )

    # 固定顺序层级检验：只有 CBF_v2_t0 未过时才允许 Route_v2 确证通过
    f_first = candidate_flags(
        "CBF_v2_t0", var_out["CBF_v2_t0"]["d_succ_vs_base_95"][1:], var_out["CBF_v2_t0"]["easy_ret"],
        var_out["CBF_v2_t0"]["d_easy_vs_cbf_v2_t0_on_base_easy_95"][1:], var_out["CBF_v2_t0"]["d_fti_95"][1:], var_out["CBF_v2_t0"]["d_ms_95"][1:],
        tested_in_sequence=True)
    var_out["CBF_v2_t0"].update(f_first)

    first_passed = bool(f_first["pass_primary_pareto"])
    f_second = candidate_flags(
        "Route_v2", var_out["Route_v2"]["d_succ_vs_base_95"][1:], var_out["Route_v2"]["easy_ret"],
        var_out["Route_v2"]["d_easy_vs_cbf_v2_t0_on_base_easy_95"][1:], var_out["Route_v2"]["d_fti_95"][1:], var_out["Route_v2"]["d_ms_95"][1:],
        tested_in_sequence=(not first_passed))
    var_out["Route_v2"].update(f_second)

    winner = "CBF_v2_t0" if first_passed else ("Route_v2" if f_second["pass_primary_pareto"] else None)
    if winner == "CBF_v2_t0":
        w_key = "single_cbf_v2_pareto_pass"
    elif winner == "Route_v2":
        w_key = "route_v2_pareto_after_single_fails"
    elif var_out["CBF_v2_t0"]["easy_ret"] >= EASY_RET_FLOOR or var_out["Route_v2"]["easy_ret"] >= EASY_RET_FLOOR:
        w_key = "easy_protection_only_no_sig_succ_gain"
    else:
        w_key = "none_pass_b1"

    per_ps_note = "B1 pilot all 200 eval episodes fixed policy_seed=1 (only ps=1 CBF_v2 trained); cross-ps heterogeneity deferred to B3 5-seed confirmation"

    analysis = dict(
        created=time.strftime("%F %T"),
        study_type="pre_registered_controlled_oe_force_warmstart_b1_fixed_sequence_4arm_nonstop",
        seed_segment=f"{B1_R1_SEED0}-{B1_R1_SEED0 + B1_N - 1} (fresh zero-exposure segment, n=200 all policy_seed={B1_PS}; offset +10mm; verified 0 overlap)",
        dev_exposure_count="0 new dev simulations (dev 79500-79599 and sealed 81000-81199 both untouched)",
        determinism_mode="same_proc_cublas_locked_shared_base_dp_full_closed_loop_nonstop_400_steps",
        code_and_ckpt_sha256_16=dict(meta["locked_sha16_map"], cbf_v2_ckpt=tdone["ckpt_sha16"]),
        metric_scope=dict(
            horizon="100 chunks (400 steps) NO early stop in all 4 arms; success=cumulative is_success latch; oe_fti/oe_ms_peak over full fixed 400 steps; raw predict_diffused without adm15",
            training_disclosure=dict(
                warm_start_ckpt_sha256=tdone.get("base_ckpt_sha256", "see b1_meta.json"), penalty=meta["penalty"],
                train_hyper=meta["train_hyper"], placement="OEForcePenaltyWrapper inside ActionChunkWrapper per env step on oe_sum_pegenv",
                precheck_calibration="selected deterministically on 0mm baseline rollouts on training seeds 760100-760147 before PREREG freeze; 0 formal validation seeds touched",
            ),
            route_v2_rule="PhaseStallGate constants unchanged from frozen SG: ci>=20, last 8 mean f_mean>=2.0 N, eef_z range<=0.015 m, NO fallback timer, never reads is_success",
            primary_fixed_sequence="FWER alpha=0.05 fixed-sequence over 2 pre-specified candidates without Bonferroni: candidate 1 CBF_v2_t0 (Step1 d_succ 95% CI lo>0 -> Step2 easy_ret>=0.94). ONLY if candidate 1 fails primary: candidate 2 Route_v2 (Step1 d_succ 95% CI lo>0 -> Step2 easy_ret>=0.94 and d_easy vs CBF_v2_t0 on base-easy 95% CI lo>0). B=10000, boot_seed=20261229 (easy stream +1).",
            secondary_metrics="d_fti 95% CI (fti_sig_vs_base upper<0), d_ms 95% CI (ms_ni upper<+0.5N) are secondary/non-confirmatory; CBF_old_t0 is descriptive Indep-DSRL basin reference (Q11/Q12)",
        ),
        falsification_rule=dict(
            fixed_seq_candidates=FIXED_SEQ_CANDIDATES, winner=winner, scale_to_5seed_recommended=bool(winner is not None),
            w_key=w_key, wording=WORDING[w_key], auto_run_new_sim=False, requires_new_prereg_and_budget_for_B3=True,
            dev_and_sealed_untouched=True),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], prereg_unmodified=bool(prereg_ok),
        B=B, boot_seed=BOOT_SEED, n_easy=n_easy, n_hard=n_hard, policy_seed_note=per_ps_note,
        arms=arms_summary, cbf_old_reference=old_ref, variants=var_out,
        trained_model_summary=dict(ckpt_sha16=tdone["ckpt_sha16"], prefill_transitions=tdone["prefill_transitions"],
                                   burnin_grad_steps=tdone["burnin_grad_steps"], n_additional_sb3=tdone["n_additional_sb3"],
                                   elapsed_sec=tdone["elapsed_sec"]),
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(os.path.join(HERE, "b1_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# Controlled-OE-DSRL B1（1-seed ps=1 暖启动受控力专家）预注册报告（{analysis['created']}）", "",
          "## 0. 强制元字段与协议核验", "", "| 字段 | 值 |", "|---|---|"]
    for k in ["study_type", "seed_segment", "dev_exposure_count", "determinism_mode", "code_and_ckpt_sha256_16", "metric_scope", "falsification_rule"]:
        v = analysis[k]
        vs = json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else str(v)
        md.append(f"| `{k}` | `{vs}` |")
    md += ["", f"- PREREG mtime 未改动：`{prereg_ok}`；200 行 4 臂 400 步无 NaN；Route_v2 离线复算 switch_ci 100% 一致、未切换 I=0 违例 {var_out['Route_v2']['unswitched_i0_mismatch_count']}；所加载新 ckpt sha 与 `b1_train_done.json` 完全一致。",
           f"- baseline succ={arms_summary['baseline']['succ_rate']:.4f}（n_easy={n_easy}, n_hard={n_hard}）；CBF_old_t0（独立盆地参照，非力正则专家）succ={arms_summary['CBF_old_t0']['succ_rate']:.4f}。", "",
           "## 1. 四臂总体表现", "",
           "| 臂 | succ | easy_ret | hard_rec | FTI 均值 | MS 均值 | 切换率 | 切换中位 ci | 未切换 n |",
           "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        m = arms_summary[arm]
        md.append(f"| `{arm}` | {m['succ_rate']:.4f} | {m['easy_ret_on_base_easy']} | {m['hard_rec_on_base_hard']} | {m['fti_mean']:.2f} | {m['ms_peak_mean']:.3f} | {m['switch_rate']} | {m['median_switch_ci']} | {m['unswitched_n']} |")
    md += ["", "## 2. 固定顺序层级主门裁决（FWER α=0.05，免 Bonf）", "",
           "| 候选 | 是否进入固定顺序检验 | succ | d_succ [95% CI] | easy_ret | 对 CBF_v2_t0 的 d_easy [95% CI] | hard_rec | d_FTI [95% CI] | d_MS [95% CI] | Step1 | Step2 | pass_primary |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in FIXED_SEQ_CANDIDATES:
        m = var_out[v]
        md.append(f"| `{v}` | {m['tested_in_fixed_sequence']} | {m['succ_total']:.3f} | `{m['d_succ_vs_base_95']}` | {m['easy_ret']} | `{m['d_easy_vs_cbf_v2_t0_on_base_easy_95']}` | {m['hard_rec']} | `{m['d_fti_95']}` | `{m['d_ms_95']}` | {m['step1_succ_vs_base']} | {m['step2_easy_pass']} | **{m['pass_primary_pareto']}** |")
    md += ["", "### 参照对比（描述性）", "",
           f"- `CBF_old_t0 − baseline`：Δsucc 95%CI `{old_ref['d_succ_old_vs_base_95']}`、ΔFTI 95%CI `{old_ref['d_fti_old_vs_base_95']}`。",
           f"- `CBF_v2_t0 − baseline` FTI 见主表；`Route_v2 − CBF_v2_t0` Δsucc 95%CI `{var_out['Route_v2']['d_succ_vs_cbf_v2_t0_95']}`。",
           "", "## 3. 预注册裁决汇总", "",
           f"- `winner` = **`{winner}`**；`scale_to_5seed_recommended` = `{analysis['falsification_rule']['scale_to_5seed_recommended']}`（仅内部建议，须另立 B2/B3 PREREG、过 Gemini 预审并确认预算）。",
           f"- `w_key` = **`{w_key}`**", "", f"> {WORDING[w_key]}", ""]
    open(os.path.join(HERE, "B1_REPORT.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(w_key=w_key, winner=winner), ensure_ascii=False), flush=True)
    print("B1_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
