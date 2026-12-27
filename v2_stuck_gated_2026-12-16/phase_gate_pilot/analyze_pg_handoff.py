#!/usr/bin/env python3
"""Physical Phase/Stall-Gated Dual-Expert Latent Routing 预注册离线配对统计与裁决（纯 CPU，不启动任何仿真）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gate_core import (PG_SEED0, PG_N, PG_BLOCK, OFFSET_DX, ARMS, CANDIDATES, GATE_CONSTANTS, POLICY_SEEDS, LO_BONF, HI_BONF,
                       EASY_RET_FLOOR, MS_NI_DELTA, assert_pg_seed, expected_ps, update_switched,
                       candidate_primary_flags)

B = 10000
BOOT_SEED = 20261227

WORDING = dict(
    pareto_dominant_candidate_found="至少一个物理门候选同时通过固定顺序层级主门：① 相对 baseline 的 Δsucc Bonf(M=2)97.5% CI 下界>0；② 在 baseline-easy 子集上相对同批 CBF_t0 的 easy_ret 配对差 Bonf97.5% CI 下界>0 且 easy_ret>=0.94。这是纯训练新段（非 dev、非 sealed）上的预注册证据，给出下一阶段复验/跨偏移扩展的优先推荐臂；不自动启动任何新仿真，不触碰 dev/sealed，后续扩验须用户批准并另行预注册。",
    succ_gain_only_pareto_incomplete="无候选完整通过层级主门，但至少一个候选通过了第 1 步（相对 baseline 的 Δsucc Bonf97.5% CI 下界>0），未过第 2 步 easy 优势/下限。如实报告成功率信号与 easy 保留权衡，不包装成全赢帕累托支配，不自动扩跑。",
    easy_protection_only_no_sig_succ_gain="无候选过第 1 步成功率显著增益门，但有候选 easy_ret 达到 0.94 下限。如实报告易保留但成功率增益未显著，供内部判断门触发是否过晚/过少，不触碰 dev/sealed。",
    none_pass_primary="两个物理门候选均未过第 1 步成功率显著增益门且 easy_ret 未达 0.94。如实封存为物理门路由负结果/弱信号，不自动改阈值重报同段确证。",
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
        f = candidate_primary_flags(succ_ci_bonf=[0.01, 0.1], easy_ret=0.95,
                                    d_easy_vs_cbf_ci_bonf=[0.02, 0.2], dfti_bonf_ci=[-9.0, -1.0], dms_bonf_ci=[-0.5, 0.2])
        assert f["pass_primary_pareto"] and f["fti_sig_vs_base"] and f["ms_ni_ok_vs_base"]
        f2 = candidate_primary_flags(succ_ci_bonf=[0.0, 0.1], easy_ret=0.95,
                                     d_easy_vs_cbf_ci_bonf=[0.02, 0.2], dfti_bonf_ci=[-9.0, -1.0], dms_bonf_ci=[-0.5, 0.6])
        assert not f2["pass_primary_pareto"] and not f2["ms_ni_ok_vs_base"]
        # 合成序列上复算 switch_ci 一致性
        ch = [[i, 1.0, 0.1 if i >= 18 else 2.0, 3.0 if i >= 18 else 0.0, False] for i in range(100)]
        sc = recomputed_switch_ci("StallGate", ch)
        assert sc is not None and 20 <= sc < 50, sc
        ch_cg = [[i, 1.0, 1.0, 0.9 if i >= 7 else 0.0, False] for i in range(100)]
        sc_cg = recomputed_switch_ci("ContactGate", ch_cg)
        assert sc_cg == 9, sc_cg  # ci=7 完成第1个热chunk，ci=8 完成第2个，在 ci=9 起点触发（K_MIN_CONTACT=8 且需最近2个chunk）
        print("PG ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(os.path.join(HERE, "pg_episodes.jsonl"))]
    meta = json.load(open(os.path.join(HERE, "pg_meta.json")))
    assert len(rows) == PG_N and sorted(r["ep_seed"] for r in rows) == list(range(PG_SEED0, PG_SEED0 + PG_N))
    assert all(r["block"] == PG_BLOCK and r["early_stop"] is False and r["max_chunks"] == 100 for r in rows)
    for r in rows:
        s = r["ep_seed"]
        assert_pg_seed(s)
        assert r["offset_dx"] == OFFSET_DX and r["script_sha256_16"] == meta["script_sha256_16"], f"row meta mismatch on {s}"
        assert r["policy_seed"] == expected_ps(s), f"ps mismatch on {s}"
        assert sorted(r["arms"].keys()) == sorted(ARMS)
        for arm in ARMS:
            a = r["arms"][arm]
            assert a["n_steps"] == 400 and a["n_chunks"] == 100 and a["nan_free"] and len(a["chunks"]) == 100
            assert np.isfinite(a["oe_fti"]) and np.isfinite(a["oe_ms_peak"])

    prereg_ok = abs(os.path.getmtime(os.path.join(HERE, "PREREG_PG_HANDOFF.md")) - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_ok, "PREREG_PG_HANDOFF.md modified!"
    assert meta["script_sha256_16"] == sha16(os.path.join(HERE, "eval_pg_handoff.py"))
    assert meta["core_sha256_16"] == sha16(os.path.join(HERE, "gate_core.py"))
    assert meta["analyze_sha256_16"] == sha16(os.path.abspath(__file__))

    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))

    b_succ = np.array([1.0 if r["arms"]["baseline"]["success"] else 0.0 for r in rows])
    c_succ = np.array([1.0 if r["arms"]["CBF_t0"]["success"] else 0.0 for r in rows])
    b_fti = np.array([float(r["arms"]["baseline"]["oe_fti"]) for r in rows])
    c_fti = np.array([float(r["arms"]["CBF_t0"]["oe_fti"]) for r in rows])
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
        switched_cnt = sum(1 for x in sw_cis if x is not None)
        arms_summary[arm] = dict(
            succ_rate=round(float(s.mean()), 4),
            hard_rec_on_base_hard=round(float(s[hard].mean()), 4) if n_hard else None,
            easy_ret_on_base_easy=round(float(s[easy].mean()), 4) if n_easy else None,
            fti_mean=round(float(ft.mean()), 2), ms_peak_mean=round(float(ms.mean()), 3),
            fti_vs_base_pt=round(float((ft - b_fti).mean()), 3),
            switched_n=(switched_cnt if arm in CANDIDATES else None),
            switch_rate=(round(switched_cnt / n, 4) if arm in CANDIDATES else None),
            median_switch_ci=(float(np.median([x for x in sw_cis if x is not None])) if switched_cnt else None),
        )

    # 对 CBF_t0 也给出相对 baseline 的配对 CI（参照描述）
    cbf_ref = dict(
        d_succ_vs_base_95=[round(float((c_succ - b_succ).mean()), 4)] + boot_ci(c_succ - b_succ, idx, 2.5, 97.5),
        d_fti_vs_base_95=[round(float((c_fti - b_fti).mean()), 4)] + boot_ci(c_fti - b_fti, idx, 2.5, 97.5),
        d_succ_vs_base_bonf=[round(float((c_succ - b_succ).mean()), 4)] + boot_ci(c_succ - b_succ, idx, LO_BONF, HI_BONF),
        d_fti_vs_base_bonf=[round(float((c_fti - b_fti).mean()), 4)] + boot_ci(c_fti - b_fti, idx, LO_BONF, HI_BONF),
    )

    var_out = {}
    for v in CANDIDATES:
        h_s = np.array([1.0 if r["arms"][v]["success"] else 0.0 for r in rows])
        h_fti = np.array([float(r["arms"][v]["oe_fti"]) for r in rows])
        h_ms = np.array([float(r["arms"][v]["oe_ms_peak"]) for r in rows])

        unswitched_n = 0
        i0_mism = 0
        pre_sw_mism = 0
        easy_i0_done = 0  # baseline easy 中在切换前已成功（或全程未切换）从而逐位未受扰的局数
        for r in rows:
            a = r["arms"][v]
            b = r["arms"]["baseline"]
            sc = a["switch_ci"]
            assert sc == recomputed_switch_ci(v, a["chunks"]), f"switch_ci not reproducible from logged chunks: {v}"
            if sc is None:
                unswitched_n += 1
                if (a["success"] != b["success"] or a["oe_fti"] != b["oe_fti"] or a["oe_ms_peak"] != b["oe_ms_peak"]):
                    i0_mism += 1
            elif a["chunks"][:sc] != b["chunks"][:sc]:
                pre_sw_mism += 1
            if b["success"]:
                fsc = b["first_succ_chunk"]
                if sc is None or (fsc is not None and fsc < sc):
                    easy_i0_done += 1
        assert i0_mism == 0 and pre_sw_mism == 0, f"I=0 identity failed: i0={i0_mism}, preK={pre_sw_mism}"

        d_succ_bonf = [round(float((h_s - b_succ).mean()), 4)] + boot_ci(h_s - b_succ, idx, LO_BONF, HI_BONF)
        d_succ_95 = [round(float((h_s - b_succ).mean()), 4)] + boot_ci(h_s - b_succ, idx, 2.5, 97.5)
        d_succ_vs_cbf_95 = [round(float((h_s - c_succ).mean()), 4)] + boot_ci(h_s - c_succ, idx, 2.5, 97.5)
        d_easy_diff = (h_s - c_succ)[easy] if n_easy else np.zeros(1)
        d_easy_bonf = [round(float(d_easy_diff.mean()), 4)] + boot_ci(d_easy_diff, easy_idx, LO_BONF, HI_BONF)
        easy_ret = float(h_s[easy].mean()) if n_easy else 0.0
        hard_rec = float(h_s[hard].mean()) if n_hard else 0.0
        dfti_bonf = [round(float((h_fti - b_fti).mean()), 4)] + boot_ci(h_fti - b_fti, idx, LO_BONF, HI_BONF)
        dms_bonf = [round(float((h_ms - b_ms).mean()), 4)] + boot_ci(h_ms - b_ms, idx, LO_BONF, HI_BONF)
        flags = candidate_primary_flags(succ_ci_bonf=d_succ_bonf[1:], easy_ret=easy_ret,
                                        d_easy_vs_cbf_ci_bonf=d_easy_bonf[1:], dfti_bonf_ci=dfti_bonf[1:], dms_bonf_ci=dms_bonf[1:])
        var_out[v] = dict(
            succ_total=round(float(h_s.mean()), 4), easy_ret=round(easy_ret, 4),
            easy_ret_cbf_t0_on_base_easy=round(float(c_succ[easy].mean()), 4) if n_easy else None,
            easy_wilson95=wilson(int(round(easy_ret * n_easy)), n_easy),
            hard_rec=round(hard_rec, 4), hard_wilson95=wilson(int(round(hard_rec * n_hard)), n_hard),
            d_succ_vs_base_bonf975=d_succ_bonf, d_succ_vs_base_95=d_succ_95, d_succ_vs_cbf_t0_95=d_succ_vs_cbf_95,
            d_easy_ret_vs_cbf_t0_on_base_easy_bonf975=d_easy_bonf,
            d_fti_bonf975=dfti_bonf, d_ms_bonf975=dms_bonf,
            d_fti_95=[round(float((h_fti - b_fti).mean()), 4)] + boot_ci(h_fti - b_fti, idx, 2.5, 97.5),
            d_ms_95=[round(float((h_ms - b_ms).mean()), 4)] + boot_ci(h_ms - b_ms, idx, 2.5, 97.5),
            unswitched_n=unswitched_n, unswitched_i0_mismatch_count=i0_mism, pre_switch_chunk_mismatch_count=pre_sw_mism,
            easy_strict_i0_protected_frac=round(easy_i0_done / n_easy, 4) if n_easy else None,
            **flags,
        )

    pareto_ok = [v for v in CANDIDATES if var_out[v]["pass_primary_pareto"]]
    step1_ok = [v for v in CANDIDATES if var_out[v]["step1_succ_vs_base"] and not var_out[v]["pass_primary_pareto"]]
    easy_only = [v for v in CANDIDATES if var_out[v]["easy_ret"] >= EASY_RET_FLOOR and not var_out[v]["step1_succ_vs_base"]]
    best_rec = None
    if pareto_ok:
        best_rec = max(pareto_ok, key=lambda v: (var_out[v]["succ_total"], var_out[v]["easy_ret"], -arms_summary[v]["fti_mean"]))
        w_key = "pareto_dominant_candidate_found"
    elif step1_ok:
        w_key = "succ_gain_only_pareto_incomplete"
    elif easy_only:
        w_key = "easy_protection_only_no_sig_succ_gain"
    else:
        w_key = "none_pass_primary"

    per_ps = {}
    for ps in POLICY_SEEDS:
        sub = [r for r in rows if r["policy_seed"] == ps]
        m = len(sub)
        bs = np.mean([r["arms"]["baseline"]["success"] for r in sub])
        cs = np.mean([r["arms"]["CBF_t0"]["success"] for r in sub])
        entry = dict(n=m, base_succ=round(float(bs), 4), cbf_t0_succ=round(float(cs), 4))
        for v in CANDIDATES:
            vs = np.mean([r["arms"][v]["success"] for r in sub])
            vfti_d = np.mean([r["arms"][v]["oe_fti"] - r["arms"]["baseline"]["oe_fti"] for r in sub])
            vsw = np.mean([1.0 if r["arms"][v]["switch_ci"] is not None else 0.0 for r in sub])
            entry[v] = dict(succ=round(float(vs), 4), d_succ_vs_base=round(float(vs - bs), 4),
                            d_fti_vs_base=round(float(vfti_d), 2), switch_rate=round(float(vsw), 4))
        per_ps[str(ps)] = entry

    analysis = dict(
        created=time.strftime("%F %T"),
        study_type="pre_registered_pure_training_4arm_nonstop_physical_phase_stall_gate_dual_expert_routing",
        seed_segment=f"{PG_SEED0}-{PG_SEED0 + PG_N - 1} (fresh zero-exposure segment, n=200, ps 40 each; offset +10mm; verified 0 overlap with all prior ep_seed)",
        dev_exposure_count="0 new dev simulations (dev 79500-79599 and sealed 81000-81199 both untouched)",
        determinism_mode="same_proc_cublas_locked_shared_base_dp_full_closed_loop_nonstop_400_steps",
        code_and_ckpt_sha256_16=dict(run=meta["script_sha256_16"], core=meta["core_sha256_16"],
                                    analyze=meta["analyze_sha256_16"], base_dp_ckpt=meta["base_dp_ckpt_sha256"][:16]),
        metric_scope=dict(
            horizon="100 chunks (400 steps) NO early stop in all 4 arms; success=cumulative is_success latch; oe_fti/oe_ms_peak over full fixed 400 steps; all arms raw predict_diffused without adm15",
            gate_rules=dict(gate_constants=GATE_CONSTANTS, contact_gate="switch latched at start of chunk ci>=8 iff mean f_mean (N) over last 2 completed chunks >=0.8; pure physical signals, no is_success oracle in gate"),
            stall_gate_rule="switch latched at start of chunk ci if ci>=50 fallback OR (ci>=20 and mean f_mean of last 3 chunks >=2.0 N and mean disp_mm of last 3 chunks <0.5 mm/step); gate inputs are logged rounded f_mean(4dp) and disp_mm(4dp)",
            primary_fixed_sequence="Bonferroni M=2 across 2 candidates (97.5% CI, B=10000 shared bootstrap idx). Step1: d_succ(candidate - baseline) CI lo > 0. Step2 (conditional on Step1 for familywise alpha control): on baseline observed easy subset, paired d_easy_ret(candidate - CBF_t0) CI lo > 0 (bootstrap over fixed n_easy subset with separate rng stream) AND easy_ret point >=0.94. Subset CI conditions on observed baseline-easy set.",
            secondary_metrics="FTI reduction (d_fti Bonf97.5% CI upper<0), MS_peak non-inferiority (d_ms Bonf97.5% CI upper<0.5N), hard_rec Wilson95, switch_rate/unswitched_n/easy_strict_i0_protected_frac, 5 policy_seed cluster breakdown",
            legacy_g123_not_used="Claude-version G1 adm15+0.05 point gate and G3 full-horizon MS_peak CI<0 gate are retired for this study; PT legacy result remains archived unchanged as g12_full_pass_g3_fail",
            force_caliber_disclosure="oe_* from corrected EnvForceExtractor obj×(peg∪env) contact force; differs from CBF training penalty on gripper cfrc_ext>400N",
        ),
        falsification_rule=dict(pareto_ok_candidates=pareto_ok, step1_succ_only_candidates=step1_ok, easy_only_candidates=easy_only,
                                recommended_next_stage_candidate=best_rec, w_key=w_key,
                                auto_run_new_sim=False, requires_user_approval_for_followup=True,
                                dev_and_sealed_untouched=True, wording=WORDING[w_key]),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], prereg_unmodified=bool(prereg_ok),
        B=B, boot_seed=BOOT_SEED, n_easy=n_easy, n_hard=n_hard,
        arms=arms_summary, cbf_t0_vs_baseline=cbf_ref, variants=var_out, per_policy_seed=per_ps,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(os.path.join(HERE, "pg_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# 物理相位/卡阻双专家潜路由 4 臂不早停预注册报告（{analysis['created']}）", "",
          "## 0. 强制元字段与协议核验", "",
          "| 字段 | 值 |", "|---|---|",
          f"| `study_type` | `{analysis['study_type']}` |",
          f"| `seed_segment` | `{analysis['seed_segment']}` |",
          f"| `dev_exposure_count` | `{analysis['dev_exposure_count']}` |",
          f"| `determinism_mode` | `{analysis['determinism_mode']}` |",
          f"| `code_and_ckpt_sha256_16` | `{json.dumps(analysis['code_and_ckpt_sha256_16'], ensure_ascii=False)}` |",
          f"| `metric_scope` | `{json.dumps(analysis['metric_scope'], ensure_ascii=False)}` |",
          f"| `falsification_rule` | `{json.dumps(analysis['falsification_rule'], ensure_ascii=False)}` |", "",
          f"- PREREG mtime 未改动：`{prereg_ok}`；全部 200 行 4 臂 400 步无 NaN；从 JSONL 逐 chunk 记录离线复算 `switch_ci` 与日志完全一致；未切换局 I=0 违例 0，已切换局前 `switch_ci` chunk 轨迹与 baseline 不一致数 0。",
          f"- baseline succ={arms_summary['baseline']['succ_rate']:.4f}（n_easy={n_easy}, n_hard={n_hard}）；CBF_t0（不早停全程 CBF）succ={arms_summary['CBF_t0']['succ_rate']:.4f}、easy_ret={arms_summary['CBF_t0']['easy_ret_on_base_easy']}、hard_rec={arms_summary['CBF_t0']['hard_rec_on_base_hard']}。", "",
          "## 1. 四臂总体表现", "",
          "| 臂 | succ | easy_ret（对 base easy） | hard_rec | FTI 均值 | MS 均值 | 切换率 | 切换 chunk 中位数 |",
          "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        m = arms_summary[arm]
        md.append(f"| `{arm}` | {m['succ_rate']:.4f} | {m['easy_ret_on_base_easy']} | {m['hard_rec_on_base_hard']} | {m['fti_mean']:.2f} | {m['ms_peak_mean']:.3f} | {m['switch_rate']} | {m['median_switch_ci']} |")
    md += ["", f"- CBF_t0 相对 baseline 配对差：`d_succ 95%CI {cbf_ref['d_succ_vs_base_95']}`、`d_succ Bonf97.5 {cbf_ref['d_succ_vs_base_bonf']}`、`d_FTI 95%CI {cbf_ref['d_fti_vs_base_95']}`、`d_FTI Bonf97.5 {cbf_ref['d_fti_vs_base_bonf']}`。", "",
           "## 2. 候选层级固定顺序主门裁决（Bonf M=2 97.5% CI）", "",
           "| 候选 | succ_total | d_succ 对 base [Bonf97.5] | easy_ret | 对 CBF_t0 的 d_easy（base-easy 子集 [Bonf97.5]） | hard_rec | d_FTI [Bonf97.5] | d_MS [Bonf97.5] | Step1 succ | pass_primary_pareto |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for v in CANDIDATES:
        m = var_out[v]
        md.append(f"| `{v}` | {m['succ_total']:.3f} | `{m['d_succ_vs_base_bonf975']}` | {m['easy_ret']:.4f} | `{m['d_easy_ret_vs_cbf_t0_on_base_easy_bonf975']}` | {m['hard_rec']:.4f} | `{m['d_fti_bonf975']}` | `{m['d_ms_bonf975']}` | {m['step1_succ_vs_base']} | **{m['pass_primary_pareto']}** |")
    for v in CANDIDATES:
        m = var_out[v]
        md.append(f"\n补充 `{v}`：d_succ 对 base 95%CI `{m['d_succ_vs_base_95']}`、对 CBF_t0 Δsucc 95%CI `{m['d_succ_vs_cbf_t0_95']}`、d_FTI 95%CI `{m['d_fti_95']}`、d_MS 95%CI `{m['d_ms_95']}`；`unswitched_n={m['unswitched_n']}`、easy 严格 I=0 保护占比 `{m['easy_strict_i0_protected_frac']}`、`fti_sig_vs_base={m['fti_sig_vs_base']}`、`ms_ni_ok_vs_base={m['ms_ni_ok_vs_base']}`。")
    md += ["", "## 3. 按 5 个底座策略种子（ps）分层（描述性，防单簇绑架）", "",
           "| ps | n | base succ | CBF_t0 succ | ContactGate succ (Δbase / sw率) | StallGate succ (Δbase / sw率) |",
           "|---|---|---|---|---|---|"]
    for ps, e in per_ps.items():
        md.append(f"| ps={ps} | {e['n']} | {e['base_succ']} | {e['cbf_t0_succ']} | {e['ContactGate']['succ']} ({e['ContactGate']['d_succ_vs_base']:+.3f} / {e['ContactGate']['switch_rate']:.2f}) | {e['StallGate']['succ']} ({e['StallGate']['d_succ_vs_base']:+.3f} / {e['StallGate']['switch_rate']:.2f}) |")
    md += ["", "## 4. 预注册裁决汇总", "",
           f"- `pareto_ok_candidates` = `{pareto_ok}`；仅过第 1 步成功率门候选 = `{step1_ok}`；`recommended_next_stage_candidate` = `{best_rec}`（仅内部下一步推荐标签，`auto_run_new_sim=False`，不自动碰 dev/sealed）。",
           f"- `w_key` = **`{w_key}`**", "",
           f"> {WORDING[w_key]}", ""]
    open(os.path.join(HERE, "PG_HANDOFF_REPORT.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(w_key=w_key, pareto_ok=pareto_ok, recommended=best_rec), ensure_ascii=False), flush=True)
    print("PG_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
