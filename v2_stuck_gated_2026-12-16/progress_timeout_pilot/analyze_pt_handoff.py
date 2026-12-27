#!/usr/bin/env python3
"""Progress-Timeout Handoff 4 臂闭环预注册统计（纯离线读冻结 JSONL，两级门与 G3 受限分支报告）。"""
import os
import sys
import json
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pt_core import (PT_SEED0, PT_N, PT_BLOCK, ARMS, CANDIDATES, UNSwitched_REF_ARM, LO_Q, HI_Q,
                     assert_pt_seed, candidate_gate_flags)

B = 10000
BOOT_SEED = 20261227

WORDING = dict(
    has_full_candidate="至少一个候选在全新纯训练段 n=200、100-chunk 不早停协议下通过完整预注册原门（完整 G1 含 adm15+0.05 与 easy>=0.92、G2 hard>=0.25、G3 FTI 与全程 MS_peak 配对 Bonf97.5% CI 上界<0）。这只赋予向用户申请一次 dev 验证的资格；仍须用户单独批准并另写 dev PREREG，绝不自动跑 dev，更不触碰 sealed。",
    g12_full_pass_g3_fail="至少一个候选通过了完整 G1（含 succ>=adm15+0.05 与 easy>=0.92）与 G2（hard>=0.25）全部门点值，但卡在 G3 双力 CI 上界<0。按原定推进纪律 selected_for_dev_candidate=None（不自动进 dev），如实向用户与导师呈现 G1/G2 正向原型信号与 G3 口径瓶颈，供导师拍板是否修订 G3 口径并另行批准 dev。",
    only_basic_g12_pass="无候选通过完整 G1（卡在 adm15+0.05 或 easy/G2 项），但有候选通过 G1 基础项（succ>=base+0.02、easy>=0.92）与 G2 点值。selected=None，不碰 dev/sealed，作为恢复信号与 G1 adm15 参照差距的边界证据。",
    none_pass="两个候选均未通过 G1 基础+G2 点值组合，如实封存负结果，不触碰 dev/sealed。",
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
        f = candidate_gate_flags(0.25, 0.92, 0.78, 0.73, 0.72, [-3, -1], [-1, -0.1])
        assert f["pass_g12_full"] and f["pass_full_feas"]
        f2 = candidate_gate_flags(0.25, 0.92, 0.76, 0.73, 0.72, [-3, -1], [-1, -0.1])
        assert not f2["g1_adm_item_ok"] and not f2["pass_g12_full"] and f2["g1_basic_ok"]
        print("PT ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(os.path.join(HERE, "pt_episodes.jsonl"))]
    meta = json.load(open(os.path.join(HERE, "pt_meta.json")))
    assert len(rows) == PT_N and sorted(r["ep_seed"] for r in rows) == list(range(PT_SEED0, PT_SEED0 + PT_N))
    assert all(r["block"] == PT_BLOCK and r["early_stop"] is False and r["max_chunks"] == 100 for r in rows)
    for s in (r["ep_seed"] for r in rows):
        assert_pt_seed(s)
    for r in rows:
        for arm in ARMS:
            a = r["arms"][arm]
            assert a["n_steps"] == 400 and a["n_chunks"] == 100 and a["nan_free"], "horizon/NaN check failed"
            assert np.isfinite(a["oe_fti"]) and np.isfinite(a["oe_ms_peak"])

    prereg_ok = abs(os.path.getmtime(os.path.join(HERE, "PREREG_PT_HANDOFF.md")) - float(meta["prereg_mtime_epoch"])) < 1e-3
    assert prereg_ok, "PREREG_PT_HANDOFF.md modified!"
    assert meta["script_sha256_16"] == sha16(os.path.join(HERE, "eval_pt_handoff.py"))
    assert meta["core_sha256_16"] == sha16(os.path.join(HERE, "pt_core.py"))
    assert meta["analyze_sha256_16"] == sha16(os.path.abspath(__file__))

    rng = np.random.default_rng(BOOT_SEED)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))

    b_succ = np.array([1.0 if r["arms"]["baseline"]["success"] else 0.0 for r in rows])
    adm_succ = np.array([1.0 if r["arms"]["adm15"]["success"] else 0.0 for r in rows])
    b_fti = np.array([float(r["arms"]["baseline"]["oe_fti"]) for r in rows])
    b_ms = np.array([float(r["arms"]["baseline"]["oe_ms_peak"]) for r in rows])
    easy = b_succ == 1.0
    hard = ~easy
    n_easy, n_hard = int(easy.sum()), int(hard.sum())
    base_rate, adm_rate = float(b_succ.mean()), float(adm_succ.mean())

    arms_summary = {}
    for arm in ARMS:
        s = np.array([1.0 if r["arms"][arm]["success"] else 0.0 for r in rows])
        ft = np.array([float(r["arms"][arm]["oe_fti"]) for r in rows])
        ms = np.array([float(r["arms"][arm]["oe_ms_peak"]) for r in rows])
        arms_summary[arm] = dict(
            succ_rate=round(float(s.mean()), 4),
            hard_rec_on_base_hard=round(float(s[hard].mean()), 4) if n_hard else None,
            easy_ret_on_base_easy=round(float(s[easy].mean()), 4) if n_easy else None,
            fti_mean=round(float(ft.mean()), 2), ms_peak_mean=round(float(ms.mean()), 3),
            switched_n=(int(sum(bool(r["arms"][arm]["switched_at_K"]) for r in rows)) if arm in CANDIDATES else None),
        )

    var_out = {}
    for v in CANDIDATES:
        ref_arm = UNSwitched_REF_ARM[v]
        ref_s = np.array([1.0 if r["arms"][ref_arm]["success"] else 0.0 for r in rows])
        h_s = np.array([1.0 if r["arms"][v]["success"] else 0.0 for r in rows])
        h_fti = np.array([float(r["arms"][v]["oe_fti"]) for r in rows])
        h_ms = np.array([float(r["arms"][v]["oe_ms_peak"]) for r in rows])

        # I=0 未切换恒等核验（V1 未切换对 baseline，V4 未切换对 adm15）
        i0_mism = 0
        for i, r in enumerate(rows):
            if not r["arms"][v]["switched_at_K"]:
                a, b = r["arms"][v], r["arms"][ref_arm]
                if a["success"] != b["success"] or a["oe_fti"] != b["oe_fti"] or a["oe_ms_peak"] != b["oe_ms_peak"]:
                    i0_mism += 1
        assert i0_mism == 0, f"I=0 mismatch in {v}: {i0_mism}"

        hard_rec = float(h_s[hard].mean()) if n_hard else 0.0
        easy_ret = float(h_s[easy].mean()) if n_easy else 0.0
        succ_tot = float(h_s.mean())
        dfti_bonf = [round(float((h_fti - b_fti).mean()), 4)] + boot_ci(h_fti - b_fti, idx, LO_Q, HI_Q)
        dms_bonf = [round(float((h_ms - b_ms).mean()), 4)] + boot_ci(h_ms - b_ms, idx, LO_Q, HI_Q)
        gflags = candidate_gate_flags(hard_rec, easy_ret, succ_tot, base_rate, adm_rate,
                                      dfti_bonf[1:], dms_bonf[1:])
        var_out[v] = dict(
            pass_succ_feas=gflags["pass_g12_full"],
            pass_g12_full=gflags["pass_g12_full"], pass_full_feas=gflags["pass_full_feas"],
            g1_basic_ok=gflags["g1_basic_ok"], g1_adm_item_ok=gflags["g1_adm_item_ok"], g2_ok=gflags["g2_ok"],
            succ_total=round(succ_tot, 4), succ_minus_base_pt=round(succ_tot - base_rate, 4),
            succ_minus_adm_pt=round(succ_tot - adm_rate, 4),
            d_succ_vs_base_ci95=boot_ci(h_s - b_succ, idx, 2.5, 97.5),
            d_succ_vs_adm_ci95=boot_ci(h_s - adm_succ, idx, 2.5, 97.5),
            hard_rec_e2e=round(hard_rec, 4), hard_wilson95=wilson(int(round(hard_rec * n_hard)), n_hard),
            easy_ret=round(easy_ret, 4), easy_wilson95=wilson(int(round(easy_ret * n_easy)), n_easy),
            d_fti_bonf975=dfti_bonf, d_ms_bonf975=dms_bonf,
            d_fti_95=[round(float((h_fti - b_fti).mean()), 4)] + boot_ci(h_fti - b_fti, idx, 2.5, 97.5),
            d_ms_95=[round(float((h_ms - b_ms).mean()), 4)] + boot_ci(h_ms - b_ms, idx, 2.5, 97.5),
            unswitched_ref_arm=ref_arm, unswitched_i0_mismatch_count=i0_mism,
        )

    full_ok = [v for v in CANDIDATES if var_out[v]["pass_full_feas"]]
    g12_full_only = [v for v in CANDIDATES if var_out[v]["pass_g12_full"] and not var_out[v]["pass_full_feas"]]
    basic_only = [v for v in CANDIDATES if var_out[v]["g1_basic_ok"] and var_out[v]["g2_ok"] and not var_out[v]["pass_g12_full"]]
    selected = None
    if full_ok:
        selected = max(full_ok, key=lambda v: (var_out[v]["hard_rec_e2e"], var_out[v]["easy_ret"]))
        w_key = "has_full_candidate"
    elif g12_full_only:
        w_key = "g12_full_pass_g3_fail"
    elif basic_only:
        w_key = "only_basic_g12_pass"
    else:
        w_key = "none_pass"

    analysis = dict(
        created=time.strftime("%F %T"),
        study_type="pre_registered_pure_training_4arm_closed_loop_progress_timeout_handoff_pilot",
        seed_segment=f"{PT_SEED0}-{PT_SEED0 + PT_N - 1} (fresh pure training segment, n=200, ps 40 each; offset +0.01; 0 overlap with prior seeds)",
        dev_exposure_count="0 new dev simulations",
        determinism_mode="same_proc_cublas_locked_shared_base_dp_full_closed_loop",
        code_and_ckpt_sha256_16=dict(run=meta["script_sha256_16"], core=meta["core_sha256_16"],
                                    analyze=meta["analyze_sha256_16"],
                                    base_dp_ckpt=meta["base_dp_ckpt_sha256"][:16]),
        metric_scope=dict(
            horizon="100 chunks (400 steps) NO early stop in all 4 arms; success=cumulative is_success latch; oe_fti/oe_ms_peak over full fixed 400 steps",
            g1_g2="G1 full: succ_v >= max(succ_base+0.02, succ_adm15_full+0.05) and easy_ret>=0.92; G2: hard_rec>=0.25 (point comparisons); pass_g12_full",
            g3_feas="d_fti and d_ms_peak vs baseline paired mean Bonferroni M=2 97.5% CI upper<0 (ordinary 95% CI also reported)",
            candidate_defs="V1: pre-K baseline raw, post-K CBF actor raw iff not succeeded by K; V4: pre-K baseline+adm15, post-K CBF actor raw iff not succeeded by K else continue baseline+adm15; both switch latched at start of chunk ci==20",
            adm15_ref="adm15 arm is true t=0 full-episode NormalAdmittance(f_th=15) on baseline predict_diffused",
        ),
        falsification_rule=dict(pass_full_candidates=full_ok, g12_full_only_candidates=g12_full_only,
                                only_basic_g12_candidates=basic_only, selected_for_dev_candidate=selected,
                                auto_run_dev=False, requires_user_approval_for_dev=True,
                                w_key=w_key, wording=WORDING[w_key]),
        prereg_mtime_epoch=meta["prereg_mtime_epoch"], prereg_unmodified=bool(prereg_ok),
        B=B, boot_seed=BOOT_SEED, n_easy=n_easy, n_hard=n_hard, arms=arms_summary, variants=var_out,
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(os.path.join(HERE, "pt_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    md = [f"# Progress-Timeout Dual-Mode Handoff（进度超时双模态潜交接）纯训练 4 臂闭环正式报告（{analysis['created']}）", "",
          "## 0. 预注册与协议核验", "",
          f"- PREREG 未改动：`{analysis['prereg_unmodified']}`；`seed_segment`：`{analysis['seed_segment']}`",
          f"- 协议：**100 chunks（400 步）不早停**（4 臂统一口径）；`determinism_mode`：`{analysis['determinism_mode']}`；共享底座 DP `base_dp_sha16={meta['base_dp_ckpt_sha256'][:16]}`",
          f"- `dev_exposure_count`：`{analysis['dev_exposure_count']}`；sealed 未触碰；全部臂 400 步计数与无 NaN 断言通过；I=0 未切换恒等违例均为 0。",
          f"- baseline succ={base_rate:.4f}（n_easy={n_easy}，n_hard={n_hard}）；全程 adm15 succ={adm_rate:.4f}；G1 成功率门槛 `max(base+0.02, adm15+0.05)` = **{max(base_rate+0.02, adm_rate+0.05):.4f}**。", "",
          "## 1. 四臂总体表现", "",
          "| 臂 | succ_total | 对 base hard 恢复 | 对 base easy 保留 | FTI 均值 | MS_peak 均值 | K 切换局数 |",
          "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        m = arms_summary[arm]
        md.append(f"| `{arm}` | {m['succ_rate']:.4f} | {m['hard_rec_on_base_hard']} | {m['easy_ret_on_base_easy']} | {m['fti_mean']:.2f} | {m['ms_peak_mean']:.3f} | {m['switched_n']} |")
    md += ["", "## 2. 两预注册候选相对 baseline 的配对差与门裁决（Bonf M=2 97.5% CI）", "",
           "| 候选 | succ（对base / 对adm15） | G2 hard_rec | easy 保留 | d_FTI [Bonf97.5 CI] | d_MS [Bonf97.5 CI] | 完整G1+G2 | pass_full |",
           "|---|---|---|---|---|---|---|---|"]
    for v in CANDIDATES:
        m = var_out[v]
        md.append(f"| `{v}` | {m['succ_total']:.3f} ({m['succ_minus_base_pt']:+.3f} / {m['succ_minus_adm_pt']:+.3f}) | "
                  f"{m['hard_rec_e2e']:.4f} | {m['easy_ret']:.4f} | {m['d_fti_bonf975']} | {m['d_ms_bonf975']} | "
                  f"{m['pass_g12_full']} | **{m['pass_full_feas']}** |")
    md += ["", "补充普通 95% CI 与 d_succ CI："]
    for v in CANDIDATES:
        m = var_out[v]
        md.append(f"- `{v}`：d_FTI 95%CI `{m['d_fti_95']}`、d_MS 95%CI `{m['d_ms_95']}`、d_succ(v−base) 95%CI `{m['d_succ_vs_base_ci95']}`、d_succ(v−adm15) 95%CI `{m['d_succ_vs_adm_ci95']}`；子项布尔 `g1_basic_ok={m['g1_basic_ok']}, g1_adm_item_ok={m['g1_adm_item_ok']}, g2_ok={m['g2_ok']}`。")
    md += ["", "## 3. 预注册推进裁决", "",
           f"- `pass_full` 候选：`{full_ok}`；完整 G1+G2 过但卡 G3：`{g12_full_only}`；仅 G1 基础+G2 过：`{basic_only}`",
           f"- **`selected_for_dev_candidate` = `{selected}`**（`auto_run_dev=False`；sealed 严禁触碰；进 dev 须用户单独批准并另写 dev PREREG）", "",
           f"> {WORDING[w_key]}", ""]
    open(os.path.join(HERE, "PT_HANDOFF_REPORT.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(selected=selected, full_ok=full_ok, g12_full_only=g12_full_only, w_key=w_key), ensure_ascii=False), flush=True)
    print("PT_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
