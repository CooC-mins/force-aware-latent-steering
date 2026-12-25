#!/usr/bin/env python3
"""Gap 2 偏移泛化统计：两偏移各自 Bonferroni 97.5% CI，IUT 交集-并集总判据，纯离线脚本。"""
import os
import sys
import json
import math
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from offset_gen_core import (OFFSET_BLOCKS, BONF_ALPHA, M_OFFSETS, LO_Q, HI_Q, EASY_RET_GATE)

B = 10000
BOOT_SEED = 20261223
Z_BONF = 2.241402727583901  # norm.ppf(1 - 0.05/(2*2)/2)


def sha256_16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def boot_ci(d, idx):
    """d: 1D array (n,), idx: (B,n) 预采样索引；返回 [点估, Bonf下界, Bonf上界, 95下界, 95上界]。"""
    d = np.asarray(d, dtype=np.float64)
    m = d[idx].mean(axis=1)
    return [round(float(d.mean()), 4), round(float(np.percentile(m, LO_Q)), 4),
            round(float(np.percentile(m, HI_Q)), 4), round(float(np.percentile(m, 2.5)), 4),
            round(float(np.percentile(m, 97.5)), 4)]


def wilson_bonf(k, n):
    if n == 0:
        return [None, None]
    p, z = k / n, Z_BONF
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - s) / d, 4), round((c + s) / d, 4)]


def analyze_block(rows, bname):
    rows = sorted(rows, key=lambda r: r["ep_seed"])
    n = len(rows)
    base_succ = np.array([bool(r["base_success"]) for r in rows])
    gs_succ = np.array([bool(r["gs_success"]) for r in rows])
    flag = np.array([bool(r["gs_flagged"]) for r in rows])
    easy = base_succ.copy()
    hard = ~base_succ
    rng = np.random.default_rng(BOOT_SEED)  # 每个块独立重置同一种子，重采样序列跨指标共享

    def dcol(key):
        return np.array([float(r["pair_deltas"][key]) for r in rows])

    idx = rng.integers(0, n, size=(B, n))
    dfti = boot_ci(dcol("d_fti"), idx)
    drate = boot_ci(dcol("d_rate"), idx)
    dcommon = boot_ci(dcol("d_common_postK_fti"), idx)
    dms_t = boot_ci(dcol("d_ms_total"), idx)
    dms_pk = boot_ci(dcol("d_ms_postK"), idx)

    e_n = int(easy.sum())
    e_succ_gs = int(gs_succ[easy].sum())
    h_n = int(hard.sum())
    easy_ret = e_succ_gs / e_n if e_n else 0.0
    unflag_dfti_max = max([abs(float(r["pair_deltas"]["d_fti"])) for r in rows if r["unflagged"]] + [0.0])

    g_easy = bool(easy_ret >= EASY_RET_GATE)
    g_fti = bool(dfti[2] < 0)
    g_rate = bool(drate[2] < 0)
    g_ms_pk = bool(dms_pk[2] < 0)
    g_ms_t = bool(dms_t[2] < 0)
    pass_safety = bool(g_easy and g_fti and g_rate)
    return dict(
        block=bname, n=n, n_easy_base=e_n, n_hard_base=h_n, base_succ_rate=round(float(base_succ.mean()), 4),
        gs_succ_rate=round(float(gs_succ.mean()), 4),
        n_flagged=int(flag.sum()), n_flag_hard=int((flag & hard).sum()), n_flag_easy=int((flag & easy).sum()),
        hard_recall_flagged=round(float((flag & hard).sum() / h_n), 4) if h_n else None,
        easy_fpr_flagged=round(float((flag & easy).sum() / e_n), 4) if e_n else None,
        easy_ret=round(easy_ret, 4), easy_ret_bonf975_wilson=wilson_bonf(e_succ_gs, e_n),
        hard_rec_e2e_descriptive=round(float(gs_succ[hard].mean()), 4) if h_n else None,
        hard_rec_gs_only_descriptive=round(float(gs_succ[flag & hard].mean()), 4) if int((flag & hard).sum()) else None,
        deltas_ci_order="[点估, Bonf97.5下界, Bonf97.5上界, 普通95下界, 普通95上界]",
        d_fti=dfti, d_rate=drate, d_common_postK_fti=dcommon, d_ms_total=dms_t, d_ms_postK=dms_pk,
        unflagged_count=int(sum(1 for r in rows if r["unflagged"])),
        unflagged_bitwise_mismatch_count=int(sum(1 for r in rows if r["unflagged"] and r["unflagged_bitwise_equal"] is not True)),
        unflagged_max_abs_dfti=round(unflag_dfti_max, 6),
        max_preK_z_diff=round(max(float(r["preK_max_z_diff"]) for r in rows), 12),
        gates=dict(easy_ge_092=g_easy, d_fti_ci_upper_lt0=g_fti, d_rate_ci_upper_lt0=g_rate,
                   pass_triage_safety=pass_safety,
                   secondary_d_ms_postK_ci_upper_lt0=g_ms_pk,
                   secondary_pass_with_postK_ms=bool(pass_safety and g_ms_pk),
                   info_d_ms_total_ci_upper_lt0=g_ms_t),
    )


def main():
    if "--self-test" in sys.argv:
        arr = np.ones(50) * (-2.0)
        idx = np.random.default_rng(1).integers(0, 50, size=(1000, 50))
        c = boot_ci(arr, idx)
        assert c == [-2.0, -2.0, -2.0, -2.0, -2.0]
        assert wilson_bonf(50, 50)[1] == 1.0
        print("ANALYZE SELF-TEST PASS")
        return

    rows = [json.loads(l) for l in open(f"{HERE}/offset_gen_episodes.jsonl")]
    meta = json.load(open(f"{HERE}/offset_gen_meta.json"))
    assert len(rows) == sum(b["n"] for b in OFFSET_BLOCKS.values()), f"row count {len(rows)} != 400"

    blocks_out = {}
    for bname, bcfg in OFFSET_BLOCKS.items():
        sub = [r for r in rows if r["block"] == bname]
        exp_seeds = set(range(bcfg["seed0"], bcfg["seed0"] + bcfg["n"]))
        got_seeds = [r["ep_seed"] for r in sub]
        assert len(got_seeds) == len(set(got_seeds)) and set(got_seeds) == exp_seeds, f"seed set mismatch {bname}"
        assert all(not (79500 <= s <= 79599) and not (81000 <= s <= 81199) for s in got_seeds)
        blocks_out[bname] = analyze_block(sub, bname)

    iut_safety = bool(all(blocks_out[b]["gates"]["pass_triage_safety"] for b in OFFSET_BLOCKS))
    iut_with_ms = bool(all(blocks_out[b]["gates"]["secondary_pass_with_postK_ms"] for b in OFFSET_BLOCKS))
    summary = dict(
        created=time.strftime("%F %T"), nature="pre-registered B-plan safety triage + FTI reduction cross-offset generalization (NOT a G1/G2 recovery prototype gate)",
        primary_criterion="IUT: both OFF_P5 and OFF_P15 satisfy easy_ret>=0.92 & paired d_fti Bonf97.5 CI upper<0 & paired d_rate Bonf97.5 CI upper<0",
        bonf_alpha=BONF_ALPHA, m_offsets=M_OFFSETS, bonf_two_sided_ci_pct=[round(LO_Q, 3), round(HI_Q, 3)],
        B=B, boot_seed=BOOT_SEED, iut_pass_triage_safety=iut_safety, iut_secondary_pass_with_postK_ms=iut_with_ms,
        blocks=blocks_out,
        script_sha256_16=sha256_16(os.path.abspath(__file__)),
        run_script_sha256_16=meta["script_sha256_16"], gate_clf_sha256_16=meta["gate_clf_sha256_16"],
        sealed_segment="81000-81199 UNTOUCHED",
    )
    with open(f"{HERE}/offset_gen_analysis.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    md = [f"# Gap 2 偏移泛化（+5mm / +15mm）自动摘要（{summary['created']}）",
          "", f"- 主判据（IUT 两档同时达标的安全分流+降载）：`iut_pass_triage_safety` = **{iut_safety}**",
          f"- 附加峰值口径（两档还同时满足 post-K ΔMS_peak CI<0）：`{iut_with_ms}`", "",
          "| 偏移档 | baseline 成功 | GS 成功 | easy 保留(门≥0.92) | 标记召回 hard / 误伤 easy | ΔFTI [Bonf97.5 CI] | 单位力率差 [CI] | post-K 公共窗 ΔFTI [CI] | post-K ΔMS_peak [CI] | 安全主门 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for bname in ["OFF_P5", "OFF_P15"]:
        b = blocks_out[bname]
        md.append(f"| `{bname}` (n={b['n']}) | {b['base_succ_rate']:.3f} | {b['gs_succ_rate']:.3f} | {b['easy_ret']:.4f} | "
                  f"{b['hard_recall_flagged']:.3f} / {b['easy_fpr_flagged']:.3f} | {b['d_fti'][:3]} | {b['d_rate'][:3]} | "
                  f"{b['d_common_postK_fti'][:3]} | {b['d_ms_postK'][:3]} | **{b['gates']['pass_triage_safety']}** |")
    md.append("")
    md.append(f"协议自检：各档 `max_preK_z_diff` 与未标记逐位恒等违例数见 JSON（未标记 max|ΔFTI| 见 `unflagged_max_abs_dfti`）。")
    open(f"{HERE}/OFFSET_GEN_AUTO_SUMMARY.md", "w").write("\n".join(md) + "\n")
    print(json.dumps(dict(iut_pass_triage_safety=iut_safety, iut_secondary_pass_with_postK_ms=iut_with_ms), indent=2), flush=True)
    for bname in ["OFF_P5", "OFF_P15"]:
        b = blocks_out[bname]
        print(bname, "easy_ret=", b["easy_ret"], "hard_rec_call=", b["hard_recall_flagged"],
              "gates=", b["gates"]["pass_triage_safety"], "d_fti=", b["d_fti"][:3],
              "unflag_mismatch=", b["unflagged_bitwise_mismatch_count"], flush=True)
    print("OFFSET_GEN_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
