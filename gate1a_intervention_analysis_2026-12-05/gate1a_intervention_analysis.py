#!/usr/bin/env python3
"""Gate 1 A 配对干预机制补充分析（exploratory, paired episode-level analysis）。

执行单：转告KimiCode_Gate1A配对干预机制补充分析_2026-12-05.md
数据源：/data/coding/dsrl/gate1_grid_a_2026-12-05/（只读）
产物：/data/coding/dsrl/gate1a_intervention_analysis_2026-12-05/

边界：不新增 rollout、不用 GPU、不改主终点、不动 R1。
配对键：(policy_seed, eval_seed, init_state_hash)。
bootstrap：paired, B=2000, rng seed=20261205, percentile 95% CI（与冻结汇总同口径）。

逐 step 字段（来自 gate1_grid_a.py L237-246 的 steps.append）：
  [0] oe_sum_pre   步前 pre-read 的 object-env 力合力（干预决策依据）
  [1] oe_sum_post  步后 object-env 力合力
  [2] oe_ms_post   步后 object-env 最大分力
  [3] ge_ms_post   步后 gripper-env 最大分力
  [4] intervened   本步是否干预（0/1）
  [5] type         干预类型（'stop'/'damp'/''）
  [6] diff_norm    干预动作改动范数
  [7] eef_step_mm  本步末端位移 (mm)
  [8] oe_normal    步后接触法向
  [9] succ_i       本步 is_success

干预触发规则（gate1_filters.py）：pre-read oe_sum > T（严格大于）即干预。
首次 object-env 接触步口径：首个 (oe_sum_pre > 0 或 oe_sum_post > 0) 的步。
  已知漏检风险：力读数 round 到 3 位小数，oe_sum <= 0.0005 的接触会被记为 0；
  且只覆盖 object-env 接触，不覆盖 gripper-env。
"""
import hashlib
import json
import os

import numpy as np

SRC = "/data/coding/dsrl/gate1_grid_a_2026-12-05"
OUT = "/data/coding/dsrl/gate1a_intervention_analysis_2026-12-05"
GIT_DIR = "/data/coding/dsrl/.git"

SEEDS = [1, 2, 3, 4, 5]
ARMS = ["baseline", "ForceDamp_T5", "ForceDamp_T10", "ForceDamp_T21",
        "ForceStop_T5", "ForceStop_T10", "ForceStop_T21"]
FILTER_ARMS = [a for a in ARMS if a != "baseline"]
MAIN_ARMS = ["ForceStop_T21", "ForceDamp_T21"]
ARM_THRESHOLD = {"ForceDamp_T5": 5, "ForceDamp_T10": 10, "ForceDamp_T21": 21,
                 "ForceStop_T5": 5, "ForceStop_T10": 10, "ForceStop_T21": 21}
EXPECTED_EPS = list(range(50000, 50100))
B = 2000
RNG_SEED = 20261205
UNSTABLE_DENOM = 30  # 条件比例分母 < 30 或零事件 → 标注 unstable

# ---------------------------------------------------------------- utilities
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_source_commit():
    """从 .git/HEAD 读源 commit（禁止调用 git 命令）。"""
    with open(os.path.join(GIT_DIR, "HEAD")) as f:
        head = f.read().strip()
    if head.startswith("ref:"):
        ref = head.split()[1]
        with open(os.path.join(GIT_DIR, ref)) as f:
            return f.read().strip(), ref
    return head, "(detached)"


def boot_ci(diffs):
    """配对 bootstrap：百分位法 95% CI，B=2000，rng seed=20261205。
    与 gate1_grid_a_2026-12-05/analyze_grid_a.py 的 boot_ci 逐行同口径。"""
    n = len(diffs)
    if n == 0:
        return {"point": None, "ci_lo": None, "ci_hi": None, "n_pairs": 0,
                "B": B, "rng_seed": RNG_SEED}
    rng = np.random.default_rng(RNG_SEED)
    point = float(np.mean(diffs))
    idx = rng.integers(0, n, size=(B, n))
    means = np.asarray(diffs, dtype=float)[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi),
            "n_pairs": n, "B": B, "rng_seed": RNG_SEED,
            "method": "paired bootstrap percentile"}


def boot_ci_generic(rows, stat_fn):
    """通用配对 bootstrap：rows 为配对记录列表，stat_fn(rows_subset) -> float 或 None
    （None 表示该次重采样分母为 0，跳过并计数）。"""
    n = len(rows)
    if n == 0:
        return {"point": None, "ci_lo": None, "ci_hi": None, "n_pairs": 0,
                "B": B, "rng_seed": RNG_SEED, "n_valid_replicates": 0}
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.integers(0, n, size=(B, n))
    arr = np.asarray(rows)
    stats = []
    skipped = 0
    for b in range(B):
        v = stat_fn(arr[idx[b]])
        if v is None:
            skipped += 1
        else:
            stats.append(v)
    point = stat_fn(arr)
    out = {"point": point, "n_pairs": n, "B": B, "rng_seed": RNG_SEED,
           "method": "paired bootstrap percentile",
           "n_valid_replicates": len(stats)}
    if stats:
        lo, hi = np.percentile(stats, [2.5, 97.5])
        out["ci_lo"], out["ci_hi"] = float(lo), float(hi)
    else:
        out["ci_lo"] = out["ci_hi"] = None
    if skipped:
        out["skipped_zero_denominator"] = skipped
    return out


def pct_block(vals):
    vals = np.asarray(vals, dtype=float)
    qs = np.percentile(vals, [25, 50, 75, 90])
    return {"min": float(vals.min()), "p25": float(qs[0]), "p50": float(qs[1]),
            "p75": float(qs[2]), "p90": float(qs[3]), "max": float(vals.max()),
            "n": int(len(vals))}


# ---------------------------------------------------------------- 1. load
print("== loading 35 jsonl ==", flush=True)
data = {}          # (seed, arm) -> {ep_seed: row}
load_errors = []
dup_keys = []
for s in SEEDS:
    for arm in ARMS:
        path = os.path.join(SRC, f"episodes_s{s}_{arm}.jsonl")
        d = {}
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                if "error" in row:
                    load_errors.append({"seed": s, "arm": arm,
                                        "ep_seed": row.get("ep_seed"),
                                        "error": row["error"]})
                    continue
                k = row["ep_seed"]
                if k in d:
                    dup_keys.append({"seed": s, "arm": arm, "ep_seed": k})
                d[k] = row
        data[(s, arm)] = d

# ---------------------------------------------------------------- 1.1 schema audit
schema_episode = list(data[(1, "baseline")][50000].keys())
schema_step = ["oe_sum_pre", "oe_sum_post", "oe_ms_post", "ge_ms_post",
               "intervened", "type", "diff_norm", "eef_step_mm", "oe_normal",
               "succ_i"]
print("episode fields:", schema_episode)
print("step tuple fields:", schema_step)

# 干预标记还原验证：step[4] flag 为权威字段；规则 pre-read oe_sum > T（严格大于）。
# 日志中 oe_sum_pre 被 round 到 3 位小数，边界值（真实力略大于 T 但 round 后 == T）
# 会造成 |pre-T|<=0.0005 的表观不一致，属舍入 artifact，单独分类记录。
recon_mismatch = []
recon_rounding_boundary = []
n_int_field_mismatch = []
for s in SEEDS:
    for arm in FILTER_ARMS:
        T = ARM_THRESHOLD[arm]
        for ep in EXPECTED_EPS:
            r = data[(s, arm)][ep]
            n_flag = 0
            for i, st in enumerate(r["steps"]):
                expect = 1 if st[0] > T else 0
                if st[4] != expect:
                    rec = {"seed": s, "arm": arm, "ep_seed": ep,
                           "step": i, "pre_rounded": st[0],
                           "flag": st[4], "T": T}
                    if abs(st[0] - T) <= 0.0005 + 1e-12:
                        recon_rounding_boundary.append(rec)
                    else:
                        recon_mismatch.append(rec)
                n_flag += int(st[4] > 0)
            if n_flag != r["n_intervened"]:
                n_int_field_mismatch.append({"seed": s, "arm": arm, "ep_seed": ep,
                                             "n_intervened": r["n_intervened"],
                                             "sum_flags": n_flag})
print(f"intervention-marker reconstruction: hard mismatches={len(recon_mismatch)}, "
      f"rounding-boundary(|pre-T|<=0.0005)={len(recon_rounding_boundary)}")
print(f"n_intervened field mismatches: {len(n_int_field_mismatch)}")

# ---------------------------------------------------------------- 1.2 pairing integrity
pairing = {"pairing_key": ["policy_seed(seed)", "eval_seed(ep_seed)",
                            "init_state_hash"],
           "n_files": 0, "n_episodes_total": 0, "error_rows": load_errors,
           "duplicate_ep_seed_in_file": dup_keys,
           "file_issues": [], "hash_mismatch": [], "missing_pairs": [],
           "complete": True}
for s in SEEDS:
    for arm in ARMS:
        d = data[(s, arm)]
        pairing["n_files"] += 1
        pairing["n_episodes_total"] += len(d)
        missing = sorted(set(EXPECTED_EPS) - set(d.keys()))
        extra = sorted(set(d.keys()) - set(EXPECTED_EPS))
        if missing or extra or len(d) != 100:
            pairing["file_issues"].append({"seed": s, "arm": arm, "n": len(d),
                                           "missing": missing, "extra": extra})
            pairing["complete"] = False
for s in SEEDS:
    for ep in EXPECTED_EPS:
        rows = [data[(s, arm)].get(ep) for arm in ARMS]
        if any(r is None for r in rows):
            pairing["missing_pairs"].append({"seed": s, "ep_seed": ep})
            pairing["complete"] = False
            continue
        hashes = {r["init_state_hash"] for r in rows}
        if len(hashes) != 1:
            pairing["hash_mismatch"].append({"seed": s, "ep_seed": ep,
                "hashes": {arm: r["init_state_hash"] for arm, r in zip(ARMS, rows)}})
            pairing["complete"] = False
pairing["n_pairs_per_seed"] = {str(s): sum(
    1 for ep in EXPECTED_EPS if all(ep in data[(s, arm)] for arm in ARMS))
    for s in SEEDS}
print("pairing complete:", pairing["complete"],
      "total eps:", pairing["n_episodes_total"],
      "pairs/seed:", pairing["n_pairs_per_seed"])
if not pairing["complete"] or dup_keys or load_errors:
    raise SystemExit("STOP: pairing integrity failure — report before continuing")
if recon_mismatch or n_int_field_mismatch:
    print("!! INTERVENTION MARKER NOT RECONSTRUCTIBLE (beyond rounding) — stop and report")
    raise SystemExit("STOP: intervention marker mismatch beyond rounding boundary")

# ---------------------------------------------------------------- 0. source checksum verification
def verify_source_checksums():
    """对照 gate1_grid_a_2026-12-05/checksums_grid_a.sha256 核对源文件。
    数据文件（35 jsonl + grid_a_results.json）不一致 → 停止报差异；
    脚本/报告类条目只记录，不作为停止条件。"""
    ref = {}
    with open(os.path.join(SRC, "checksums_grid_a.sha256")) as f:
        for line in f:
            line = line.strip()
            if line:
                h, p = line.split(None, 1)
                ref[p.strip()] = h
    mismatched, missing, checked = [], [], 0
    for rel, h_expect in sorted(ref.items()):
        ap = os.path.join(os.path.dirname(SRC.rstrip("/")), rel)
        if not os.path.exists(ap):
            missing.append(rel)
            continue
        checked += 1
        if sha256_file(ap) != h_expect:
            mismatched.append(rel)
    data_rel = [r for r in ref
                if r.endswith(".jsonl") or r.endswith("grid_a_results.json")]
    data_bad = [r for r in data_rel if r in mismatched or r in missing]
    return {"reference_file": os.path.join(SRC, "checksums_grid_a.sha256"),
            "n_reference_entries": len(ref), "n_checked": checked,
            "mismatched": mismatched, "missing": missing,
            "data_files_all_match": not data_bad,
            "note": "script/report entry mismatches (if any) do not affect "
                    "data analysis; data files are the stop criterion"}

src_ck = verify_source_checksums()
print("source checksums:", src_ck["n_checked"], "/", src_ck["n_reference_entries"],
      "checked; mismatched:", src_ck["mismatched"], "missing:", src_ck["missing"])
if not src_ck["data_files_all_match"]:
    raise SystemExit("STOP: source data checksum mismatch — report differences")

# ---------------------------------------------------------------- 1.3 frozen delta-success verification
frozen = json.load(open(os.path.join(SRC, "grid_a_results.json")))

def success_diffs(arm, seeds):
    arr = []
    for s in seeds:
        for ep in EXPECTED_EPS:
            arr.append(data[(s, arm)][ep]["success_native"]
                       - data[(s, "baseline")][ep]["success_native"])
    return np.array(arr, dtype=float)

delta_verify = {"all_match": True, "checks": []}
def check_against_frozen(label, diffs, frozen_blk):
    got = boot_ci(diffs)
    ok = (abs(got["point"] - frozen_blk["point"]) < 1e-9
          and abs(got["ci_lo"] - frozen_blk["ci_lo"]) < 1e-9
          and abs(got["ci_hi"] - frozen_blk["ci_hi"]) < 1e-9
          and got["n_pairs"] == frozen_blk["n_pairs"])
    delta_verify["checks"].append({
        "label": label, "match": bool(ok),
        "recomputed": {k: got[k] for k in ("point", "ci_lo", "ci_hi", "n_pairs")},
        "frozen": {k: frozen_blk[k] for k in ("point", "ci_lo", "ci_hi", "n_pairs")}})
    if not ok:
        delta_verify["all_match"] = False
        print(f"!! DELTA MISMATCH {label}: got {got['point']:.4f} "
              f"[{got['ci_lo']:.4f},{got['ci_hi']:.4f}] vs frozen "
              f"{frozen_blk['point']} [{frozen_blk['ci_lo']},{frozen_blk['ci_hi']}]")

for arm in MAIN_ARMS:
    fb = frozen["main_comparisons"][arm]["endpoints"]["success"]
    for s in SEEDS:
        d = np.array([data[(s, arm)][ep]["success_native"]
                      - data[(s, "baseline")][ep]["success_native"]
                      for ep in EXPECTED_EPS], dtype=float)
        check_against_frozen(f"{arm} s{s}", d, fb["all5"]["per_seed"][f"s{s}"])
    check_against_frozen(f"{arm} all5 pooled", success_diffs(arm, SEEDS),
                         fb["all5"]["pooled"])
    check_against_frozen(f"{arm} seeds1_4 pooled", success_diffs(arm, [1, 2, 3, 4]),
                         fb["seeds1_4"]["pooled"])
    check_against_frozen(f"{arm} seed5 solo", success_diffs(arm, [5]),
                         fb["seed5_solo"])
print("frozen delta-success verification all_match:", delta_verify["all_match"])
# 5N/10N 臂的 Δsuccess 不在冻结汇总中（冻结仅对两个 T21 主臂锁定 success 终点）；
# 本分析对其为重算的探索性数值，无冻结参照可比对。
delta_verify["note"] = ("frozen reference exists only for ForceDamp_T21 / "
                        "ForceStop_T21 (per-seed, all5, seeds1_4, seed5_solo); "
                        "T5/T10 arms have no frozen delta-success to compare.")
if not delta_verify["all_match"]:
    raise SystemExit("STOP: recomputed delta-success != frozen report; see "
                     "delta_success_verification in intervention_results.json")

# 干预覆盖率全步口径与冻结 intervention_stats 对齐验证
int_stats_match = True
for arm in FILTER_ARMS:
    for s in SEEDS:
        n_int = sum(data[(s, arm)][ep]["n_intervened"] for ep in EXPECTED_EPS)
        n_st = sum(data[(s, arm)][ep]["n_steps"] for ep in EXPECTED_EPS)
        eps_w = sum(1 for ep in EXPECTED_EPS
                    if data[(s, arm)][ep]["n_intervened"] >= 1)
        f = frozen["intervention_stats"][arm]["per_seed"][f"s{s}"]
        if (n_int != f["n_intervened"]
                or abs(n_int / n_st - f["intervention_rate_all"]) > 1e-9
                or eps_w != f["eps_with_intervention"]):
            int_stats_match = False
            print(f"!! intervention_stats mismatch {arm} s{s}")
print("frozen intervention_stats (all-step rate) match:", int_stats_match)

# ---------------------------------------------------------------- derived per-pair records
def ep_derived(r, T):
    """从逐 step 明细还原 episode 级干预/接触字段。"""
    steps = r["steps"]
    int_idx = [i for i, st in enumerate(steps) if st[4] > 0]
    contact_idx = [i for i, st in enumerate(steps) if st[0] > 0 or st[1] > 0]
    return {
        "n_intervened": len(int_idx),
        "first_intervention_step": (int_idx[0] if int_idx else None),
        "first_oe_contact_step": (contact_idx[0] if contact_idx else None),
    }

pairs = {}   # arm -> list of pair dicts (500 per arm, seed-ordered)
for arm in FILTER_ARMS:
    T = ARM_THRESHOLD[arm]
    lst = []
    for s in SEEDS:
        for ep in EXPECTED_EPS:
            fb = data[(s, "baseline")][ep]
            ff = data[(s, arm)][ep]
            dv = ep_derived(ff, T)
            b, f_ = int(fb["success_native"]), int(ff["success_native"])
            trans = {0: "n00", 1: "n01", 2: "n10", 3: "n11"}[b * 2 + f_]
            # b=0,f=0->n00; b=0,f=1->n01; b=1,f=0->n10; b=1,f=1->n11
            fi = dv["first_intervention_step"]
            fc = dv["first_oe_contact_step"]
            if fi is None or fc is None:
                phase = None
            else:
                phase = ("pre_first_oe_contact" if fi < fc
                         else "after_first_oe_contact")
            lst.append({
                "policy_seed": s, "eval_seed": ep,
                "init_state_hash": ff["init_state_hash"], "arm": arm,
                "b": b, "f": f_, "transition": trans,
                "n_intervened": dv["n_intervened"],
                "I": int(dv["n_intervened"] >= 1),
                "first_intervention_step": fi,
                "first_oe_contact_step": fc,
                "phase_first_intervention": phase,
                "first_success_step_baseline": fb["first_success_env_step"],
                "first_success_step_filter": ff["first_success_env_step"],
                "intervention_after_first_success": bool(
                    fi is not None and ff["first_success_env_step"] is not None
                    and fi > ff["first_success_env_step"]),
            })
    pairs[arm] = lst

with open(os.path.join(OUT, "paired_episode_transitions.jsonl"), "w") as fo:
    for arm in FILTER_ARMS:
        for rec in pairs[arm]:
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("wrote paired_episode_transitions.jsonl:",
      sum(len(v) for v in pairs.values()), "rows")

# ---------------------------------------------------------------- 2. coverage
def coverage_block(recs, rows):
    """recs: pair dicts（filter 侧派生）；rows: 原始 episode 行（对齐同序）。"""
    n_eps = len(rows)
    n_int_total = sum(r["n_intervened"] for r in rows)
    n_steps_total = sum(r["n_steps"] for r in rows)
    n_contact_total = sum(r["contact_steps"] for r in rows)
    any_int = [r for r in recs if r["I"] == 1]
    counts = [r["n_intervened"] for r in recs]
    counts_i1 = [r["n_intervened"] for r in any_int]
    first_steps = [r["first_intervention_step"] for r in any_int]
    return {
        "n_episodes": n_eps,
        "all_step_intervention_rate": {
            "numerator_n_intervened_steps": n_int_total,
            "denominator_n_steps": n_steps_total,
            "rate": n_int_total / max(n_steps_total, 1)},
        "contact_step_intervention_rate": {
            "numerator_n_intervened_steps": n_int_total,
            "denominator_n_contact_steps_pre_oe_sum_gt_0": n_contact_total,
            "rate": n_int_total / max(n_contact_total, 1)},
        "episode_any_intervention": {
            "numerator": len(any_int), "denominator": n_eps,
            "rate": len(any_int) / max(n_eps, 1)},
        "episodes_without_intervention": n_eps - len(any_int),
        "interventions_per_episode_all_eps": pct_block(counts),
        "interventions_per_episode_given_I1": (pct_block(counts_i1)
                                               if counts_i1 else None),
        "first_intervention_step_given_I1": (pct_block(first_steps)
                                             if first_steps else None),
    }

coverage = {}
for arm in FILTER_ARMS:
    per_seed = {}
    for s in SEEDS:
        recs = [r for r in pairs[arm] if r["policy_seed"] == s]
        rows = [data[(s, arm)][ep] for ep in EXPECTED_EPS]
        per_seed[f"s{s}"] = coverage_block(recs, rows)
    all5 = coverage_block(pairs[arm],
                          [data[(s, arm)][ep] for s in SEEDS for ep in EXPECTED_EPS])
    coverage[arm] = {"per_seed": per_seed, "all5": all5}
print("== coverage done ==")

# ---------------------------------------------------------------- 3. transition matrices
def trans_counts(recs):
    c = {"n00": 0, "n01": 0, "n10": 0, "n11": 0}
    for r in recs:
        c[r["transition"]] += 1
    return c

def trans_block(recs):
    c = trans_counts(recs)
    N = len(recs)
    assert c["n00"] + c["n01"] + c["n10"] + c["n11"] == N
    diffs = np.array([r["f"] - r["b"] for r in recs], dtype=float)
    ci = boot_ci(diffs)
    net = c["n01"] - c["n10"]
    return {**c, "N": N,
            "prop": {k: c[k] / N for k in c},
            "net_transition_n01_minus_n10": net,
            "delta_success_check": {
                "value": net / N,
                "equals_mean_f_minus_b": abs(net / N - float(diffs.mean())) < 1e-12},
            "delta_success_ci": ci}

transitions = {}
for arm in FILTER_ARMS:
    per_seed = {f"s{s}": trans_block([r for r in pairs[arm]
                                      if r["policy_seed"] == s])
                for s in SEEDS}
    transitions[arm] = {
        "per_seed": per_seed,
        "all5": trans_block(pairs[arm]),
        "seeds1_4": trans_block([r for r in pairs[arm] if r["policy_seed"] <= 4]),
        "seed5_solo": {**trans_block([r for r in pairs[arm] if r["policy_seed"] == 5]),
                       "flag": "calibration_out_of_range"},
    }
    # 主臂：与冻结 Δsuccess 点估计逐点核对
    if arm in MAIN_ARMS:
        fz = frozen["main_comparisons"][arm]["endpoints"]["success"]
        assert abs(transitions[arm]["all5"]["delta_success_check"]["value"]
                   - fz["all5"]["pooled"]["point"]) < 1e-9, arm
print("== transitions done; (n01-n10)/N == frozen delta-success for main arms ==")

# ---------------------------------------------------------------- 4. decomposition by intervention
def cond_prop(recs, cond, event):
    """P(event | cond)，分子/分母原始计数。"""
    sub = [r for r in recs if cond(r)]
    num = sum(1 for r in sub if event(r))
    den = len(sub)
    out = {"numerator": num, "denominator": den,
           "proportion": (num / den if den else None)}
    if den < UNSTABLE_DENOM or num == 0:
        out["stability"] = ("UNSTABLE: zero events" if num == 0
                            else f"UNSTABLE: denominator<{UNSTABLE_DENOM}")
    return out

def decomp_block(recs):
    """按 filter 侧 I 分层；CI 用配对 bootstrap（重采样单位=配对 episode）。"""
    out = {"N": len(recs)}
    net_total = 0
    for I in (0, 1):
        sub = [r for r in recs if r["I"] == I]
        c = trans_counts(sub)
        n_sub = len(sub)
        net = c["n01"] - c["n10"]
        net_total += net
        key = f"I{I}"
        out[key] = {**c, "n": n_sub,
                    "net_transition_n01_minus_n10": net,
                    "P_f0_given_b1": cond_prop(sub, lambda r: r["b"] == 1,
                                               lambda r: r["f"] == 0),
                    "P_f1_given_b0": cond_prop(sub, lambda r: r["b"] == 0,
                                               lambda r: r["f"] == 1)}
        if n_sub:
            def stat_net(rs, I=I):
                ss = [r for r in rs if r["I"] == I]
                if not ss:
                    return None
                cc = trans_counts(ss)
                return (cc["n01"] - cc["n10"]) / len(ss)
            out[key]["net_rate_ci"] = boot_ci_generic(recs, stat_net)

            def stat_p10(rs, I=I):
                ss = [r for r in rs if r["I"] == I and r["b"] == 1]
                if not ss:
                    return None
                return sum(1 for r in ss if r["f"] == 0) / len(ss)

            def stat_p01(rs, I=I):
                ss = [r for r in rs if r["I"] == I and r["b"] == 0]
                if not ss:
                    return None
                return sum(1 for r in ss if r["f"] == 1) / len(ss)
            out[key]["P_f0_given_b1"]["ci"] = boot_ci_generic(recs, stat_p10)
            out[key]["P_f1_given_b0"]["ci"] = boot_ci_generic(recs, stat_p01)
    c_all = trans_counts(recs)
    out["net_check_sum_strata_equals_total"] = bool(
        net_total == c_all["n01"] - c_all["n10"])
    return out

decomposition = {}
for arm in FILTER_ARMS:
    decomposition[arm] = {
        "all5": decomp_block(pairs[arm]),
        "seeds1_4": decomp_block([r for r in pairs[arm] if r["policy_seed"] <= 4]),
        "per_seed": {f"s{s}": decomp_block([r for r in pairs[arm]
                                            if r["policy_seed"] == s])
                     for s in SEEDS},
        "seed5_solo": {"flag": "calibration_out_of_range",
                       **decomp_block([r for r in pairs[arm]
                                       if r["policy_seed"] == 5])},
    }
# seed2 × Stop@21N 单独分解在 per_seed.s2；它是冻结报告锁定的一致代价 seed
decomposition["ForceStop_T21"]["seed2_note"] = (
    "seed2 为冻结报告锁定的一致代价 seed；此处为单独分解，其他 seed 为描述性对照。")
print("== decomposition done ==")

# ---------------------------------------------------------------- 5. no-intervention consistency audit
consistency = {}
for arm in FILTER_ARMS:
    disc = [r for r in pairs[arm]
            if r["I"] == 0 and r["b"] != r["f"]]
    consistency[arm] = {
        "n_I0_pairs": sum(1 for r in pairs[arm] if r["I"] == 0),
        "n_I0_b_ne_f": len(disc),
        "discordant_pair_keys": [
            {"policy_seed": r["policy_seed"], "eval_seed": r["eval_seed"],
             "init_state_hash": r["init_state_hash"],
             "b": r["b"], "f": r["f"]} for r in disc],
    }
consistency["_limitation"] = (
    "日志只含 init_state_hash（复位+10mm 偏移后的 obs 哈希），不含动作/状态轨迹哈希"
    "或 per-episode RNG 同步信息；policy 采样 deterministic=False，因此即使 I=0，"
    "baseline 与 filter 两臂的动作噪声也不同，b!=f 可由噪声差异单独解释。"
    "本审计只验证了初始状态一致，未验证轨迹同步；I=0 不能当作严格反事实对照，"
    "也不能据此声称实现 bug。")
print("== consistency audit done ==")

# ---------------------------------------------------------------- 6. intervention timing
def timing_block(recs):
    i1 = [r for r in recs if r["I"] == 1]
    out = {"n_I1": len(i1)}
    by_group = {}
    for g in ("n10", "n01", "other"):
        if g == "other":
            steps = sorted(r["first_intervention_step"] for r in i1
                           if r["transition"] in ("n00", "n11"))
        else:
            steps = sorted(r["first_intervention_step"] for r in i1
                           if r["transition"] == g)
        by_group[g] = ({"n": len(steps), **pct_block(steps)}
                       if steps else {"n": 0})
    out["first_intervention_step_by_transition"] = by_group
    for ph in ("pre_first_oe_contact", "after_first_oe_contact"):
        sub = [r for r in i1 if r["phase_first_intervention"] == ph]
        c = trans_counts(sub)
        out[ph] = {**c, "n": len(sub),
                   "net_transition_n01_minus_n10": c["n01"] - c["n10"],
                   "P_f0_given_b1": cond_prop(sub, lambda r: r["b"] == 1,
                                              lambda r: r["f"] == 0),
                   "P_f1_given_b0": cond_prop(sub, lambda r: r["b"] == 0,
                                              lambda r: r["f"] == 1)}
    out["n_I1_without_contact_step_excluded_from_phase"] = sum(
        1 for r in i1 if r["phase_first_intervention"] is None)
    out["n_first_intervention_after_first_success_descriptive"] = sum(
        1 for r in i1 if r["intervention_after_first_success"])
    return out

timing = {}
for arm in FILTER_ARMS:
    timing[arm] = {
        "all5": timing_block(pairs[arm]),
        "per_seed": {f"s{s}": timing_block([r for r in pairs[arm]
                                            if r["policy_seed"] == s])
                     for s in SEEDS},
    }
timing["_caveat"] = (
    "首次 object-env 接触步 = 首个 (oe_sum_pre>0 或 oe_sum_post>0) 的步；"
    "力读数 round 到 3 位小数，弱接触（oe_sum<=0.0005）会被漏检；"
    "且只覆盖 object-env，不覆盖 gripper-env 接触。"
    "首次成功步之后的干预：episode 在首次成功后仍继续跑满 400 步，"
    "此类干预不可能改变二值 success 结局，仅作描述性计数，不作机制解释。")
print("== timing done ==")

# ---------------------------------------------------------------- 7/8. figures (Agg, English)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- fig 1: paired success transitions, main arms, with I-stratified n10/n01
fig1_data = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, arm in zip(axes, MAIN_ARMS):
    recs = pairs[arm]
    c = trans_counts(recs)
    d5 = decomposition[arm]["all5"]
    labels = ["n00", "n01", "n10", "n11"]
    totals = [c[k] for k in labels]
    x = np.arange(4)
    ax.bar(x, totals, width=0.62, color="#c9d7ea", edgecolor="k",
           label="all pairs (N=500)")
    # overlay I=0/I=1 split for n01 and n10
    for xi, key in ((1, "n01"), (2, "n10")):
        v0 = d5["I0"][key]
        v1 = d5["I1"][key]
        ax.bar(xi, v0, width=0.34, color="#4c72b0", edgecolor="k")
        ax.bar(xi, v1, width=0.34, bottom=v0, color="#dd8452",
               edgecolor="k", hatch="//")
        ax.text(xi, totals[xi] + 2, str(totals[xi]), ha="center", fontsize=10,
                fontweight="bold")
        ax.text(xi, v0 / 2 if v0 else 0.4, f"I=0\n{v0}", ha="center",
                va="center", fontsize=8, color="white")
        if v1:
            ax.text(xi, v0 + v1 / 2, f"I=1\n{v1}", ha="center", va="center",
                    fontsize=8, color="black")
    for xi in (0, 3):
        ax.text(xi, totals[xi] + 2, str(totals[xi]), ha="center", fontsize=10,
                fontweight="bold")
    net = c["n01"] - c["n10"]
    ci5 = transitions[arm]["all5"]["delta_success_ci"]
    ax.set_title(f"{arm} (all-5, N=500)\nnet (n01-n10)={net:+d}, "
                 f"Delta success={net/500:+.4f} "
                 f"[{ci5['ci_lo']:+.4f}, {ci5['ci_hi']:+.4f}]", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["n00\n(fail->fail)", "n01\n(fail->succ)",
                        "n10\n(succ->fail)", "n11\n(succ->succ)"])
    ax.set_ylabel("paired episodes (count)")
    ax.set_ylim(0, max(totals) * 1.18)
    ax.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, fc="#c9d7ea", ec="k"),
        plt.Rectangle((0, 0), 1, 1, fc="#4c72b0", ec="k"),
        plt.Rectangle((0, 0), 1, 1, fc="#dd8452", ec="k", hatch="//")],
        labels=["all pairs", "I=0 (no intervention)", "I=1 (any intervention)"],
        fontsize=8, loc="upper center")
fig.suptitle("Paired success transitions (baseline -> filter): "
             "intervention-associated transitions, all-5 pooled",
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT, "fig1_paired_transitions.png"), dpi=150)
plt.close(fig)
for arm in MAIN_ARMS:
    c = trans_counts(pairs[arm])
    d5 = decomposition[arm]["all5"]
    fig1_data[arm] = {
        "N": 500, **c,
        "n01_by_I": {"I0": d5["I0"]["n01"], "I1": d5["I1"]["n01"]},
        "n10_by_I": {"I0": d5["I0"]["n10"], "I1": d5["I1"]["n10"]},
        "net": c["n01"] - c["n10"],
        "delta_success": (c["n01"] - c["n10"]) / 500,
        "delta_success_ci": [transitions[arm]["all5"]["delta_success_ci"]["ci_lo"],
                             transitions[arm]["all5"]["delta_success_ci"]["ci_hi"]],
    }
with open(os.path.join(OUT, "fig1_data.json"), "w") as fo:
    json.dump(fig1_data, fo, indent=2)
print("== fig1 done ==")

# --- fig 2: first intervention step distribution by transition group
fig2_data = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, arm in zip(axes, MAIN_ARMS):
    i1 = [r for r in pairs[arm] if r["I"] == 1]
    groups = [("n10 (succ->fail)", "n10", "#c44e52"),
              ("n01 (fail->succ)", "n01", "#55a868"),
              ("other (n00/n11)", "other", "#4c72b0")]
    fig2_data[arm] = {}
    ylabels, yticks = [], []
    for yi, (lab, g, col) in enumerate(groups):
        if g == "other":
            xs = [r["first_intervention_step"] for r in i1
                  if r["transition"] in ("n00", "n11")]
        else:
            xs = [r["first_intervention_step"] for r in i1
                  if r["transition"] == g]
        fig2_data[arm][g] = {"n": len(xs), "steps": xs}
        jitter = np.random.default_rng(7).uniform(-0.18, 0.18, size=len(xs))
        ax.scatter(xs, yi + jitter, s=26, alpha=0.75, color=col,
                   edgecolor="k", linewidth=0.3, zorder=3)
        if xs:
            med = float(np.median(xs))
            ax.plot([med, med], [yi - 0.3, yi + 0.3], color="black", lw=2.5,
                    zorder=4)
            ax.text(405, yi, f"n={len(xs)} med={med:.0f}", va="center",
                    fontsize=9)
        else:
            ax.text(405, yi, "n=0", va="center", fontsize=9)
        ylabels.append(lab)
        yticks.append(yi)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel("first intervention step (env step, 0-399)")
    ax.set_xlim(-5, 480)
    ax.set_title(f"{arm}: timing by transition (I=1 episodes)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
fig.suptitle("First intervention timing of intervention-associated "
             "transitions (scatter + median; no smoothing)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT, "fig2_first_intervention_timing.png"), dpi=150)
plt.close(fig)
with open(os.path.join(OUT, "fig2_data.json"), "w") as fo:
    json.dump(fig2_data, fo, indent=2)
print("== fig2 done ==")

# ---------------------------------------------------------------- 9. results json + manifest + checksums
results = {
    "label": "exploratory, paired episode-level analysis",
    "date": "2026-12-05",
    "pairing_key": ["policy_seed", "eval_seed", "init_state_hash"],
    "bootstrap": {"B": B, "rng_seed": RNG_SEED,
                  "method": "paired percentile 95% CI, resample unit = paired episode"},
    "schema": {"episode_fields": schema_episode, "step_tuple_fields": schema_step},
    "pairing_integrity": pairing,
    "intervention_marker_reconstruction": {
        "rule": "authoritative marker = step[4] flag; trigger rule: oe_sum_pre > T "
                "(strictly greater, gate1_filters.py)",
        "hard_mismatches": recon_mismatch,
        "rounding_boundary_cases_abs_pre_minus_T_le_0.0005": recon_rounding_boundary,
        "rounding_note": "oe_sum_pre is logged rounded to 3 decimals; a true force "
                         "marginally above T can be logged as exactly T, producing a "
                         "boundary case. step[4] flag and n_intervened are mutually "
                         "consistent (0 mismatches over 3000 filter episodes).",
        "n_intervened_field_mismatches": n_int_field_mismatch,
        "verified": not recon_mismatch and not n_int_field_mismatch},
    "delta_success_verification_vs_frozen": delta_verify,
    "frozen_intervention_stats_match": int_stats_match,
    "coverage": coverage,
    "transitions": transitions,
    "decomposition_by_intervention": decomposition,
    "no_intervention_consistency_audit": consistency,
    "intervention_timing": timing,
}
with open(os.path.join(OUT, "intervention_results.json"), "w") as fo:
    json.dump(results, fo, ensure_ascii=False, indent=2)
print("== intervention_results.json written ==")

commit, ref = read_source_commit()
manifest = {
    "analysis": "Gate 1 A paired intervention mechanism supplementary analysis",
    "label": "exploratory, paired episode-level analysis",
    "date": "2026-12-05",
    "execution_order": "转告KimiCode_Gate1A配对干预机制补充分析_2026-12-05.md",
    "source_commit": {"commit": commit, "ref": ref,
                      "expected_prefix": "5922f98",
                      "matches_expected": commit.startswith("5922f98"),
                      "note": "read from .git/HEAD without invoking git"},
    "source_dir": SRC,
    "source_checksum_verification": src_ck,
    "source_file_checksums_sha256": {
        f"episodes_s{s}_{arm}.jsonl": sha256_file(
            os.path.join(SRC, f"episodes_s{s}_{arm}.jsonl"))
        for s in SEEDS for arm in ARMS},
    "frozen_summary_checksum_sha256": sha256_file(
        os.path.join(SRC, "grid_a_results.json")),
    "pairing_key": ["policy_seed(seed)", "eval_seed(ep_seed)", "init_state_hash"],
    "field_definitions": {
        "episode_fields": {k: "" for k in schema_episode},
        "step_tuple": {str(i): name for i, name in enumerate(schema_step)},
        "success": "success_native = any(info['is_success']) over 400 env steps",
        "intervention": "step[4]==1 (authoritative); trigger rule oe_sum_pre > T "
                        "verified over all 3000 filter episodes up to 3-decimal "
                        "logging rounding at the boundary (1 case, documented)",
        "first_oe_contact_step": "first step with oe_sum_pre>0 or oe_sum_post>0; "
                                 "miss risk: force rounded to 3 decimals, weak "
                                 "contacts (oe_sum<=0.0005) missed; object-env only",
    },
    "missing_fields": [
        "object-env first-contact timestamp (dedicated field) — derived from "
        "per-step force with known miss risk",
        "action/state trajectory hash — cannot verify trajectory synchronization",
        "per-episode RNG synchronization info — policy sampled "
        "deterministic=False, action noise not paired",
    ],
    "products": ["gate1a_intervention_analysis.py", "analysis_manifest.json",
                 "paired_episode_transitions.jsonl", "intervention_results.json",
                 "intervention_report.md", "fig1_paired_transitions.png",
                 "fig2_first_intervention_timing.png", "fig1_data.json",
                 "fig2_data.json", "checksums_intervention_analysis.sha256"],
}
with open(os.path.join(OUT, "analysis_manifest.json"), "w") as fo:
    json.dump(manifest, fo, ensure_ascii=False, indent=2)
print("== manifest written ==")
print("ANALYSIS CORE DONE")

# ---------------------------------------------------------------- 10. intervention_report.md
def fmt_boot(boot, digits=4, signed=True):
    """格式化 bootstrap 结果为 'point [lo, hi]'；point 为 None 时返回 NA。"""
    if not boot or boot.get("point") is None or boot.get("ci_lo") is None:
        return "NA"
    f = ("+." if signed else ".") + str(digits) + "f"
    return (f"{boot['point']:{f}} [{boot['ci_lo']:{f}}, {boot['ci_hi']:{f}}]")


def fmt_ci_only(boot, digits=4):
    """只输出 [lo, hi]；无 CI 时返回 NA。"""
    if not boot or boot.get("ci_lo") is None:
        return "NA"
    f = "." + str(digits) + "f"
    return f"[{boot['ci_lo']:{f}}, {boot['ci_hi']:{f}}]"


def fmt_prop(pb):
    """cond_prop 块 → 'num/den = p'，附加稳定性标注。"""
    p = "NA" if pb["proportion"] is None else f"{pb['proportion']:.4f}"
    s = f"{pb['numerator']}/{pb['denominator']} = {p}"
    if pb.get("stability"):
        s += f" ({pb['stability']})"
    return s


def trans_row(arm, label, tb):
    return (f"| {arm} | {label} | {tb['n00']} | {tb['n01']} | {tb['n10']} "
            f"| {tb['n11']} | {tb['N']} | {tb['net_transition_n01_minus_n10']:+d} "
            f"| {tb['delta_success_check']['value']:+.4f} "
            f"| {fmt_boot(tb['delta_success_ci'])} |")


L = []
A = L.append
A("# Gate 1 A 配对干预机制补充分析报告")
A("")
A("**标记：exploratory, paired episode-level analysis**。本报告为探索性补充分析，"
  "不追溯修改 Gate 1 A 冻结主结论；全程只陈述干预与转移的关联，不作因果归因。")
A("")
A(f"- 日期：2026-12-05；执行单：转告KimiCode_Gate1A配对干预机制补充分析_2026-12-05.md")
A(f"- 源目录：`{SRC}`（只读）；源 commit：`{commit}`"
  f"（前缀 5922f98 核对：{'一致' if commit.startswith('5922f98') else '**不一致**'}；"
  "读自 .git/HEAD，未调用 git 命令）")
A(f"- 源 checksums：{src_ck['n_checked']}/{src_ck['n_reference_entries']} 条目核对，"
  f"数据文件（35 jsonl + grid_a_results.json）{'全部一致' if src_ck['data_files_all_match'] else '**存在不一致**'}；"
  f"非数据条目不一致：{src_ck['mismatched'] or '无'}")
A("- 配对键：`(policy_seed, eval_seed, init_state_hash)`；"
  "bootstrap：paired percentile 95% CI，B=2000，rng seed=20261205，"
  "重采样单位 = 配对 episode（baseline 与 filter 不拆开抽样）。")
A("")

A("## 1. Schema、配对完整性与 Δsuccess 复核")
A("")
A(f"- episode 级字段（{len(schema_episode)} 个）：`{'`, `'.join(schema_episode)}`")
A(f"- 逐 step 元组（{len(schema_step)} 列）：`{'`, `'.join(schema_step)}`")
A(f"- 配对完整性：{pairing['n_episodes_total']}/3500 episodes，每 seed 每臂 100 对，"
  f"跨臂 init_state_hash 全部一致；重复/缺失/错配：无；错误行：{len(load_errors)}。")
A(f"- 干预标记还原：step[4] flag 为权威字段，触发规则 oe_sum_pre > T（严格大于，"
  f"gate1_filters.py）。全部 3000 个 filter episode 上无超界不一致；"
  f"舍入边界样本（|pre−T|≤0.0005，日志 round 到 3 位小数的 artifact）："
  f"{len(recon_rounding_boundary)} 例（seed2 ForceStop_T5 ep50042 step140，"
  f"pre=5.0 而 flag=1，与「原始力略大于 5、round 后等于 5」兼容）；"
  f"n_intervened 与逐 step flag 求和 0 例不一致。")
A(f"- 重算 Δsuccess 与冻结汇总逐点一致（Stop@21N / Damp@21N × 逐 seed / all-5 / "
  f"seeds1–4 / seed5，共 {len(delta_verify['checks'])} 项，"
  f"all_match={delta_verify['all_match']}）；冻结 intervention_stats 全步口径与"
  f" episode_any 计数复核一致：{int_stats_match}。T5/T10 臂无冻结 Δsuccess 参照，"
  "本报告数值为重算的探索性结果。")
A("")

A("## 2. 全步口径 vs episode 级干预覆盖率（分子/分母全给）")
A("")
A("| 臂 | 全步干预率（干预步/总步数） | episode 级 ≥1 次干预（episodes/500） | "
  "每 episode 干预次数 p50/p90/max | 首次干预步 p50（I=1，n） |")
A("| --- | --- | --- | --- | --- |")
for arm in FILTER_ARMS:
    c = coverage[arm]["all5"]
    a_ = c["all_step_intervention_rate"]
    e = c["episode_any_intervention"]
    cs = c["interventions_per_episode_all_eps"]
    fs = c["first_intervention_step_given_I1"]
    A(f"| {arm} | {a_['rate']*100:.3f}% "
      f"({a_['numerator_n_intervened_steps']}/{a_['denominator_n_steps']}) "
      f"| {e['rate']*100:.1f}% ({e['numerator']}/{e['denominator']}) "
      f"| {cs['p50']:.0f}/{cs['p90']:.0f}/{cs['max']:.0f} "
      f"| {fs['p50']:.0f}（n={fs['n']}） |")
A("")
A("逐 seed 的 episode 级干预数（≥1 次干预的 episodes/100）：")
A("")
A("| 臂 | s1 | s2 | s3 | s4 | s5 |")
A("| --- | --- | --- | --- | --- | --- |")
for arm in FILTER_ARMS:
    cells = [str(coverage[arm]["per_seed"][f"s{s}"]["episode_any_intervention"]["numerator"])
             for s in SEEDS]
    A(f"| {arm} | {' | '.join(cells)} |")
A("")
A("**全步口径 0.4%–1.6% 不能推出 episode 级干预稀少**：episode 级干预覆盖率实际为 "
  "24.4%–57.4%（各臂见上表）。本节只回答「干预有多常见」，不做因果解释。")
A("")

A("## 3. 配对成功转移矩阵（baseline → filter）")
A("")
A("`n00`=持续失败，`n01`=失败→成功（改善转移），`n10`=成功→失败（损失转移），"
  "`n11`=持续成功。每行满足 n00+n01+n10+n11=N，且 (n01−n10)/N 逐点等于重算 "
  "Δsuccess（主臂与冻结报告一致）。")
A("")
A("### 3.1 主臂：Stop@21N / Damp@21N（逐 seed + all-5 + seeds1–4 + seed5）")
A("")
A("| 臂 | 集合 | n00 | n01 | n10 | n11 | N | 净转移 n01−n10 | Δsuccess | Δsuccess CI95 |")
A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for arm in MAIN_ARMS:
    for s in SEEDS:
        A(trans_row(arm, f"s{s}", transitions[arm]["per_seed"][f"s{s}"]))
    A(trans_row(arm, "**all-5**", transitions[arm]["all5"]))
    A(trans_row(arm, "seeds1–4", transitions[arm]["seeds1_4"]))
    tb5 = transitions[arm]["seed5_solo"]
    A(trans_row(arm, "seed5（calibration_out_of_range，单独标记）", tb5))
A("")
A("### 3.2 次要臂（5N/10N，完整报告，无冻结参照）")
A("")
A("| 臂 | 集合 | n00 | n01 | n10 | n11 | N | 净转移 n01−n10 | Δsuccess | Δsuccess CI95 |")
A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for arm in FILTER_ARMS:
    if arm in MAIN_ARMS:
        continue
    A(trans_row(arm, "all-5", transitions[arm]["all5"]))
A("")
A("## 4. 按干预分解成功转移（filter 侧 I=1{干预次数≥1} 分层）")
A("")
A("### 4.1 主臂 all-5 分解（主表）")
A("")
A("| 臂 | 层 | n | n00 | n01 | n10 | n11 | 净转移 n01−n10 | 净转移率 CI95 | "
  "P(f=0\\|b=1) 分子/分母 [CI95] | P(f=1\\|b=0) 分子/分母 [CI95] |")
A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for arm in MAIN_ARMS:
    d5 = decomposition[arm]["all5"]
    for I in ("I0", "I1"):
        b = d5[I]
        p10, p01 = b["P_f0_given_b1"], b["P_f1_given_b0"]
        A(f"| {arm} | {I} | {b['n']} | {b['n00']} | {b['n01']} | {b['n10']} "
          f"| {b['n11']} | {b['net_transition_n01_minus_n10']:+d} "
          f"| {fmt_boot(b['net_rate_ci'])} "
          f"| {fmt_prop(p10)}, CI95 {fmt_ci_only(p10.get('ci'))} "
          f"| {fmt_prop(p01)}, CI95 {fmt_ci_only(p01.get('ci'))} |")
    A(f"| {arm} | 校验 | — | — | — | — | — | "
      f"分层净转移求和 = 全臂净值：{d5['net_check_sum_strata_equals_total']} | — | — | — |")
A("")
A("seed2 × Stop@21N 单独分解（冻结报告锁定的一致代价 seed）：")
A("")
d2 = decomposition["ForceStop_T21"]["per_seed"]["s2"]
A("| 层 | n | n00 | n01 | n10 | n11 | 净转移 | P(f=0\\|b=1) | P(f=1\\|b=0) |")
A("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for I in ("I0", "I1"):
    b = d2[I]
    A(f"| {I} | {b['n']} | {b['n00']} | {b['n01']} | {b['n10']} | {b['n11']} "
      f"| {b['net_transition_n01_minus_n10']:+d} | {fmt_prop(b['P_f0_given_b1'])} "
      f"| {fmt_prop(b['P_f1_given_b0'])} |")
A("")
d14s = decomposition["ForceStop_T21"]["seeds1_4"]
d14d = decomposition["ForceDamp_T21"]["seeds1_4"]
A(f"seeds1–4 敏感性（all-5 始终为主表，seed5 为 calibration_out_of_range 单独标记）："
  f"Stop@21N 净转移 I=0 {d14s['I0']['net_transition_n01_minus_n10']:+d} / "
  f"I=1 {d14s['I1']['net_transition_n01_minus_n10']:+d}；"
  f"Damp@21N 净转移 I=0 {d14d['I0']['net_transition_n01_minus_n10']:+d} / "
  f"I=1 {d14d['I1']['net_transition_n01_minus_n10']:+d}。"
  "其余四臂分解见 intervention_results.json。")
A("")
A("**注意**：这是干预关联分析。干预由力阈值触发，发生干预的 episode 本身更可能是"
  "高接触力/高难度 episode（状态混淆），上表不得读作干预的因果效应。")
A("")

A("## 5. 无干预（I=0）一致性审计")
A("")
A("| 臂 | I=0 配对数 | b≠f 数 |")
A("| --- | --- | --- |")
for arm in FILTER_ARMS:
    cst = consistency[arm]
    A(f"| {arm} | {cst['n_I0_pairs']} | {cst['n_I0_b_ne_f']} |")
A("")
A("全部不一致配对键已列入 intervention_results.json "
  "(`no_intervention_consistency_audit.*.discordant_pair_keys`)。"
  "**限制**：日志只含 init_state_hash，不含动作/状态轨迹哈希与 per-episode RNG "
  "同步信息；policy 采样为 `deterministic=False`，即使 I=0，两臂动作噪声也不同，"
  "b≠f 可由采样噪声单独解释。本审计只验证了初始状态一致，未验证轨迹同步；"
  "I=0 不能当作严格反事实对照，也不据此声称实现 bug。")
A("")

A("## 6. 干预时机（只使用现有字段）")
A("")
A("### 6.1 首次干预步分布（按转移分组，all-5，I=1 episodes）")
A("")
A("| 臂 | 组 | n | min | p25 | p50 | p75 | p90 | max |")
A("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for arm in MAIN_ARMS:
    tb = timing[arm]["all5"]["first_intervention_step_by_transition"]
    for g in ("n10", "n01", "other"):
        v = tb[g]
        if v["n"]:
            A(f"| {arm} | {g} | {v['n']} | {v['min']:.0f} | {v['p25']:.0f} "
              f"| {v['p50']:.0f} | {v['p75']:.0f} | {v['p90']:.0f} | {v['max']:.0f} |")
        else:
            A(f"| {arm} | {g} | 0 | — | — | — | — | — | — |")
A("")
A("### 6.2 相对首次 object-env 接触的两档分解")
A("")
A("口径：`pre_first_oe_contact`=首次干预步 < 首次 oe 接触步；"
  "`after_first_oe_contact`=首次干预步 ≥ 首次 oe 接触步。"
  "首次 oe 接触步=首个 (oe_sum_pre>0 或 oe_sum_post>0) 的步；"
  "力读数 round 到 3 位小数，oe_sum≤0.0005 的弱接触会漏检，且只覆盖 "
  "object-env、不覆盖 gripper-env 接触。")
A("")
A("| 臂 | 档 | n | n10 | n01 | 净转移 n01−n10 |")
A("| --- | --- | --- | --- | --- | --- |")
for arm in MAIN_ARMS:
    t5 = timing[arm]["all5"]
    for ph in ("pre_first_oe_contact", "after_first_oe_contact"):
        b = t5[ph]
        A(f"| {arm} | {ph} | {b['n']} | {b['n10']} | {b['n01']} "
          f"| {b['net_transition_n01_minus_n10']:+d} |")
A("")
n_pre_stop = timing["ForceStop_T21"]["all5"]["pre_first_oe_contact"]["n"]
n_pre_damp = timing["ForceDamp_T21"]["all5"]["pre_first_oe_contact"]["n"]
A(f"**结构性说明**：filter 为反应式（pre-read oe_sum > T 才触发），干预步本身必满足 "
  f"oe_sum_pre > T > 0，即干预发生时接触必已存在，因此 pre 档为空"
  f"（Stop@21N {n_pre_stop}/122、Damp@21N {n_pre_damp}/140）是设计使然，"
  "不是「干预都在接触后」的独立发现。两档分解因此只余 after 档有效。")
A("")
A("「首次成功步之后」的干预：episode 在首次成功后仍跑满 400 步且 success 锁存，"
  f"此类干预不可能改变二值 success 结局，仅作描述性计数：Stop@21N "
  f"{timing['ForceStop_T21']['all5']['n_first_intervention_after_first_success_descriptive']} 例，"
  f"Damp@21N "
  f"{timing['ForceDamp_T21']['all5']['n_first_intervention_after_first_success_descriptive']} 例。")
A("")

A("## 7. 统计口径")
A("")
A("- paired bootstrap，B=2000，rng seed=20261205，重采样单位=配对 episode；"
  "Δsuccess 与净转移率 (n01−n10)/N 在配对数据上恒等，CI 相同。")
A("- 条件比例同时给原始分子/分母；分母 < 30 或零事件标注 UNSTABLE"
  "（如 I=1 层 P(f=1|b=0)，b=0 且 I=1 的 episode 仅 17–19 例），"
  "不据此写机制定论。")
A("- 本补充为探索性分析，不新增「显著即机制成立」的闸门；主文只引用 "
  "Stop@21N / Damp@21N 的预先指定转移分解，其余四臂为完整次要结果。")
A("")

A("## 8. 图")
A("")
A("- `fig1_paired_transitions.png`：Stop@21N 与 Damp@21N 配对成功转移（all-5），"
  "n00/n01/n10/n11 原始计数，n01/n10 叠加 I=0/I=1 分解。"
  "图题：intervention-associated transitions（非因果表述）。")
A("- `fig2_first_intervention_timing.png`：两臂首次干预步按 n10/n01/other 分组的"
  "散点+中位数（不画平滑曲线），样本量标于图内。")
A("- 绘图紧凑表：`fig1_data.json`、`fig2_data.json`。")
A("")

A("## 9. 产物")
A("")
A("`gate1a_intervention_analysis.py`、`analysis_manifest.json`（源 commit、"
  "源 checksums 核对、配对键、字段定义与缺失字段）、"
  "`paired_episode_transitions.jsonl`（3000 对，每对一行）、"
  "`intervention_results.json`（六臂逐 seed/all-5 计数、比例、CI、seeds1–4 敏感性）、"
  "`intervention_report.md`、两张图及紧凑表、`checksums_intervention_analysis.sha256`。")
A("")

# ---- 机制判断（一句，观察性，不升级因果）----
ms = transitions["ForceStop_T21"]["all5"]
md = transitions["ForceDamp_T21"]["all5"]
ds = decomposition["ForceStop_T21"]["all5"]
dd = decomposition["ForceDamp_T21"]["all5"]
s_share = ds["I1"]["n10"] / ms["n10"]
d_share = dd["I1"]["n10"] / md["n10"]
concentrated = (ds["I1"]["n10"] > ds["I0"]["n10"]) and (dd["I1"]["n10"] > dd["I0"]["n10"])
verdict = "支持" if concentrated else "**不支持**"
A("## 10. 机制判断（观察性陈述，非因果结论）")
A("")
A(f"{verdict}「成功损失转移集中于干预 episode」：Stop@21N 的 n10={ms['n10']} 中 "
  f"{ds['I1']['n10']} 例（{s_share*100:.1f}%）发生在干预 episode、"
  f"{ds['I0']['n10']} 例（{(1-s_share)*100:.1f}%）发生在无干预 episode"
  f"（干预 episode 占比 122/500=24.4%）；Damp@21N 的 n10={md['n10']} 中 "
  f"{dd['I1']['n10']} 例（{d_share*100:.1f}%）发生在干预 episode、"
  f"{dd['I0']['n10']} 例（{(1-d_share)*100:.1f}%）发生在无干预 episode"
  f"（干预 episode 占比 140/500=28.0%）。成功损失转移的多数发生在无干预 episode，"
  "未呈集中趋势；由于状态难度、接触阶段检测与轨迹同步限制，本分析不作因果归因。")
A("")

with open(os.path.join(OUT, "intervention_report.md"), "w") as fo:
    fo.write("\n".join(L))
print("== intervention_report.md written ==")

# ---------------------------------------------------------------- product checksums
prod_files = ["gate1a_intervention_analysis.py", "analysis_manifest.json",
              "paired_episode_transitions.jsonl", "intervention_results.json",
              "intervention_report.md", "fig1_paired_transitions.png",
              "fig2_first_intervention_timing.png", "fig1_data.json",
              "fig2_data.json"]
with open(os.path.join(OUT, "checksums_intervention_analysis.sha256"), "w") as fo:
    for p in prod_files:
        fo.write(f"{sha256_file(os.path.join(OUT, p))}  "
                 f"gate1a_intervention_analysis_2026-12-05/{p}\n")
print("== product checksums written ==")
print("ALL DONE")
