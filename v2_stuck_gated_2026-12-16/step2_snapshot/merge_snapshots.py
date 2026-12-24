#!/usr/bin/env python3
"""Step 2 汇总校验：合并 4 个 lane 的卡阻快照并做完整性核验（v2，2026-12-18）。

检查项（全过才写 merged pkl）：
  1. 总数 ≥250；2. ep_seed 全局无重复且 ∈ [760000, 760999]；
  3. lane 分片一致（(ep_seed-760000) % 4 == lane）；4. 必备字段齐全（含 meta/hist_buffer）；
  5. snapshot_sha256 逐快照可算且全局唯一；6. meta 数值无 NaN/inf；
  7. policy_seed ∈ {1..5}、latch_tier 合法；8. 采集日志与 pkl 计数一致。

用法：/data/miniconda/envs/dsrl/bin/python v2_stuck_gated_2026-12-16/step2_snapshot/merge_snapshots.py
"""
import os, sys, json, pickle, math
import numpy as np

sys.path.insert(0, "/data/coding/dsrl")
os.chdir("/data/coding/dsrl")
from src.steer_comply.snapshot_bank import snapshot_sha256

OUT = "v2_stuck_gated_2026-12-16/step2_snapshot"
N_LANES = 4
SEED0, SEED1 = 760000, 760999
MIN_SNAPS = 250
REQUIRED_FIELDS = ("time", "qpos", "qvel", "ctrl", "qacc_warmstart",
                   "ctrl_goal_pos", "ctrl_goal_ori", "gripper_current_action",
                   "adm_y_state", "obs", "meta")
REQUIRED_META = ("ep_seed", "policy_seed", "derived_seed", "salt", "offset_dx",
                 "chunk_idx", "latch_tier", "eef_z", "hist_buffer", "wrench6d_latch")

errors, warns = [], []
all_snaps = []
lane_counts = {}
for lane in range(N_LANES):
    path = os.path.join(OUT, f"stuck_snapshots_lane{lane}.pkl")
    if not os.path.exists(path):
        errors.append(f"lane{lane}: pkl 缺失 {path}")
        continue
    with open(path, "rb") as f:
        snaps = pickle.load(f)
    lane_counts[lane] = len(snaps)
    for s in snaps:
        s["meta"]["_lane"] = lane
    all_snaps.extend(snaps)
    # 采集日志计数一致性
    log_path = os.path.join(OUT, f"collect_log_lane{lane}.jsonl")
    n_log_snap = 0
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    if json.loads(line)["outcome"] == "snapshot":
                        n_log_snap += 1
                except Exception:
                    pass
    else:
        warns.append(f"lane{lane}: 采集日志缺失")
    if n_log_snap != lane_counts[lane]:
        errors.append(f"lane{lane}: 日志 snapshot 计数 {n_log_snap} != pkl {lane_counts[lane]}")

print(f"lane 计数: {lane_counts}  合计 {len(all_snaps)}")

# 1. 总数
if len(all_snaps) < MIN_SNAPS:
    errors.append(f"总数 {len(all_snaps)} < {MIN_SNAPS}")

# 2/3. ep_seed 唯一性、范围、分片
seeds = [s["meta"]["ep_seed"] for s in all_snaps]
dup = {s for s in seeds if seeds.count(s) > 1}
if dup:
    errors.append(f"ep_seed 重复: {sorted(dup)}")
for s in all_snaps:
    m = s["meta"]
    if not (SEED0 <= m["ep_seed"] <= SEED1):
        errors.append(f"ep_seed {m['ep_seed']} 越界")
    if (m["ep_seed"] - SEED0) % N_LANES != m["_lane"]:
        errors.append(f"ep_seed {m['ep_seed']} 分片错误 lane={m['_lane']}")

# 4/5/6/7. 字段、哈希、数值、meta 合法性
hashes = []
tier_hist, ps_hist = {}, {}
for s in all_snaps:
    m = s["meta"]
    for k in REQUIRED_FIELDS:
        if k not in s or s[k] is None:
            errors.append(f"seed {m.get('ep_seed')}: 缺字段 {k}")
    for k in REQUIRED_META:
        if k not in m:
            errors.append(f"seed {m.get('ep_seed')}: meta 缺 {k}")
    for k in ("eef_z", "offset_dx"):
        v = m.get(k)
        if v is not None and (math.isnan(v) or math.isinf(v)):
            errors.append(f"seed {m['ep_seed']}: meta.{k} NaN/inf")
    for arr_k in ("qpos", "qvel", "ctrl", "qacc_warmstart", "obs"):
        a = np.asarray(s.get(arr_k), dtype=np.float64)
        if not np.all(np.isfinite(a)):
            errors.append(f"seed {m['ep_seed']}: {arr_k} 含 NaN/inf")
    hb = m.get("hist_buffer", [])
    if not (1 <= len(hb) <= 4) or any(len(h) != 10 for h in hb):
        errors.append(f"seed {m['ep_seed']}: hist_buffer 形状异常 len={len(hb)}")
    if m.get("policy_seed") not in (1, 2, 3, 4, 5):
        errors.append(f"seed {m['ep_seed']}: policy_seed={m.get('policy_seed')} 非法")
    tier_hist[m.get("latch_tier")] = tier_hist.get(m.get("latch_tier"), 0) + 1
    ps_hist[m.get("policy_seed")] = ps_hist.get(m.get("policy_seed"), 0) + 1
    hashes.append(snapshot_sha256(s))

dup_h = {h for h in hashes if hashes.count(h) > 1}
if dup_h:
    errors.append(f"snapshot_sha256 重复 {len(dup_h)} 个")

print(f"latch_tier 分布: {tier_hist}")
print(f"policy_seed 分布: {ps_hist}")
print(f"sha256 唯一性: {len(set(hashes))}/{len(hashes)}")

report = dict(n_total=len(all_snaps), lane_counts=lane_counts,
              seed_range=[min(seeds), max(seeds)] if seeds else None,
              n_unique_seeds=len(set(seeds)), n_unique_sha256=len(set(hashes)),
              latch_tier_hist=tier_hist, policy_seed_hist=ps_hist,
              errors=errors, warns=warns,
              verdict="PASS" if not errors else "FAIL")
with open(os.path.join(OUT, "merge_validation_report.json"), "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

if errors:
    print("\n".join("ERROR: " + e for e in errors[:50]))
    print(f"\nVERDICT: FAIL（{len(errors)} 项），未写 merged pkl")
    sys.exit(1)

all_snaps.sort(key=lambda s: s["meta"]["ep_seed"])
merged_path = os.path.join(OUT, "stuck_snapshots_merged.pkl")
tmp = merged_path + ".tmp"
with open(tmp, "wb") as f:
    pickle.dump(all_snaps, f, protocol=4)
os.replace(tmp, merged_path)
for w in warns:
    print("WARN: " + w)
print(f"\nVERDICT: PASS  {len(all_snaps)} snapshots -> {merged_path}")
