#!/usr/bin/env python3
"""执行单 04：接触组再分析与安全指标冻结（纯离线 CPU 后处理，不重跑 rollout，不训练）。
读 formal_reeval_96w_2026-12-02/episodes_*.jsonl 的逐接触原始数据，产出：
- contact_pair_census_2026-12-02.csv
- contact_geom_names.txt
- formal_episode_metrics_contactgroups_2026-12-02.csv
- contactgroup_analysis_2026-12-02.md

分组规则（依据环境模型 geom 名称实测，不硬编码猜测）：
- gripper: 名称以 'gripper0' 开头的 geom（finger1/2_collision, finger1/2_pad_collision, hand_collision）
- obj（被操作物体）: SquareNut_g0..g4（碰撞 geom；_visual 不参与碰撞）
- roundnut: RoundNut_g0..g8（桌上干扰物，非被操作目标）
- peg: 无名 geom（geom_id2name=None；模型中仅 peg1/peg2 两个 body 的 geom 无名 → null 必为 peg）
- env: table_collision / floor / mount0_*_col（桌、地、机械臂底座）
- robot: robot0_*_collision
组定义：
- gripper_object = gripper × obj
- object_environment = obj × (peg ∪ env)；其中 obj×peg 为主指标候选子组（插入接触），obj×env(table/floor/mount) 仅诊断
- other = 其余全部（含 gripper×peg、obj×roundnut、gripper×roundnut、robot 自碰等）
"""
import os, json, glob, csv, math
import numpy as np
from collections import defaultdict
from array import array

OUT = "formal_reeval_96w_2026-12-02"
DT = 0.05
FIXED_THR = [10, 20, 30, 40, 50]

def gkind(g):
    if g is None:
        return 'peg'
    if g.startswith('gripper0'):
        return 'gripper'
    if g.startswith('SquareNut'):
        return 'obj'
    if g.startswith('RoundNut'):
        return 'roundnut'
    if g in ('table_collision', 'floor') or g.startswith('mount0'):
        return 'env'
    if g.startswith('robot0'):
        return 'robot'
    return 'othergeom'

def group_of(g1, g2):
    k = tuple(sorted((gkind(g1), gkind(g2))))
    if k == ('gripper', 'obj'):
        return 'gripper_object'
    if k == ('obj', 'peg'):
        return 'object_env_peg'
    if k == ('env', 'obj'):
        return 'object_env_env'
    return 'other'

GROUP_LABEL = {'gripper_object': 'gripper-object', 'object_env_peg': 'object-environment(peg)',
               'object_env_env': 'object-environment(table/floor/mount)', 'other': 'other'}

# ===== Pass 1: census + episode 组指标 =====
pair_steps = defaultdict(int)          # (g1,g2) -> 非零力底层步数
pair_eps = defaultdict(set)            # (g1,g2) -> episode id 集合
pair_entries = defaultdict(int)        # 含零力的总条目数
pair_forces = defaultdict(lambda: array('f'))   # 非零力范数
pair_steps_by_method = defaultdict(lambda: defaultdict(int))
episodes = []   # 每条 episode 的指标 dict + 序列

files = sorted(glob.glob(f"{OUT}/episodes_*.jsonl"))
for fp in files:
    with open(fp) as f:
        for line in f:
            r = json.loads(line)
            eid = f"{r['method']}_s{r['seed_no']}_e{r['ep_seed']}"
            m = r['method']
            # 每底层步各组标量
            go_sum = []; go_ms = []          # gripper-object
            oe_sum = []; oe_ms = []          # object-environment (peg+env 合并)
            oep_sum = []; oep_ms = []        # object-environment 仅 peg
            oeenv_sum = []                   # obj×env 诊断
            old_sg = []; old_ms = []
            for c in r['chunks']:
                for s in c['steps']:
                    acc = defaultdict(float)
                    acc_ms = defaultdict(float)
                    sg = ms = 0.0
                    for ct in s['contacts']:
                        g1, g2 = ct[0], ct[1]
                        fn = math.sqrt(ct[2] * ct[2] + ct[3] * ct[3] + ct[4] * ct[4])
                        key = (str(g1), str(g2))
                        pair_entries[key] += 1
                        if fn <= 1e-9:
                            continue
                        pair_steps[key] += 1
                        pair_eps[key].add(eid)
                        pair_forces[key].append(fn)
                        pair_steps_by_method[key][m] += 1
                        grp = group_of(g1, g2)
                        acc[grp] += fn
                        if fn > acc_ms[grp]:
                            acc_ms[grp] = fn
                        # 旧口径（gripper0 相关全部接触）
                        if gkind(g1) == 'gripper' or gkind(g2) == 'gripper':
                            sg += fn
                            if fn > ms:
                                ms = fn
                    go_sum.append(acc['gripper_object']); go_ms.append(acc_ms['gripper_object'])
                    oe = acc['object_env_peg'] + acc['object_env_env']
                    oe_sum.append(oe); oe_ms.append(max(acc_ms['object_env_peg'], acc_ms['object_env_env']))
                    oep_sum.append(acc['object_env_peg']); oep_ms.append(acc_ms['object_env_peg'])
                    oeenv_sum.append(acc['object_env_env'])
                    old_sg.append(sg); old_ms.append(ms)
            go_sum = np.array(go_sum); go_ms = np.array(go_ms)
            oe_sum = np.array(oe_sum); oe_ms = np.array(oe_ms)
            oep_sum = np.array(oep_sum)
            oep_ms = np.array(oep_ms)
            oeenv_sum = np.array(oeenv_sum)
            old_sg = np.array(old_sg); old_ms = np.array(old_ms)
            def agg(x):
                c = x[x > 0]
                return {"peak": float(x.max()), "contact_mean": float(c.mean()) if len(c) else 0.0,
                        "fti": float(x.sum()) * DT, "contact_steps": int((x > 0).sum())}
            episodes.append({
                "episode_id": eid, "method": m, "training_seed": r['seed_no'], "eval_seed": r['ep_seed'],
                "init_state_hash": r.get('init_state_hash'), "success_native": r.get('success_native'),
                "success_proxy": r.get('success_proxy'), "ep_len_chunks": r.get('ep_len_chunks'),
                "go": agg(go_sum), "go_ms_peak": float(go_ms.max()),
                "oe": agg(oe_sum), "oe_ms_peak": float(oe_ms.max()),
                "oep": agg(oep_sum), "oep_ms_peak": float(oep_ms.max()),
                "oeenv": agg(oeenv_sum),
                "old_sg": agg(old_sg), "old_ms_peak": float(old_ms.max()),
                "oe_sum_series": oe_sum,   # 供阈值后处理
            })
    print(f"[pass1] {os.path.basename(fp)} done, episodes={len(episodes)}", flush=True)

assert len(episodes) == 2000

# ===== census CSV =====
def q(a, p):
    return float(np.percentile(np.asarray(a), p)) if len(a) else 0.0

census_rows = []
for (g1, g2), forces in sorted(pair_forces.items(), key=lambda kv: -kv[1].__len__()):
    arr = np.asarray(forces)
    grp = GROUP_LABEL[group_of(None if g1 == 'None' else g1, None if g2 == 'None' else g2)]
    census_rows.append({
        "geom1": g1, "geom2": g2, "group": grp,
        "n_episodes": len(pair_eps[(g1, g2)]),
        "n_steps_nonzero": pair_steps[(g1, g2)],
        "n_entries_total": pair_entries[(g1, g2)],
        "force_median": round(q(arr, 50), 3), "p75": round(q(arr, 75), 3), "p90": round(q(arr, 90), 3),
        "p95": round(q(arr, 95), 3), "p99": round(q(arr, 99), 3), "max": round(float(arr.max()), 3),
        "steps_baseline": pair_steps_by_method[(g1, g2)].get('baseline', 0),
        "steps_fixed_force_penalty": pair_steps_by_method[(g1, g2)].get('fixed_force_penalty', 0),
        "classification_basis": f"gkind({g1})={gkind(None if g1=='None' else g1)}, gkind({g2})={gkind(None if g2=='None' else g2)}",
    })
with open("contact_pair_census_2026-12-02.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(census_rows[0].keys()))
    w.writeheader(); w.writerows(census_rows)
print(f"[census] {len(census_rows)} pairs")

# ===== 阈值（baseline object-environment 非零步分布分位数 + 固定候选） =====
base_oe_nonzero = np.concatenate([e["oe_sum_series"][e["oe_sum_series"] > 0]
                                  for e in episodes if e['method'] == 'baseline'])
quant = {p: round(float(np.percentile(base_oe_nonzero, p)), 3) for p in [50, 75, 90, 95, 99]}
print("[thresholds] baseline oe nonzero quantiles:", quant)
CAND_THR = [("q50", quant[50]), ("q75", quant[75]), ("q90", quant[90]), ("q95", quant[95]), ("q99", quant[99])] + \
           [(f"f{t}", float(t)) for t in FIXED_THR]

# ===== episode 级新指标 CSV =====
base_fields = ["episode_id", "method", "training_seed", "eval_seed", "init_state_hash",
               "success_native", "success_proxy", "ep_len_chunks"]
rows = []
for e in episodes:
    row = {k: e[k] for k in base_fields}
    row.update({
        "gripper_obj_peak": round(e["go"]["peak"], 3),
        "gripper_obj_max_single_peak": round(e["go_ms_peak"], 3),
        "gripper_obj_contact_mean": round(e["go"]["contact_mean"], 3),
        "gripper_obj_fti": round(e["go"]["fti"], 3),
        "object_env_sum_norms_peak": round(e["oe"]["peak"], 3),
        "object_env_max_single_peak": round(e["oe_ms_peak"], 3),
        "object_env_contact_mean": round(e["oe"]["contact_mean"], 3),
        "object_env_fti": round(e["oe"]["fti"], 3),
        "object_env_contact_steps": e["oe"]["contact_steps"],
        "object_env_peg_sum_norms_peak": round(e["oep"]["peak"], 3),
        "object_env_peg_max_single_peak": round(e["oep_ms_peak"], 3),
        "object_env_peg_fti": round(e["oep"]["fti"], 3),
        "object_env_peg_contact_steps": e["oep"]["contact_steps"],
        "object_env_envonly_sum_norms_peak": round(e["oeenv"]["peak"], 3),
        "object_env_envonly_fti": round(e["oeenv"]["fti"], 3),
        "old_sg_peak": round(e["old_sg"]["peak"], 3),
        "old_ms_peak": round(e["old_ms_peak"], 3),
    })
    s = e["oe_sum_series"]
    for name, thr in CAND_THR:
        row[f"steprate_oe_{name}"] = round(float((s > thr).mean()), 6)
        row[f"epflag_oe_{name}"] = int((s > thr).any())
    rows.append(row)
with open("formal_episode_metrics_contactgroups_2026-12-02.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"[metrics] {len(rows)} rows")

# ===== §六 交叉验证 =====
old = {}
with open("formal_episode_metrics.csv") as f:
    for row in csv.DictReader(f):
        old[row["episode_id"]] = row
xv = []
mismatch = 0
for e in episodes:
    o = old.get(e["episode_id"])
    if o is None or o["init_state_hash"] != e["init_state_hash"] or \
       int(o["success_native"]) != int(e["success_native"]) or int(o["ep_len_chunks"]) != int(e["ep_len_chunks"]):
        mismatch += 1
xv.append(f"逐条 hash/success/长度 与原 compact CSV 比对: mismatch={mismatch}/2000")
go_peaks = np.array([e["go"]["peak"] for e in episodes])
sg_peaks = np.array([e["old_sg"]["peak"] for e in episodes])
oe_has_grip = any(gkind(g1) == 'gripper' or gkind(g2) == 'gripper'
                  for (g1, g2), _ in pair_forces.items()
                  if group_of(None if g1 == 'None' else g1, None if g2 == 'None' else g2) in ('object_env_peg', 'object_env_env'))
xv.append(f"object-environment 组混入 gripper 接触对: {oe_has_grip}（应为 False）")
eq = np.isclose(go_peaks, sg_peaks).mean()
corr = float(np.corrcoef(go_peaks, sg_peaks)[0, 1])
xv.append(f"gripper-object peak vs 旧 sum_norms_grip peak: 完全相等比例={eq:.4f}, corr={corr:.4f}, "
          f"mean(go-sg)={float((go_peaks - sg_peaks).mean()):+.3f}, mean|diff|={float(np.abs(go_peaks - sg_peaks).mean()):.3f}")
for x in xv:
    print("[xval]", x)

# ===== Pass 2: 配对统计 + 分层 bootstrap + seed 级 t CI =====
rng = np.random.default_rng(20261203)
METRICS = [("success_native", "success"), ("go.peak", "gripper_obj_peak"), ("go_ms_peak", "gripper_obj_ms_peak"),
           ("oe.peak", "object_env_sum_peak"), ("oe_ms_peak", "object_env_ms_peak"),
           ("oe.fti", "object_env_fti"), ("oep.peak", "object_env_peg_sum_peak"),
           ("oe.contact_steps", "object_env_contact_steps"), ("old_sg.peak", "old_sg_peak")]

def val(e, path):
    cur = e
    for p in path.split('.'):
        cur = cur[p]
    return float(cur)

by = defaultdict(dict)   # (method,seed) -> {ep_seed: episode}
for e in episodes:
    by[(e['method'], e['training_seed'])][e['eval_seed']] = e

stats = []
for path, label in METRICS:
    per_seed = {}
    for s in range(1, 6):
        bmap = by[('baseline', s)]; fmap = by[('fixed_force_penalty', s)]
        common = sorted(set(bmap) & set(fmap))
        diffs = np.array([val(fmap[ep], path) - val(bmap[ep], path) for ep in common])
        per_seed[s] = (diffs, common)
    d_means = np.array([per_seed[s][0].mean() for s in range(1, 6)])
    grand = float(d_means.mean())
    # seed 级 t CI
    tcrit = 2.776
    t_ci = (grand - tcrit * d_means.std(ddof=1) / math.sqrt(5), grand + tcrit * d_means.std(ddof=1) / math.sqrt(5))
    # 分层 bootstrap：重抽 seed → 重抽 episode（配对）
    boots = []
    for _ in range(2000):
        seed_draw = rng.choice([1, 2, 3, 4, 5], size=5)
        ms_ = []
        for s in seed_draw:
            diffs, common = per_seed[s]
            idx = rng.integers(0, len(diffs), size=len(diffs))
            ms_.append(diffs[idx].mean())
        boots.append(np.mean(ms_))
    b_ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    # 方法绝对水平（描述性）
    abs_b = float(np.mean([np.mean([val(e, path) for e in by[('baseline', s)].values()]) for s in range(1, 6)]))
    abs_f = float(np.mean([np.mean([val(e, path) for e in by[('fixed_force_penalty', s)].values()]) for s in range(1, 6)]))
    stats.append({"metric": label, "baseline_mean": abs_b, "ffp_mean": abs_f,
                  "paired_diff_mean": grand, "seed_t_CI": t_ci, "hier_boot_CI": b_ci,
                  "per_seed_diff": {s: float(per_seed[s][0].mean()) for s in range(1, 6)}})

# 成功/失败 episode 分布
sf = {}
for m in ['baseline', 'fixed_force_penalty']:
    for succ in [0, 1]:
        sel = [e for e in episodes if e['method'] == m and e['success_native'] == succ]
        sf[(m, succ)] = {
            "n": len(sel),
            "oe_peak_median": round(float(np.median([e["oe"]["peak"] for e in sel])), 3) if sel else None,
            "oe_peak_p90": round(float(np.percentile([e["oe"]["peak"] for e in sel], 90)), 3) if sel else None,
            "oep_peak_median": round(float(np.median([e["oep"]["peak"] for e in sel])), 3) if sel else None,
            "go_peak_median": round(float(np.median([e["go"]["peak"] for e in sel])), 3) if sel else None,
        }

json.dump({"stats": stats, "success_split": {f"{m}_{s}": v for (m, s), v in sf.items()},
           "baseline_oe_quantiles": quant, "xval": xv},
          open("contactgroup_stats.json", "w"), ensure_ascii=False, indent=2)
print("[pass2] stats done")
