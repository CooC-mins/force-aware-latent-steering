#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KIMI_integrity_audit.py — 响应 DeepSeek 审查问题1/问题4（2026-12-12）。

只读审计，不修改任何数据文件：
A. episodes_*.jsonl 逐行完整性：ep_seed 覆盖/去重/六臂配对对齐/字段有限性
   （7101 M2 eval + W1 7202/7303/7404 六臂；W2 四臂 80600-80699）。
   7505 训练中，不在审计范围。
B. provenance：eval 记录内 ckpt_final_sha256 与磁盘 ckpt 实算哈希、m3_manifest 三方核对。
C. m3_manifest 全量条目哈希重算校验。
输出：deepseek_audit/KIMI_integrity_audit_2026-12-12.json
"""
import os, json, hashlib, math

ROOT = "/data/coding/dsrl"
M3 = "m3_gap_distill_2026-12-10"
OUT = os.path.join(ROOT, M3, "w1", "deepseek_audit", "KIMI_integrity_audit_2026-12-12.json")

RUNS = [
    {"train_seed": 7101, "block": (80100, 80199),
     "dir": "m2_steer_comply_2026-12-09/eval",
     "ckpt": {"steer_comply": "m2_steer_comply_2026-12-09/ckpt_final_steer_comply.pt",
              "blind_steer": "m2_steer_comply_2026-12-09/ckpt_final_blind_steer.pt"}},
] + [
    {"train_seed": s, "block": (b0, b0 + 99),
     "dir": f"{M3}/w1/eval_s{s}",
     "ckpt": {"steer_comply": f"{M3}/w1/s{s}/ckpt_final_steer_comply.pt",
              "blind_steer": f"{M3}/w1/s{s}/ckpt_final_blind_steer.pt"}}
    for s, b0 in [(7202, 80200), (7303, 80300), (7404, 80400)]
]
ARMS_W1 = ["baseline", "stop21", "damp21", "adm15", "blind_steer", "steer_comply"]
W2 = {"dir": f"{M3}/w2", "block": (80600, 80699),
      "files": {"distilled_ps1": "episodes_distilled_ps1.jsonl",
                "distilled_all141": "episodes_distilled_all141.jsonl",
                "steer_comply": "episodes_steer_comply.jsonl",
                "baseline": "episodes_s1_baseline.jsonl"}}


def sha256_of(path, _buf=1024 * 1024 * 8):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_buf), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_jsonl(path, lo, hi):
    """返回 (ok, detail)。逐行解析，核 ep_seed 集合、字段有限性。"""
    exp = set(range(lo, hi + 1))
    seen, dup, bad = set(), [], []
    n = 0
    ckpt_hashes = set()
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            n += 1
            try:
                r = json.loads(line)
            except Exception as e:
                bad.append(f"L{i}: json error {e}")
                continue
            s = r.get("ep_seed")
            if s in seen:
                dup.append(s)
            seen.add(s)
            if not isinstance(r.get("success"), bool):
                bad.append(f"L{i}: success not bool")
            for k in ("oe_fti", "oe_ms_peak"):
                v = r.get(k)
                if v is None or not (isinstance(v, (int, float)) and math.isfinite(v)):
                    bad.append(f"L{i}: {k}={v!r} non-finite")
            if "ckpt_final_sha256" in r:
                ckpt_hashes.add(r["ckpt_final_sha256"])
    missing = sorted(exp - seen)
    extra = sorted(s for s in (seen - exp) if s is not None)
    ok = not (missing or extra or dup or bad)
    return ok, {"lines": n, "unique_seeds": len(seen), "missing": missing[:5],
                "extra": extra[:5], "dup": dup[:5], "bad": bad[:5],
                "ckpt_sha256_set": sorted(ckpt_hashes)}, seen


def main():
    rep = {"created": "2026-12-12", "auditor": "Kimi Code (read-only)",
           "scope": "7101 + W1 s7202/s7303/s7404 六臂; W2 四臂; manifest 全量哈希",
           "A_jsonl": {}, "B_provenance": {}, "C_manifest": {}, "all_ok": True}

    # A: W1 runs 六臂
    for run in RUNS:
        ts, (lo, hi) = run["train_seed"], run["block"]
        entry, seed_sets = {}, {}
        for arm in ARMS_W1:
            fn = f"episodes_{arm}.jsonl" if arm in ("blind_steer", "steer_comply") \
                else f"episodes_s1_{arm}.jsonl"
            p = os.path.join(ROOT, run["dir"], fn)
            if not os.path.exists(p):
                entry[arm] = {"ok": False, "detail": "MISSING FILE"}
                rep["all_ok"] = False
                continue
            ok, detail, seen = audit_jsonl(p, lo, hi)
            entry[arm] = {"ok": ok, **{k: v for k, v in detail.items() if v or k in ("lines", "unique_seeds")}}
            seed_sets[arm] = seen
            rep["all_ok"] &= ok
        sets = list(seed_sets.values())
        aligned = all(s == sets[0] for s in sets[1:]) if sets else False
        entry["_six_arm_alignment"] = aligned
        rep["all_ok"] &= aligned
        rep["A_jsonl"][str(ts)] = entry

        # B: provenance — 训练臂记录内哈希 vs 磁盘实算
        prov = {}
        for arm in ("steer_comply", "blind_steer"):
            d = entry.get(arm, {})
            rec_hashes = d.get("ckpt_sha256_set") or []
            cp = os.path.join(ROOT, run["ckpt"][arm])
            disk = sha256_of(cp) if os.path.exists(cp) else None
            prov[arm] = {"record_sha256": rec_hashes,
                         "record_unique": len(rec_hashes) == 1,
                         "disk_sha256": disk,
                         "match": bool(rec_hashes) and len(rec_hashes) == 1 and rec_hashes[0] == disk}
            rep["all_ok"] &= prov[arm]["match"]
        rep["B_provenance"][str(ts)] = prov

    # A2: W2 四臂
    w2e, w2sets = {}, {}
    lo, hi = W2["block"]
    for arm, fn in W2["files"].items():
        p = os.path.join(ROOT, W2["dir"], fn)
        if not os.path.exists(p):
            w2e[arm] = {"ok": False, "detail": "MISSING FILE"}
            rep["all_ok"] = False
            continue
        ok, detail, seen = audit_jsonl(p, lo, hi)
        w2e[arm] = {"ok": ok, **{k: v for k, v in detail.items() if v or k in ("lines", "unique_seeds")}}
        w2sets[arm] = seen
        rep["all_ok"] &= ok
    sets = list(w2sets.values())
    w2e["_four_arm_alignment"] = all(s == sets[0] for s in sets[1:]) if sets else False
    rep["all_ok"] &= w2e["_four_arm_alignment"]
    rep["A_jsonl"]["w2"] = w2e

    # C: manifest 全量重算
    man = json.load(open(os.path.join(ROOT, M3, "m3_manifest.json")))["files"]
    for rel, meta in sorted(man.items()):
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            rep["C_manifest"][rel] = {"ok": False, "detail": "MISSING"}
            rep["all_ok"] = False
            continue
        h = sha256_of(p)
        ok = (h == meta["sha256"]) and (os.path.getsize(p) == meta["bytes"])
        rep["C_manifest"][rel] = {"ok": ok, **({} if ok else {"got": h, "want": meta["sha256"]})}
        rep["all_ok"] &= ok

    json.dump(rep, open(OUT, "w"), indent=2, ensure_ascii=False)

    # 摘要矩阵
    print("== A. jsonl 完整性（✅=覆盖恰为100 seeds且无重复/无非有限值）==")
    for ts, arms in rep["A_jsonl"].items():
        cells = []
        for k, v in arms.items():
            if k.startswith("_"):
                continue
            cells.append(f"{k.replace('_s1_','')}:{'✅' if v.get('ok') else '❌'}")
        align = [v for k, v in arms.items() if k.startswith("_")]
        print(f"  {ts:>6}: " + " ".join(cells) + f" | 对齐:{'✅' if align and align[0] else '❌'}")
    print("== B. provenance（记录哈希==磁盘哈希）==")
    for ts, prov in rep["B_provenance"].items():
        print(f"  {ts:>6}: " + " ".join(f"{a}:{'✅' if p['match'] else '❌'}" for a, p in prov.items()))
    bad_man = [k for k, v in rep["C_manifest"].items() if not v["ok"]]
    print(f"== C. manifest 重算: {len(man) - len(bad_man)}/{len(man)} ✅" +
          (f"  异常: {bad_man}" if bad_man else ""))
    print(f"ALL_OK = {rep['all_ok']}  ->  {OUT}")


if __name__ == "__main__":
    main()
