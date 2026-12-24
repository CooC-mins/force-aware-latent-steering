#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_w1_fingerprint.py — 响应 DeepSeek 复核补充 a（2026-12-12）。

m3_manifest.json 仅覆盖 w1/s7202 + w2。本脚本为 W1 其余 run 补齐同格式指纹：
  7101(M2 eval) / s7303 / s7404 的全部 eval jsonl + ckpt_final + train_summary；
s7202 虽已在 manifest，一并重算以形成单张全 W1 指纹表。
只读计算，输出新文件 m3_gap_distill_2026-12-10/w1/w1_fingerprint_full.json，不改动 m3_manifest。
"""
import os, json, hashlib

ROOT = "/data/coding/dsrl"
M3 = "m3_gap_distill_2026-12-10"
OUT = os.path.join(ROOT, M3, "w1", "w1_fingerprint_full.json")

ARMS6 = ["baseline", "stop21", "damp21", "adm15", "blind_steer", "steer_comply"]
RUNS = [
    ("7101", "m2_steer_comply_2026-12-09/eval", "m2_steer_comply_2026-12-09"),
] + [(str(s), f"{M3}/w1/eval_s{s}", f"{M3}/w1/s{s}") for s in (7202, 7303, 7404)]


def sha256_of(path, _buf=1024 * 1024 * 8):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_buf), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = {}
    missing = []
    for ts, eval_dir, ckpt_dir in RUNS:
        rels = []
        for arm in ARMS6:
            fn = f"episodes_{arm}.jsonl" if arm in ("blind_steer", "steer_comply") \
                else f"episodes_s1_{arm}.jsonl"
            rels.append(f"{eval_dir}/{fn}")
        for arm in ("steer_comply", "blind_steer"):
            rels.append(f"{ckpt_dir}/ckpt_final_{arm}.pt")
            rels.append(f"{ckpt_dir}/train_summary_{arm}.json")
        for rel in rels:
            p = os.path.join(ROOT, rel)
            if not os.path.exists(p):
                missing.append(rel)
                continue
            files[rel] = {"sha256": sha256_of(p), "bytes": os.path.getsize(p)}

    out = {"created": "2026-12-12",
           "scope": "W1 全量指纹：7101(M2 eval) + s7202/s7303/s7404；"
                    "每 run = 6 eval jsonl + 2 ckpt_final + 2 train_summary。"
                    "s7505 完成后由 Kimi 补算追加；w2 指纹见 m3_manifest.json。",
           "note": "与 m3_manifest.json 同格式；s7202 条目为重复计算，用于单表自洽。",
           "missing": missing,
           "files": dict(sorted(files.items()))}
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    n_ok = len(files)
    print(f"hashed {n_ok} files, missing {len(missing)}")
    if missing:
        print("MISSING:", missing)
    # 与 m3_manifest 的 s7202 条目交叉验证一致性
    man = json.load(open(os.path.join(ROOT, M3, "m3_manifest.json")))["files"]
    xchk = [(k, files[k]["sha256"] == man[k]["sha256"]) for k in man if k in files]
    bad = [k for k, ok in xchk if not ok]
    print(f"cross-check vs m3_manifest (s7202 重叠条目): {len(xchk) - len(bad)}/{len(xchk)} consistent"
          + (f"  MISMATCH: {bad}" if bad else ""))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
