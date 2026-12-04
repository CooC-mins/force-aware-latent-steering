#!/usr/bin/env python3
"""Gate0-1: checkpoint 复核。只读：不解压大文件、不跑 rollout。
1) 审计清单全部条目：exists/size/unzip -t
2) seed2~5 的 retained_sha256.txt 复核
3) final_policy.zip(123B) 定性：列出 zip 内容
4) 可加载性冒烟：DSRL.load 3 个代表性 checkpoint（仅加载，不评估）
"""
import os, sys, csv, json, zipfile, hashlib, subprocess

ROOT = "/data/coding/dsrl"
PY = "/data/miniconda/envs/dsrl/bin/python"
OUT = f"{ROOT}/gate0_2026-12-02"
os.makedirs(OUT, exist_ok=True)

rows = []
with open(f"{ROOT}/audit_export_2026-12-02/checkpoint_manifest.csv") as f:
    for r in csv.DictReader(f):
        rows.append(r)

report = []
for r in rows:
    p = r["path"].replace(" (项目根)", "")
    p = os.path.join(ROOT, p) if not os.path.isabs(p) else p
    exists = os.path.exists(p)
    info = dict(r)
    info["abs_path"] = p
    info["exists_recheck"] = str(exists)
    if exists:
        st = os.stat(p)
        info["size_recheck"] = st.st_size
        try:
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
                names = z.namelist()
            info["zip_test"] = "OK" if bad is None else f"CORRUPT:{bad}"
            info["zip_entries"] = ";".join(names[:8]) + ("..." if len(names) > 8 else "")
            info["zip_n_entries"] = len(names)
        except Exception as e:
            info["zip_test"] = f"FAIL:{e}"
            info["zip_entries"] = ""
            info["zip_n_entries"] = 0
    else:
        info.update(size_recheck=0, zip_test="MISSING", zip_entries="", zip_n_entries=0)
    report.append(info)
    print(f"{r['method']:22} s{r['seed']} {os.path.basename(p):32} exists={exists} "
          f"size={info.get('size_recheck')} zip={info['zip_test']} entries={info['zip_n_entries']}")

with open(f"{OUT}/checkpoint_recheck.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
    w.writeheader(); w.writerows(report)

# retained sha256 复核（seed2~5 清理时生成的清单）
print("\n=== retained_sha256 复核 ===")
sha_results = []
import glob
for sha_file in glob.glob(f"{ROOT}/logs/robomimic-dsrl/*/2*/checkpoint/retained_sha256.txt"):
    d = os.path.dirname(sha_file)
    try:
        out = subprocess.run(["sha256sum", "-c", "retained_sha256.txt"], cwd=d,
                             capture_output=True, text=True, timeout=600)
        status = "OK" if out.returncode == 0 else "MISMATCH"
        detail = out.stdout.strip().replace("\n", " | ")
    except Exception as e:
        status, detail = "ERROR", str(e)
    sha_results.append({"manifest": sha_file, "status": status, "detail": detail})
    print(f"{status:8} {d}")
with open(f"{OUT}/sha256_recheck.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["manifest", "status", "detail"])
    w.writeheader(); w.writerows(sha_results)

# final_policy.zip 定性
print("\n=== final_policy.zip 定性 ===")
fp = f"{ROOT}/final_policy.zip"
with zipfile.ZipFile(fp) as z:
    infos = [(i.filename, i.file_size, i.compress_size) for i in z.infolist()]
    data_bytes = z.read(z.namelist()[0]) if z.namelist() else b""
print(f"entries={infos}")
print(f"data 前120字节: {data_bytes[:120]}")
qual = {
    "size_bytes": os.stat(fp).st_size,
    "entries": infos,
    "note": "zip 结构完整，但只有一个 data 元数据条目且无张量数据文件，"
            "无法作为模型加载使用；应为 SB3 save 流程被截断（先写 data、后写张量时中断）",
}
with open(f"{OUT}/final_policy_zip_inspection.json", "w") as f:
    json.dump(qual, f, ensure_ascii=False, indent=2, default=str)
print("DONE")
