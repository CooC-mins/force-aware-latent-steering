#!/usr/bin/env python3
"""执行单 03：本地分析包构建。单遍流式读 episodes_*.jsonl，产出：
- formal_episode_metrics.csv（2000 行紧凑指标）
- formal_run_manifest.csv（10 ckpt 清单）
- formal_raw_data_index_2026-12-02.csv（服务器端原始数据索引，含字节偏移）
- morning_check_report.txt（6 项晨检）
- formal_local_analysis_2026-12-02/ 目录 + .tar.gz + .sha256
不修改/删除任何正式结果文件。
"""
import os, json, glob, csv, hashlib, shutil, subprocess
import numpy as np

OUT = "formal_reeval_96w_2026-12-02"
PACK = "formal_local_analysis_2026-12-02"
THRESHOLDS = [250, 300, 350, 400]
DT = 0.05  # control_timestep_s (run_meta.json)
EXPECTED_SEEDS = set(range(50000, 50200))

CKPT_INFO = {}
_m = json.load(open(f"{OUT}/manifest.json"))
for k, v in _m["checkpoints"].items():
    method, seed = k.rsplit("_seed", 1)
    CKPT_INFO[(method, int(seed))] = v["path"]

metrics_rows = []
index_rows = []
morning = []
file_stats = {}   # tag -> {n, errors, seeds}

files = sorted(glob.glob(f"{OUT}/episodes_*.jsonl"))
assert len(files) == 10, files
file_sha = {}
for fp in files:
    file_stats[os.path.basename(fp)] = {"n": 0, "errors": 0, "seeds": set()}
    h = hashlib.sha256()
    with open(fp, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 22), b''):
            h.update(blk)
    file_sha[fp] = h.hexdigest()
    fsize = os.path.getsize(fp)
    with open(fp, 'rb') as f:
        offset = 0
        ep_id = 0
        for line in f:
            ep_id += 1
            r = json.loads(line)
            tag = os.path.basename(fp)
            st = file_stats[tag]
            st["n"] += 1
            st["seeds"].add(r["ep_seed"])
            has_err = "error" in r
            if has_err:
                st["errors"] += 1
            chunks = r.get("chunks", [])
            n_steps = sum(len(c["steps"]) for c in chunks)
            complete = (not has_err) and len(chunks) == r.get("ep_len_chunks") and n_steps == 4 * r.get("ep_len_chunks", -1)
            A = np.array([c["A"] for c in chunks], dtype=float) if chunks else np.zeros(0)
            steps = [s for c in chunks for s in c["steps"]]
            sg = np.array([s["sum_norms_grip"] for s in steps], dtype=float) if steps else np.zeros(0)
            ms = np.array([s["max_single_grip"] for s in steps], dtype=float) if steps else np.zeros(0)
            sg_contact = sg[sg > 0]
            astats = r.get("action_stats") or {}
            row = {
                "episode_id": f"{r['method']}_s{r['seed_no']}_e{r['ep_seed']}",
                "method": r["method"],
                "training_seed": r["seed_no"],
                "checkpoint_path": CKPT_INFO[(r["method"], r["seed_no"])],
                "checkpoint_step": 240000,
                "eval_seed": r["ep_seed"],
                "init_state_hash": r.get("init_state_hash"),
                "success_native": r.get("success_native"),
                "success_proxy": r.get("success_proxy"),
                "ep_len_chunks": r.get("ep_len_chunks"),
                "ep_len_env_steps": 4 * r.get("ep_len_chunks", 0),
                "raw_task_reward": round(float(sum(c["rew"] + 4.0 for c in chunks)), 3) if chunks else None,
                "act_mean_abs": astats.get("mean_abs"),
                "act_std": astats.get("std"),
                "A_peak": round(float(A.max()), 3) if len(A) else None,
                "A_mean": round(float(A.mean()), 3) if len(A) else None,
                "sg_peak": round(float(sg.max()), 3) if len(sg) else None,
                "sg_contact_mean": round(float(sg_contact.mean()), 3) if len(sg_contact) else 0.0,
                "force_time_integral_Ns": round(float(sg.sum()) * DT, 3) if len(sg) else None,
                "ms_peak": round(float(ms.max()), 3) if len(ms) else None,
                "has_error": int(has_err),
                "is_complete": int(complete),
                "raw_jsonl": f"{OUT}/{tag}",
                "byte_offset": offset,
            }
            for t in THRESHOLDS:
                row[f"steprate_A_{t}"] = round(float((A > t).mean()), 5) if len(A) else None
                row[f"epflag_A_{t}"] = int(len(A) and (A > t).any())
                row[f"steprate_sg_{t}"] = round(float((sg > t).mean()), 5) if len(sg) else None
                row[f"epflag_sg_{t}"] = int(len(sg) and (sg > t).any())
                row[f"steprate_ms_{t}"] = round(float((ms > t).mean()), 5) if len(ms) else None
                row[f"epflag_ms_{t}"] = int(len(ms) and (ms > t).any())
            metrics_rows.append(row)
            index_rows.append({
                "episode_id": row["episode_id"], "method": r["method"],
                "training_seed": r["seed_no"], "eval_seed": r["ep_seed"],
                "native_success": r.get("success_native"),
                "peak_contact_force_sg": row["sg_peak"],
                "raw_jsonl": row["raw_jsonl"], "byte_offset": offset,
                "line_bytes": len(line),
                "file_size_bytes": fsize, "file_sha256": file_sha[fp],
            })
            offset += len(line)
    print(f"[done] {fp}: {file_stats[os.path.basename(fp)]['n']} rows", flush=True)

# ===== morning checks =====
morning.append("=== 晨检报告 2026-12-03 ===")
ok_files = all(s["n"] == 200 and len(s["seeds"]) == 200 for s in file_stats.values())
morning.append(f"2. 10 checkpoint × 200 episodes: {'PASS' if ok_files else 'FAIL'} " +
               str({k: v["n"] for k, v in file_stats.items()}))
mis = 0
for s in range(1, 6):
    b = {r["eval_seed"]: r["init_state_hash"] for r in metrics_rows if r["method"] == "baseline" and r["training_seed"] == s}
    f = {r["eval_seed"]: r["init_state_hash"] for r in metrics_rows if r["method"] == "fixed_force_penalty" and r["training_seed"] == s}
    mis += sum(1 for ep in b if b[ep] != f.get(ep))
morning.append(f"3. init-state hash 配对: {mis} 不一致 / 1000 对 → {'PASS' if mis == 0 else 'FAIL'}")
np_diff = [(r["episode_id"], r["success_native"], r["success_proxy"]) for r in metrics_rows
           if r["success_native"] != r["success_proxy"]]
morning.append(f"4. native vs proxy 不一致: {len(np_diff)} 条 {np_diff[:10]}")
n_err = sum(v["errors"] for v in file_stats.values())
n_fail = sum(1 for r in metrics_rows if r["success_native"] == 0)
n_inc = sum(1 for r in metrics_rows if not r["is_complete"])
morning.append(f"5. error rows={n_err}, native 失败 episode={n_fail}（全部保留）, is_complete=0: {n_inc}")
morning.append(f"6. 力数据覆盖全部底层步: {'PASS' if n_inc == 0 else 'FAIL'}（每条 100 chunks + 400 底层步）")
succ = {}
for m in ["baseline", "fixed_force_penalty"]:
    for s in range(1, 6):
        v = [r["success_native"] for r in metrics_rows if r["method"] == m and r["training_seed"] == s]
        succ[(m, s)] = float(np.mean(v))
for m in ["baseline", "fixed_force_penalty"]:
    vals = [succ[(m, s)] for s in range(1, 6)]
    morning.append(f"   {m} native success: " + " ".join(f"s{s}={succ[(m, s)]:.3f}" for s in range(1, 6)) +
                   f" | mean={np.mean(vals):.3f}±{np.std(vals):.3f}")
print("\n".join(morning))

# ===== 写 CSV =====
mfields = list(metrics_rows[0].keys())
with open("formal_episode_metrics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=mfields)
    w.writeheader()
    w.writerows(metrics_rows)

with open("formal_run_manifest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "training_seed", "checkpoint_path", "checkpoint_step", "checkpoint_sha256",
                "episodes_completed", "error_rows", "missing_seeds", "interrupted_runs", "resumed_skipped",
                "retries", "code_manifest_json", "config_yaml", "eval_seeds_range", "eval_seeds_list"])
    for (m, s), path in sorted(CKPT_INFO.items()):
        tag = f"episodes_{m}_seed{s}.jsonl"
        st = file_stats[tag]
        w.writerow([m, s, path, 240000, _m["checkpoints"][f"{m}_seed{s}"]["sha256"],
                    st["n"], st["errors"], len(EXPECTED_SEEDS - st["seeds"]),
                    1 if (m == "baseline" and s == 1) else 0,   # 断点续评实测中断发生在 baseline_seed1
                    16 if (m == "baseline" and s == 1) else 0,
                    0, f"{OUT}/manifest.json", "cfg/robomimic/dsrl_square.yaml",
                    "50000-50199", f"{OUT}/eval_seeds.json"])

ifields = list(index_rows[0].keys())
with open("formal_raw_data_index_2026-12-02.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=ifields)
    w.writeheader()
    w.writerows(index_rows)

# ===== 组装本地分析包 =====
if os.path.exists(PACK):
    shutil.rmtree(PACK)
os.makedirs(f"{PACK}/code_snapshot", exist_ok=True)
os.makedirs(f"{PACK}/logs_excerpt", exist_ok=True)

shutil.copy("formal_episode_metrics.csv", PACK)
shutil.copy("formal_run_manifest.csv", PACK)
for fn in ["formal_summary.md", "completeness_report.json", "eval_seeds.json", "manifest.json",
           "run_meta.json", "success_table.csv", "force_threshold_summary.csv", "checksums.sha256"]:
    shutil.copy(f"{OUT}/{fn}", PACK)
for fn in ["formal_reeval.py", "formal_reeval_summarize.py", "env_utils.py", "utils.py",
           "cfg/robomimic/dsrl_square.yaml"]:
    dst = f"{PACK}/code_snapshot/{os.path.basename(fn)}"
    shutil.copy(fn, dst)
for fn in ["force_audit.md", "pilot_summary.md", "checkpoint_recheck.md", "pilot_v2_check.json"]:
    shutil.copy(f"gate0_2026-12-02/{fn}", PACK)
# 训练日志摘录（每个 seed ×方法 tail -50）
log_map = {
    "baseline_seed1": "logs/square_1m_backup.log", "fixed_force_penalty_seed1": "logs/square_cbf_2026-11-20.log",
    "baseline_seed2": "logs/baseline_seed2_20261122_1447.log", "fixed_force_penalty_seed2": "logs/cbf_seed2_20261122_2312.log",
    "baseline_seed3": "logs/baseline_seed3_20261126_2326.log", "fixed_force_penalty_seed3": "logs/cbf_seed3_20261126_2353.log",
    "baseline_seed4": "logs/baseline_seed4_20261128_1744.log", "fixed_force_penalty_seed4": "logs/cbf_seed4_20261128_1801.log",
    "baseline_seed5": "logs/baseline_seed5_20261130_1118.log", "fixed_force_penalty_seed5": "logs/cbf_seed5_20261130_1136.log",
}
for name, lp in log_map.items():
    if os.path.exists(lp):
        out = subprocess.run(["tail", "-50", lp], capture_output=True, text=True).stdout
        open(f"{PACK}/logs_excerpt/{name}_tail50.txt", "w").write(out)
open(f"{PACK}/morning_check_report.txt", "w").write("\n".join(morning) + "\n")

code_notes = """# CODE_NOTES — 正式重评代码版本与差异说明

- 无 git 仓库；代码版本以 manifest.json 中各文件 SHA-256 为准。
- `formal_reeval.py`：正式重评脚本（评估专用聚合，绕开 ActionChunkWrapper，手动复现其 chunk 语义）；
  训练路径零改动，历史 checkpoint 未动。
- `env_utils.py` / `utils.py`：相对训练时版本有两处 Gate 0 修复（备份为 *.gate0bak）：
  1. env_utils.py `ObservationWrapperRobomimic.reset`：接受顶层 seed kwarg（修复 F1：eval/train env seed 被静默丢弃）；
  2. utils.py `LoggingCallback.evaluate`：success 判定优先原生 `is_success`，回退 reward proxy（修复评估口径）。
  两处修复只影响**评估**，不改变训练 reward/action/done/惩罚行为。
- `dsrl_square.yaml`：正式重评所用配置快照（与训练配置同源）。
"""
open(f"{PACK}/code_snapshot/CODE_NOTES.md", "w").write(code_notes)

n = len(metrics_rows)
readme = f"""# formal_local_analysis_2026-12-02 — 本地分析包 README

正式重评（10 个共同 96 万 checkpoint × 200 episodes = {n} episodes，eval seeds 50000~50199，
deterministic=False，完整 100 chunk 步）的小体积分析包。不含 checkpoint 与逐接触原始数据。

| 文件 | 含义 | 行数/大小 | 缺失 |
|---|---|---|---|
| formal_episode_metrics.csv | 逐 episode 紧凑指标（见表头；raw_task_reward=Σ原始稀疏奖励；act_mean_abs=逐分量动作幅度均值，非向量范数） | {n} 行 | 无 |
| formal_run_manifest.csv | 10 ckpt 清单（路径/SHA-256/完成数/中断续评记录） | 10 行 | 无 |
| formal_summary.md | 描述性汇总（success 表、配对差值、力与阈值汇总、完整性） | - | 无 |
| completeness_report.json | 完整性检查明细 | - | 无 |
| morning_check_report.txt | 6 项晨检结果 | - | 无 |
| eval_seeds.json | 200 个 eval seeds 清单 | - | 无 |
| manifest.json / checksums.sha256 | 代码+配置+ckpt SHA-256 / 输出目录全部文件校验 | - | 无 |
| success_table.csv / force_threshold_summary.csv | success 汇总 / 力与 250/300/350/400 阈值越限率 | - | 无 |
| code_snapshot/ | 重评脚本+env_utils+utils+配置快照+CODE_NOTES.md（Gate 0 差异说明） | - | 无 |
| logs_excerpt/ | 10 个训练 run 的日志尾部摘录（50 行/run） | - | 无 |
| force_audit.md / pilot_summary.md / checkpoint_recheck.md / pilot_v2_check.json | Gate 0 审计与 pilot 复核文档 | - | 无 |

单条 episode 原始数据追溯：用服务器端 `formal_raw_data_index_2026-12-02.csv` 的
(raw_jsonl, byte_offset, line_bytes) 直接定位读取，无需下载全部 ~2.5GB。

协议备注：配对只到初始状态（deterministic=False，策略采样有随机性）；
native success 与旧 reward-proxy 的差异属协议诊断，不作主结果；本包数据不做显著性宣称。
"""
open(f"{PACK}/README.md", "w").write(readme)

subprocess.run(["tar", "czf", f"{PACK}.tar.gz", PACK], check=True)
out = subprocess.run(["sha256sum", f"{PACK}.tar.gz"], capture_output=True, text=True).stdout
open(f"{PACK}.tar.gz.sha256", "w").write(out)
sz = os.path.getsize(f"{PACK}.tar.gz") / 1e6
print(f"\n打包完成: {PACK}.tar.gz = {sz:.1f} MB, episodes={n}")
print(out.strip())
