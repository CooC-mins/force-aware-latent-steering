#!/usr/bin/env python3
"""生成 audit_export_2026-12-02 的结构化数据（run_registry / eval_points / checkpoint_manifest）。
只读解析原始日志，不修改任何实验文件。"""
import os, re, csv, glob, datetime, shutil

ROOT = "/data/coding/dsrl"
OUT = os.path.join(ROOT, "audit_export_2026-12-02")
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{OUT}/config_snapshot", exist_ok=True)
os.makedirs(f"{OUT}/logs", exist_ok=True)

# ---------------- 正式 run 映射（method, seed, run_dir, source_log） ----------------
R = "logs/robomimic-dsrl"
FORMAL = [
    ("DSRL", "baseline", 1, f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1", "square_1m_backup.log"),
    ("DSRL+CBF(alpha=0.001,F_max=400)", "fixed_force_penalty", 1, f"{R}/robomimic_square_dsrl_2026-11-20_14-02-47_1/2026-11-20_14-02-47_1", "logs/square_cbf_2026-11-20.log"),
    ("DSRL", "baseline", 2, f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2", "logs/baseline_seed2_20261122_1447.log"),
    ("DSRL+CBF(alpha=0.001,F_max=400)", "fixed_force_penalty", 2, f"{R}/robomimic_square_dsrl_2026-11-22_23-12-12_2/2026-11-22_23-12-12_2", "logs/cbf_seed2_20261122_2312.log"),
    ("DSRL", "baseline", 3, f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3", "logs/baseline_seed3_20261126_2326.log"),
    ("DSRL+CBF(alpha=0.001,F_max=400)", "fixed_force_penalty", 3, f"{R}/robomimic_square_dsrl_2026-11-26_23-53-53_3/2026-11-26_23-53-53_3", "logs/cbf_seed3_20261126_2353.log"),
    ("DSRL", "baseline", 4, None, "logs/baseline_seed4_20261128_1744.log"),
    ("DSRL+CBF(alpha=0.001,F_max=400)", "fixed_force_penalty", 4, None, "logs/cbf_seed4_20261128_1801.log"),
    ("DSRL", "baseline", 5, None, "logs/baseline_seed5_20261130_1118.log"),
    ("DSRL+CBF(alpha=0.001,F_max=400)", "fixed_force_penalty", 5, None, "logs/cbf_seed5_20261130_1136.log"),
]
# seed4/5 run_dir 用 config seed + 训练日志名自动定位
def find_run(seed, logname):
    for inner in glob.glob(f"{R}/*/2*/"):
        cfg = os.path.join(inner, ".hydra/config.yaml")
        if not os.path.exists(cfg):
            continue
        m = re.search(r'^seed:\s*(\d+)', open(cfg).read(), re.M)
        if m and int(m.group(1)) == seed and os.path.exists(os.path.join(inner, logname)) \
           and os.path.exists(os.path.join(inner, "checkpoint/final.zip")):
            return inner.rstrip("/")
    return None

FORMAL[6] = FORMAL[6][:3] + (find_run(4, "train_dsrl.log"),) + FORMAL[6][4:]
FORMAL[7] = FORMAL[7][:3] + (find_run(4, "train_dsrl_cbf.log"),) + FORMAL[7][4:]
FORMAL[8] = FORMAL[8][:3] + (find_run(5, "train_dsrl.log"),) + FORMAL[8][4:]
FORMAL[9] = FORMAL[9][:3] + (find_run(5, "train_dsrl_cbf.log"),) + FORMAL[9][4:]
for m, mn, s, rd, _ in FORMAL:
    assert rd, f"run_dir missing for {mn} seed{s}"
    print(f"{mn} seed{s} -> {os.path.basename(rd)}")

EV_RE = re.compile(r"eval success_rate=([0-9.]+), reward=(-?[0-9.]+), timesteps=(\d+)")

def parse_evals(logpath):
    """返回 [(lineno, ts_counter, success, reward, episodes_in_block)]，并统计每块 eval episode 行数。"""
    out, ep_buf = [], 0
    with open(logpath, errors="replace") as f:
        for i, line in enumerate(f, 1):
            if re.search(r"eval episode \d+ at timestep", line):
                ep_buf += 1
            m = EV_RE.search(line)
            if m:
                out.append((i, int(m.group(3)), float(m.group(1)), float(m.group(2)), ep_buf))
                ep_buf = 0
    return out

def cfg_get(cfgpath, key, default="unknown"):
    m = re.search(rf'^{key}:\s*(.+)$', open(cfgpath).read(), re.M) if os.path.exists(cfgpath) else None
    return m.group(1).strip() if m else default

def cfg_env(cfgpath, key):
    m = re.search(rf'^\s+{key}:\s*(\d+)', open(cfgpath).read(), re.M) if os.path.exists(cfgpath) else None
    return m.group(1) if m else "unknown"

registry_rows, eval_rows, ckpt_rows = [], [], []

for method_raw, mn, seed, run_dir, logrel in FORMAL:
    run_id = os.path.basename(run_dir)
    cfg = f"{run_dir}/.hydra/config.yaml"
    logpath = os.path.join(ROOT, logrel)
    evals = parse_evals(logpath)
    n_evals = len(evals)
    final_ts, final_succ = (evals[-1][1], evals[-1][2]) if evals else ("unknown", "unknown")
    # 终止 num_timesteps：SB3 统计表中的 total_timesteps（最后一处）
    last_sb3 = "unknown"
    with open(logpath, errors="replace") as f:
        for line in f:
            m = re.search(r"\|\s*total_timesteps\s*\|\s*(\d+)", line)
            if m: last_sb3 = m.group(1)
    n_envs = cfg_env(cfg, "n_envs"); n_eval = cfg_env(cfg, "n_eval_envs")
    num_evals_cfg = cfg_get(cfg, "num_evals")
    smi = cfg_get(cfg, "save_model_interval")
    ckdir = f"{run_dir}/checkpoint"
    ckpts = sorted(glob.glob(ckdir + "/*.zip"))
    final_zip = os.path.join(ckdir, "final.zip")
    # last checkpoint：final.zip 优先，否则数字最大者
    if os.path.exists(final_zip):
        last_ck, last_ck_exists = final_zip, "yes"
    elif ckpts:
        last_ck = max(ckpts, key=lambda p: int(re.search(r"(\d+)_steps", p).group(1)))
        last_ck_exists = "yes"
    else:
        last_ck, last_ck_exists = "none", "no"
    notes = []
    if seed == 1 and mn == "baseline":
        notes.append("训练至 num_timesteps=350000(140万底层步)，超出 seed2~5 的 340000；save_model_interval=5000；无 final.zip（当时代码无终点保存），末端模型为 ft_policy_340000_steps.zip；另有 final_policy.zip(123B,异常)见 checkpoint_manifest")
        max_steps = "350000 (SB3统计表实证；不在config，当时为代码内置/环境值)"
    elif seed == 1:
        notes.append("短预算特例：训练至 num_timesteps=252800(约101万底层步)，seed2~5 为 340000；save_model_interval=5000；无 final.zip，最后 checkpoint ft_policy_240000_steps.zip")
        max_steps = "252800 (SB3统计表实证)"
    else:
        notes.append(f"save_model_interval={smi}；终点自动保存 final.zip；MAX_SB3_STEPS=340000 由启动脚本环境变量设定(run_multiseed_dual_v2.sh:8)")
        max_steps = "340000 (MAX_SB3_STEPS 环境变量，config无此键)"
    if seed == 3 and mn == "baseline":
        notes.append("run_dir 内同时存在 train_dsrl_cbf.log：首次双路启动同一秒撞目录；cbf seed3 实际 run 为 23-53-53_3")
    registry_rows.append({
        "method_raw": method_raw, "method_normalized": mn, "seed": seed, "run_id": run_id,
        "run_dir": run_dir, "status": "complete",
        "config_path": cfg, "resolved_config_available": "yes",
        "n_envs": n_envs, "n_eval_envs": n_eval,
        "num_evals_or_eval_rounds": f"num_evals={num_evals_cfg}, rounds={evals[0][4] if evals else 'unknown'}",
        "eval_episodes_reported": "200 (代码实证 utils.py:120-140; success_rate均为1/200倍数)",
        "configured_max_steps": max_steps,
        "last_sb3_steps": last_sb3,
        "last_logging_steps": evals[-1][1] if evals else "unknown",
        "last_env_steps": str(int(last_sb3) * 4) if last_sb3 != "unknown" else "not_logged",
        "last_checkpoint_path": last_ck, "last_checkpoint_exists": last_ck_exists,
        "eval_point_count": n_evals,
        "final_eval_step": final_ts, "final_eval_success": final_succ,
        "source_log_path": logrel,
        "notes": " | ".join(notes),
    })
    for ln, ts, succ, rew, epblock in evals:
        sb3 = (ts - 8004) // 4 if ts >= 8004 else 0
        eval_rows.append({
            "method_normalized": mn, "seed": seed, "run_id": run_id,
            "eval_step_raw": ts,
            "step_unit_raw": "LoggingCallback.total_timesteps (counter=8004+16*n_calls)",
            "eval_step_sb3": sb3, "eval_step_logging": ts,
            "eval_step_env": sb3 * 4,  # =16*n_calls，不含 init rollout(32004)，证据见 step_unit_audit.md
            "success_rate": succ, "eval_reward": rew,
            "episodes_reported": "200",
            "source_log_path": logrel, "source_line_or_record": ln,
            "is_final": "yes" if (ln, ts) == (evals[-1][0], evals[-1][1]) else "no",
            "is_common_960k_node": "yes" if sb3 == 240000 else "no",
            "is_common_1352k_node": "yes" if sb3 == 336000 else "no",
        })
    # checkpoint manifest：只收共同预算节点(240000)与最后 checkpoint
    for ck in ckpts:
        m = re.search(r"ft_policy_(\d+)_steps", os.path.basename(ck))
        step = int(m.group(1)) if m else None
        if os.path.basename(ck) == "final.zip":
            step = last_sb3 if last_sb3 != "unknown" else "unknown"
            use = "final reeval"
        elif step == 240000:
            use = "common-budget reeval"
        else:
            use = "historical only"
        if step is None or step == 240000 or os.path.basename(ck) == "final.zip" \
           or (step is not None and int(last_sb3 != "unknown" and step == int(last_sb3))) \
           or step == 340000:
            st = os.stat(ck)
            ckpt_rows.append({
                "method": mn, "seed": seed, "run_id": run_id,
                "checkpoint_step": step if step is not None else "unknown",
                "step_unit": "SB3 num_timesteps" if step is not None else "final(learn终点)",
                "path": ck, "exists": "yes",
                "size_bytes": st.st_size,
                "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%F %T"),
                "suggested_use": use, "sha256": "not_computed",
            })

# seed1 baseline 的 final_policy.zip 异常条目
fp = os.path.join(ROOT, "final_policy.zip")
st = os.stat(fp)
ckpt_rows.append({
    "method": "baseline", "seed": 1, "run_id": "2026-11-17_21-11-19_1",
    "checkpoint_step": "350000(终点,推断)", "step_unit": "SB3 num_timesteps",
    "path": "final_policy.zip (项目根)", "exists": "yes",
    "size_bytes": st.st_size,
    "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%F %T"),
    "suggested_use": "unknown (文件仅123字节，无法容纳模型权重，疑似保存不完整；safety_compare 的0.865来源无法复现，建议用 ft_policy_340000_steps.zip 重新评估)",
    "sha256": "not_computed",
})

# ---------------- 非正式 run（单独列出） ----------------
NONFORMAL = [
    ("2026-11-22_11-09-47_2 / 11-14-28_2 / 11-25-41_2", "fixed_force_penalty(预试)", 2, "failed/preliminary", "冒烟测试 smoke_pipeline.log；n_envs=1；不计入正式结果"),
    ("2026-11-22_14-17-44_2 / 14-19-42_2", "baseline", 2, "failed", "启动即崩（baseline_seed2_20261122_1417/1419.log），正式 run 为 14-47-33_2"),
    ("2026-11-22_23-06-31_2", "fixed_force_penalty", 2, "failed(preliminary)", "冒烟残留(smoke_cbf_seed2.log)，正式 run 为 23-12-12_2"),
    ("2026-11-24_06-27-19_3", "baseline", 3, "incomplete", "Pod重建被kill@2026-11-25 03:10，至 eval 648004；checkpoint ft_policy_80000/160000 保留；按手册§9不可续训"),
    ("2026-11-24_23-04-29_3", "fixed_force_penalty", 3, "incomplete", "Pod重建被kill@2026-11-25 03:12，至 eval 136004"),
    ("2026-11-26_12-30-21_3", "both(撞目录)", 3, "failed", "重启后~1min随Pod再次重建夭折；仅初始化日志"),
    ("2026-11-21_18-22-04_1", "fixed_force_penalty(resume)", 1, "failed", "空buffer续训实验，策略退化(research_log_month1.md §4.5)，checkpoint ft_policy_260000_steps.zip；n_envs=1"),
    ("2026-11-10/11-16/11-17/11-20/11-21 其余目录", "baseline/cbf(探索)", 1, "preliminary/incomplete", "早期探索与失败启动，含部分checkpoint(至ft_policy_40000等)，无完整训练日志关联"),
]

with open(f"{OUT}/run_registry.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(registry_rows[0].keys()))
    w.writeheader(); w.writerows(registry_rows)

with open(f"{OUT}/eval_points.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
    w.writeheader(); w.writerows(eval_rows)

with open(f"{OUT}/checkpoint_manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ckpt_rows[0].keys()))
    w.writeheader(); w.writerows(ckpt_rows)

# 非正式 run 附录
with open(f"{OUT}/nonformal_runs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run_id(s)", "method", "seed", "status", "notes"])
    w.writerows(NONFORMAL)

# config snapshot：yaml + 10 个正式 run 的 resolved config/overrides
shutil.copy(f"{ROOT}/cfg/robomimic/dsrl_square.yaml", f"{OUT}/config_snapshot/dsrl_square.yaml")
for m, mn, s, rd, _ in FORMAL:
    rid = os.path.basename(rd)
    shutil.copy(f"{rd}/.hydra/config.yaml", f"{OUT}/config_snapshot/{mn}_seed{s}_{rid}_config.yaml")
    ov = f"{rd}/.hydra/overrides.yaml"
    if os.path.exists(ov):
        shutil.copy(ov, f"{OUT}/config_snapshot/{mn}_seed{s}_{rid}_overrides.yaml")

# logs 摘录：每个正式 run 的 eval 曲线（带行号）
for m, mn, s, rd, logrel in FORMAL:
    rid = os.path.basename(rd)
    with open(f"{OUT}/logs/{mn}_seed{s}_eval_excerpt.txt", "w") as out:
        with open(os.path.join(ROOT, logrel), errors="replace") as f:
            for i, line in enumerate(f, 1):
                if EV_RE.search(line) or re.search(r"eval episode \d+ at timestep", line):
                    out.write(f"{i}: {line}")
# CBF violation 摘录（仅 cbf run，来自 lane 日志）
import subprocess
for s, lane in [(2, "logs/multiseed_lane_b.log"), (3, "logs/multiseed_lane_b_auto.log"),
                (4, "logs/multiseed_lane_b_auto.log"), (5, "logs/multiseed_lane_b_auto.log")]:
    src = f"logs/cbf_seed{s}_" 
    for lg in glob.glob(f"{ROOT}/logs/cbf_seed{s}_20*.log"):
        lines = [l for l in open(lg, errors="replace") if "[CBF]" in l]
        with open(f"{OUT}/logs/fixed_force_penalty_seed{s}_cbf_counters.txt", "a") as out:
            out.write(f"# source: {lg}\n")
            nz = [l for l in lines if "total_violations=0" not in l]
            out.write(f"# [CBF]行数={len(lines)}, 其中violation_rate>0或total_violations新增的非零速率为{len(nz)}行\n")
            out.writelines(lines[:3] + ["...\n"] + lines[-2:])

print(f"\nrows: registry={len(registry_rows)} eval_points={len(eval_rows)} checkpoints={len(ckpt_rows)}")
print("eval blocks episode-rounds check:", set(r['num_evals_or_eval_rounds'] for r in registry_rows))
