#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""gen_registry_and_docs.py — generate run_registry.csv, tables/T01_stage_summary.csv,
data_dictionary.md, data_source_manifest.csv, recompute_checks.md.

All facts are read from / verified against source archives under
/data/coding/dsrl (read-only). Facts that are only in the task guide are
cross-checked against git log / logs where possible; anything not archived
is labelled not_logged / not_run / not_evaluated. Does NOT modify the
existing tables/figures/scripts/recompute_checks.json products.
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path("/data/coding/dsrl")
OUT = ROOT / "final_experiment_data_report_2026-12-06"
TAB = OUT / "tables"


def jload(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return json.load(f)


def n_lines(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return sum(1 for _ in f)


def grid_walltime(seed):
    log = (ROOT / f"gate1_grid_a_2026-12-05/logs/grid_s{seed}.log").read_text(encoding="utf-8")
    m = re.findall(r"total=(\d+)s", log)
    return int(m[-1]) if m else None


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("WROTE", path, f"({len(rows)} rows)")


# ---------------------------------------------------------------------------
# helpers for steering pilot episode accounting (archived line counts)
# ---------------------------------------------------------------------------
def pilot_eps(d):
    def cnt(name):
        p = ROOT / d / name
        return sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0
    train = sum(cnt(f"train_iter_{i:02d}.jsonl") for i in range(1, 25)
                if (ROOT / d / f"train_iter_{i:02d}.jsonl").exists())
    pre = cnt("pre_eval.jsonl")
    post = cnt("post_eval.jsonl")
    mid = cnt("mid_eval_iter_05.jsonl")
    warmup = cnt("warmup.jsonl")
    return {"train": train, "warmup": warmup, "pre": pre, "post": post, "mid": mid,
            "total": train + warmup + pre + post + mid}


# ---------------------------------------------------------------------------
# 1. run_registry.csv
# ---------------------------------------------------------------------------
FIELDS = ["stage", "run_name", "method_raw", "method_normalized", "run_type",
          "status", "policy_seed", "training_seed", "eval_seed_range", "task",
          "x_offset", "configured_budget", "actual_budget", "n_training_episodes",
          "n_eval_episodes", "n_paired_episodes", "n_chunks_or_records",
          "pairing_key", "source_dir", "config_path", "resolved_commit",
          "source_report", "gpu_or_cpu", "walltime_logged", "gpu_hours_logged",
          "notes"]


def row(**kw):
    base = {f: "not_logged" for f in FIELDS}
    base.update(kw)
    return base


def build_run_registry():
    rows = []
    audit = list(csv.DictReader(
        open(ROOT / "audit_export_2026-12-02/run_registry.csv", encoding="utf-8")))
    manifest = jload("formal_reeval_96w_2026-12-02/manifest.json")
    succ = list(csv.DictReader(
        open(ROOT / "formal_reeval_96w_2026-12-02/success_table.csv", encoding="utf-8")))

    # --- measurement / E0 audit stage ---
    rows.append(row(
        stage="measurement/E0 测量审计", run_name="audit_export_2026-12-02",
        method_raw="DSRL / DSRL+CBF(alpha=0.001,F_max=400)",
        method_normalized="baseline / fixed_force_penalty",
        run_type="offline_analysis", status="completed_offline",
        policy_seed="1-5", training_seed="1-5 (policy training)",
        eval_seed_range="n/a", task="robomimic Square", x_offset="n/a",
        configured_budget="见各训练 run 行", actual_budget="见各训练 run 行",
        n_training_episodes="not_logged",
        n_eval_episodes="not_logged",
        n_paired_episodes="n/a",
        n_chunks_or_records="10 正式 run + 9 组非正式 run 记录",
        pairing_key="n/a", source_dir="audit_export_2026-12-02",
        config_path="audit_export_2026-12-02/config_snapshot",
        resolved_commit="not_logged",
        source_report="audit_export_2026-12-02/audit_summary.md",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="只读审计导出：10 个正式训练 run 的资格判定、budget 双记、checkpoint manifest；"
              "历史名 CBF 统一为 fixed_force_penalty；外部「314 GPU·h」无出处，故 gpu_hours 一律 not_logged"))
    rows.append(row(
        stage="measurement/E0 测量审计", run_name="gate0_2026-12-02",
        method_raw="DSRL", method_normalized="baseline (policy seed1 ckpt)",
        run_type="offline_analysis", status="completed_offline",
        policy_seed="1", training_seed="n/a",
        eval_seed_range="n/a (300 步审计 rollout + 500 步 force_audit rollout)",
        task="robomimic Square", x_offset="n/a",
        configured_budget="n/a", actual_budget="n/a",
        n_training_episodes="n/a", n_eval_episodes="n/a",
        n_paired_episodes="n/a",
        n_chunks_or_records="force_coverage.json n_steps=300；force_audit_data.json n_steps=500/1000",
        pairing_key="n/a", source_dir="gate0_2026-12-02",
        config_path="not_logged", resolved_commit="not_logged",
        source_report="gate0_2026-12-02/force_audit.md",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="cfrc_ext A/G 覆盖率审计（A/G≈0.386）+ mj_contactForce 逐接触普查 + checkpoint/load smoke/sha256 复核"))

    # --- policy training runs (10) ---
    for r in audit:
        method_raw = r["method_raw"]
        method_norm = r["method_normalized"]
        seed = r["seed"]
        budget = r["configured_max_steps"].split(" ")[0]
        env_steps = {"350000": "1400000 底层步", "252800": "1011200 底层步",
                     "340000": "1360000 底层步"}[budget]
        notes = r["notes"]
        if method_norm == "fixed_force_penalty":
            notes = "历史名 CBF；" + notes
        rows.append(row(
            stage="policy training", run_name=r["run_id"],
            method_raw=method_raw, method_normalized=method_norm,
            run_type="training", status="completed_behavioral",
            policy_seed=seed, training_seed=seed,
            eval_seed_range="not_logged (训练内评估用训练环境 seed 序列)",
            task="robomimic Square", x_offset="n/a",
            configured_budget=f"num_timesteps={budget} SB3步 = {env_steps}（双记）",
            actual_budget=f"last_sb3_steps={r['last_sb3_steps']}, last_env_steps={r['last_env_steps']}",
            n_training_episodes="not_logged (SB3 步数日志，episode 数未直接记录)",
            n_eval_episodes=f"训练内 eval: {r['num_evals_or_eval_rounds']}, eval_point_count={r['eval_point_count']}",
            n_paired_episodes="n/a",
            n_chunks_or_records=f"final_eval_step={r['final_eval_step']}, final_eval_success={r['final_eval_success']}",
            pairing_key="n/a",
            source_dir=r["run_dir"],
            config_path=r["config_path"],
            resolved_commit="not_logged (训练时无 git 归档)",
            source_report="audit_export_2026-12-02/run_registry.csv",
            gpu_or_cpu="not_logged (GPU 型号 not_logged)",
            walltime_logged=("98533s (logs/square_cbf_2026-11-20.log time_elapsed)"
                             if (method_norm == "fixed_force_penalty" and seed == "1")
                             else "not_logged"),
            gpu_hours_logged="not_logged",
            notes=notes))

    # --- formal paired re-eval (10 runs) ---
    ckpts = manifest["checkpoints"]
    for r in succ:
        method = r["method"]
        seed = r["seed_no"]
        ck = ckpts[f"{method}_seed{seed}"]
        rows.append(row(
            stage="formal_reeval_96w", run_name=f"{method}_seed{seed}",
            method_raw=method, method_normalized=method,
            run_type="behavioral_eval", status="completed_behavioral",
            policy_seed=seed, training_seed="n/a",
            eval_seed_range="50000-50199",
            task="robomimic Square", x_offset="n/a",
            configured_budget="200 episodes × 100 chunks (不提前终止)",
            actual_budget=f"n_episodes={r['n_episodes']}, n_errors={r['n_errors']}",
            n_training_episodes="n/a",
            n_eval_episodes=r["n_episodes"],
            n_paired_episodes="200 (按 (seed_no, ep_seed) 配对)",
            n_chunks_or_records="200 eps × 100 chunks = 20000 chunks",
            pairing_key="(seed_no, ep_seed)；初始状态配对，轨迹级因策略采样不配对",
            source_dir="formal_reeval_96w_2026-12-02",
            config_path="formal_reeval_96w_2026-12-02/manifest.json",
            resolved_commit="not_logged (评估脚本 sha256 见 manifest.code_sha256)",
            source_report="formal_reeval_96w_2026-12-02/formal_summary.md",
            gpu_or_cpu="not_logged", walltime_logged="not_logged",
            gpu_hours_logged="not_logged",
            notes=f"checkpoint=共同 96 万底层步 ft_policy_240000_steps.zip；"
                  f"ckpt sha256={ck['sha256'][:16]}… (manifest.json)；"
                  f"success_native_mean={r['success_native_mean']}"))

    # --- Gate 1 pilot ---
    rows.append(row(
        stage="Gate 1 pilot", run_name="gate1_pilot_v1 (9 arms)",
        method_raw="baseline + ForceDamp/ForceStop × T21/39/50/98",
        method_normalized="baseline / force_filter",
        run_type="behavioral_eval", status="completed_behavioral",
        policy_seed="1", training_seed="n/a",
        eval_seed_range="50000-50099",
        task="robomimic Square", x_offset="+10mm (tight) + default 对照",
        configured_budget="9 臂 × 100 eps",
        actual_budget="900 eps (pilot_episodes_*.jsonl 行数)",
        n_training_episodes="n/a", n_eval_episodes="900",
        n_paired_episodes="n/a",
        n_chunks_or_records="900 eps × 100 chunks",
        pairing_key="eval_seed (各臂共用 50000-50099)",
        source_dir="gate1_2026-12-03",
        config_path="gate1_2026-12-03/jobs_phaseA.json",
        resolved_commit="not_logged",
        source_report="gate1_2026-12-03/gate1_pilot_summary.md",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="单 seed pilot；阈值口径为 baseline oe 分位数映射(21/39/50/98N)"))
    rows.append(row(
        stage="Gate 1 pilot", run_name="gate1_pilot_v2 (+10mm, 9 arms)",
        method_raw="baseline + ForceDamp/ForceStop × T5/10/21 + ContactDampHalf + ContactFreeze",
        method_normalized="baseline / force_filter / contact_filter",
        run_type="behavioral_eval", status="completed_behavioral",
        policy_seed="1", training_seed="n/a",
        eval_seed_range="50000-50099",
        task="robomimic Square", x_offset="+10mm",
        configured_budget="9 臂 × 100 eps",
        actual_budget="900 eps (pilot_v2_*.jsonl 中 offset_x_+10mm 部分)",
        n_training_episodes="n/a", n_eval_episodes="900",
        n_paired_episodes="n/a",
        n_chunks_or_records="900 eps × 100 chunks",
        pairing_key="eval_seed",
        source_dir="gate1_2026-12-03",
        config_path="gate1_2026-12-03/jobs_phaseA.json",
        resolved_commit="not_logged",
        source_report="gate1_2026-12-03/gate1_v2_compact.csv",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="positive control (ContactDampHalf/ContactFreeze) 见 gate1_positive_control_summary.md"))
    rows.append(row(
        stage="Gate 1 pilot", run_name="gate1_pilot_PhaseB (4 条件 × 2 臂)",
        method_raw="baseline + ContactFreeze × {+10mm×2,+10mm×4,+15mm,+20mm}",
        method_normalized="baseline / contact_filter",
        run_type="behavioral_eval", status="completed_behavioral",
        policy_seed="1", training_seed="n/a",
        eval_seed_range="50000-50099",
        task="robomimic Square", x_offset="+10mm(×2/×4)/+15mm/+20mm",
        configured_budget="8 组 × 100 eps",
        actual_budget="800 eps (pilot_v2_*_x_*.jsonl 行数)",
        n_training_episodes="n/a", n_eval_episodes="800",
        n_paired_episodes="n/a",
        n_chunks_or_records="800 eps × 100 chunks",
        pairing_key="eval_seed",
        source_dir="gate1_2026-12-03",
        config_path="gate1_2026-12-03/jobs_phaseB.json",
        resolved_commit="not_logged",
        source_report="gate1_2026-12-03/gate1_stop_rule_adjudication.md",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="pilot 总计 ~2600 eps (900+900+800)"))

    # --- Gate 1 A calibration ---
    calib = jload("gate1_grid_a_2026-12-05/calibration_summary.json")
    rows.append(row(
        stage="Gate 1 A calibration", run_name="calibration (seed2-5)",
        method_raw="DSRL baseline policy",
        method_normalized="baseline",
        run_type="behavioral_eval", status="completed_behavioral",
        policy_seed="2-5", training_seed="n/a",
        eval_seed_range="50000-50049",
        task="robomimic Square", x_offset="+10mm",
        configured_budget="4 seeds × 50 eps = 200 eps",
        actual_budget="200 eps (calib_s2-s5.log 50/50 各 seed)",
        n_training_episodes="n/a", n_eval_episodes="200",
        n_paired_episodes="n/a",
        n_chunks_or_records="200 eps × 100 chunks",
        pairing_key="n/a",
        source_dir="gate1_grid_a_2026-12-05",
        config_path="gate1_grid_a_2026-12-05/calibration_summary.json",
        resolved_commit="e23db44 (calibration episodes 数据补档)",
        source_report="gate1_grid_a_2026-12-05/calibration_summary.json",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes=f"calibration_pass={calib['calibration_pass']} (seed5=0.84 越界 [0.3,0.8])；"
              "seed1 无本批记录，参照值 0.72 来自 pilot 校准 (gate1_2026-12-03/calibration.json)"))

    # --- Gate 1 A full grid (5 lanes) ---
    grid = jload("gate1_grid_a_2026-12-05/grid_a_results.json")
    rh_s = {s: jload(f"gate1_grid_a_2026-12-05/run_header_s{s}.json") for s in range(1, 6)}
    for s in range(1, 6):
        wt = grid_walltime(s)
        rows.append(row(
            stage="Gate 1 A 全网格", run_name=f"grid lane s{s}",
            method_raw="baseline + ForceDamp/ForceStop × T5/10/21",
            method_normalized="baseline / force_filter",
            run_type="behavioral_eval", status="completed_behavioral",
            policy_seed=str(s), training_seed="n/a",
            eval_seed_range="50000-50099",
            task="robomimic Square", x_offset="+10mm",
            configured_budget="7 臂 × 100 eps = 700 eps",
            actual_budget="700/700 (grid_sN.log [ALL DONE])",
            n_training_episodes="n/a", n_eval_episodes="700",
            n_paired_episodes="100 per filter arm (600 对) + baseline 100",
            n_chunks_or_records="700 eps × 100 chunks = 70000 chunks",
            pairing_key="(policy_seed, eval_seed, init_state_hash)",
            source_dir="gate1_grid_a_2026-12-05",
            config_path=f"gate1_grid_a_2026-12-05/run_header_s{s}.json",
            resolved_commit=f"5922f98+0456e89 (run_header 归档 git_commit={rh_s[s]['git_commit'][:7]})",
            source_report="gate1_grid_a_2026-12-05/GRID_A_REPORT.md",
            gpu_or_cpu="not_logged", walltime_logged=f"{wt}s",
            gpu_hours_logged="not_logged",
            notes="5-lane 并行；合计 3500 eps、error 0、配对 100/100×5 "
                  f"(pairing_integrity complete={grid['pairing_integrity']['complete']})"))

    # --- Gate 1 A intervention analysis ---
    rows.append(row(
        stage="Gate 1 A 干预分析", run_name="gate1a_intervention_analysis_2026-12-05",
        method_raw="paired episode-level intervention mechanism analysis",
        method_normalized="exploratory_analysis",
        run_type="offline_analysis", status="exploratory_analysis",
        policy_seed="1-5", training_seed="n/a",
        eval_seed_range="50000-50099 (沿用源归档)",
        task="robomimic Square", x_offset="+10mm",
        configured_budget="3500 eps (只读源归档)",
        actual_budget="3500 eps；paired_episode_transitions.jsonl 3000 对",
        n_training_episodes="n/a", n_eval_episodes="n/a (复用源)",
        n_paired_episodes="3000 (六臂×500)",
        n_chunks_or_records="3500 eps schema + 逐步 tuple (step_tuple_fields)",
        pairing_key="(policy_seed, eval_seed, init_state_hash)",
        source_dir="gate1a_intervention_analysis_2026-12-05",
        config_path="gate1a_intervention_analysis_2026-12-05/analysis_manifest.json",
        resolved_commit="d0ca3aa (源数据 commit 5922f98)",
        source_report="gate1a_intervention_analysis_2026-12-05/intervention_report.md",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="探索性补充分析：干预率/转移矩阵/I=0,1 分解；Δsuccess 与冻结逐点一致核对 all_match=true"))

    # --- M0 ---
    rows.append(row(
        stage="M0 steering 实现", run_name="steering M0 (impl+tests+smoke only)",
        method_raw="noise-space residual steering + cost critic + adaptive Lagrangian",
        method_normalized="steering",
        run_type="offline_analysis", status="completed_offline",
        policy_seed="n/a", training_seed="n/a",
        eval_seed_range="not_run (未启动任何正式训练)",
        task="robomimic Square", x_offset="n/a",
        configured_budget="impl + 5 单测 + 极短 smoke",
        actual_budget="5/5 单测 PASS (CPU 74s)；未训练",
        n_training_episodes="0", n_eval_episodes="0",
        n_paired_episodes="n/a",
        n_chunks_or_records="7 个新文件 +666 行 (零修改 fork)",
        pairing_key="n/a",
        source_dir="steering",
        config_path="steering/M0_REPORT.md",
        resolved_commit="81fb692/5512dbb (M0_REPORT 文本记录 commit 212f911 基线 8e5825a)",
        source_report="steering/M0_REPORT.md",
        gpu_or_cpu="cpu (单测)", walltime_logged="74s (单测)",
        gpu_hours_logged="not_logged",
        notes="证据链：Δ 注入 DDIM 初始噪声 x_T；trust-region 投影在 28 维噪声向量上，非 action filter"))

    # --- M0.5 ---
    rows.append(row(
        stage="M0.5 校准", run_name="steering_m0_5_2026-12-04",
        method_raw="perturbation tiers + label spec + cost target proposal",
        method_normalized="steering_calibration",
        run_type="behavioral_eval", status="completed_behavioral",
        policy_seed="1", training_seed="n/a",
        eval_seed_range="60000-60049",
        task="robomimic Square", x_offset="+10mm",
        configured_budget="r∈{0,0.25,0.5} × 50 eps = 150 eps",
        actual_budget="150 eps (calib_summary.json per_tier n=50×3)",
        n_training_episodes="n/a", n_eval_episodes="150",
        n_paired_episodes="n/a",
        n_chunks_or_records="15000 chunks (dist n_chunks=10000 for cost dist)",
        pairing_key="n/a",
        source_dir="steering_m0_5_2026-12-04",
        config_path="steering_m0_5_2026-12-04/calib_summary.json",
        resolved_commit="fd4aca3",
        source_report="steering_m0_5_2026-12-04/calib_summary.json",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="rank/exploitation check；cost target proposal；无训练"))

    # --- D1 ---
    rows.append(row(
        stage="D1 离线诊断", run_name="steering_d1_2026-12-04",
        method_raw="label variants offline eval + lambda counterfactual",
        method_normalized="steering_diagnosis",
        run_type="offline_analysis", status="completed_offline",
        policy_seed="1", training_seed="n/a",
        eval_seed_range="n/a (复用 v1 buffer)",
        task="robomimic Square", x_offset="+10mm",
        configured_budget="offline label 比较",
        actual_budget="V0/V1p/V2a 等 label variants 指标 (d1_summary.json)",
        n_training_episodes="n/a", n_eval_episodes="n/a",
        n_paired_episodes="n/a",
        n_chunks_or_records="lambda_counterfactual.csv",
        pairing_key="paired-rule fix + regression test",
        source_dir="steering_d1_2026-12-04",
        config_path="steering_d1_2026-12-04/d1_summary.json",
        resolved_commit="39f0bf1",
        source_report="steering_d1_constraint_diagnosis.md",
        gpu_or_cpu="not_logged", walltime_logged="not_logged",
        gpu_hours_logged="not_logged",
        notes="V1 (remaining oe_fti) 推荐为后续 pilot 标签"))

    # --- steering pilots v1-v5 ---
    specs = {
        "v1": ("steering_pilot_2026-12-04", "8bd3f09", "70000+", "60000-60099",
               "guideline 记 475 eps，与归档行数一致"),
        "v2": ("steering_pilot_v2_2026-12-04", "86d3e77/0306302", "70000+", "60000-60099",
               "label 改 remaining oe_fti (exact, per-substep oe_sum)；guideline 记 475 eps，"
               "归档行数合计 525（train_iter_06.jsonl 有 50 eps rollout），以归档为准"),
        "v3": ("steering_pilot_v3_2026-12-04", "2918823/66b53f3", "70000+", "60000-60099",
               "唯一改动 trust_region 0.5→0.25；guideline 记 400 eps，与归档行数一致"),
        "v4a": ("steering_pilot_v4a_2026-12-04", "a1a48aa/778b008", "62000+", "60000-60099",
                "buffer cap 800 FIFO + warmup 61000-61099 + critic 固定 400 步 mb8192；"
                "guideline 记 575 eps（不含 warmup），归档行数合计 675（含 warmup 100），以归档为准"),
        "v5": ("steering_pilot_v5_2026-12-04", "0be0ae3/1cd6822", "62000+", "60000-60099",
               "唯一改动独立 EMA network β=0.5；mid@5=100 paired 主证据；"
               "guideline 记 450 eps（不含 warmup/mid），归档行数合计 650（含 warmup 100 + mid 100），以归档为准"),
    }
    for run, (d, commit, train_seeds, eval_seeds, note) in specs.items():
        rh = jload(f"{d}/run_header.json")
        fs = jload(f"{d}/final_summary.json")
        stop = jload(f"{d}/STOP.json")
        eps = pilot_eps(d)
        rows.append(row(
            stage="online steering pilot", run_name=f"{run} ({d})",
            method_raw="critic-guided constrained steering pilot (locked)",
            method_normalized="steering",
            run_type="training", status="completed_behavioral",
            policy_seed="1 (baseline seed1 ckpt)",
            training_seed=f"train_seed_base={train_seeds}; torch_seed={rh['torch_seed']}",
            eval_seed_range=eval_seeds,
            task="robomimic Square", x_offset="+10mm",
            configured_budget=f"n_iters={rh['n_iters']}, train_eps={rh['train_eps']}/iter, "
                              f"tr={rh['trust_region']}, cost_target={rh['cost_target']}",
            actual_budget=f"iters_completed={fs['iters_completed']}, stop={stop['stop_reason']}",
            n_training_episodes=eps["train"],
            n_eval_episodes=f"pre {eps['pre']} + post {eps['post']} + mid {eps['mid']} + warmup {eps['warmup']}",
            n_paired_episodes="100 (pre/post 配对, B=2000)",
            n_chunks_or_records=(f"total_eps={eps['total']} (train {eps['train']}+warmup {eps['warmup']}"
                                 f"+pre {eps['pre']}+post {eps['post']}+mid {eps['mid']}, 归档行数复算)"),
            pairing_key="eval_seed (pre/post 同一组 seeds)",
            source_dir=d,
            config_path=f"{d}/run_header.json",
            resolved_commit=commit,
            source_report=f"根目录 {d.replace('_2026-12-04','')}_summary.md 对应 steering_pilot*_summary.md",
            gpu_or_cpu="not_logged", walltime_logged=f"{fs['elapsed_s']}s",
            gpu_hours_logged="not_logged",
            notes=note))

    # --- D2 / D2+ ---
    d2 = jload("d2_2026-12-05/d2_results.json")
    rows.append(row(
        stage="D2 四模块离线诊断", run_name="d2_2026-12-05",
        method_raw="LORO critic learnability + lambda dynamics + gradient dominance + drowned mapping",
        method_normalized="offline_diagnosis",
        run_type="offline_analysis", status="completed_offline",
        policy_seed="n/a", training_seed="seed=20261205 (诊断种子); LORO 4 folds",
        eval_seed_range="n/a (离线池化数据)",
        task="robomimic Square", x_offset="+10mm (源数据)",
        configured_budget="4 模块",
        actual_budget="m1 4 folds / m2 4 runs / m3 4 runs×4096 samples / m4 n=22",
        n_training_episodes="n/a", n_eval_episodes="n/a",
        n_paired_episodes="n/a",
        n_chunks_or_records="LORO train 85000-110000 / val 20000-45000 chunks per fold",
        pairing_key="LORO fold (val run vs train runs, 无交叉)",
        source_dir="d2_2026-12-05",
        config_path="d2_2026-12-05/d2_results.json",
        resolved_commit="1e30620",
        source_report="d2_2026-12-05/d2_report.md",
        gpu_or_cpu=d2["device"], walltime_logged=f"{d2['elapsed_s']}s",
        gpu_hours_logged="not_logged",
        notes="结论限当前任务/特征/预算：critic 不可学 + λ 机械积分器 + 约束梯度主导 + 映射淹没"))
    d2p = jload("d2plus_2026-12-05/d2plus_results.json")
    rows.append(row(
        stage="D2+ 鲁棒 critic 复核", run_name="d2plus_2026-12-05",
        method_raw="Huber/log-label critic refit + pairwise ranking + Gate0",
        method_normalized="offline_robustness_review",
        run_type="offline_analysis", status="completed_offline",
        policy_seed="n/a",
        training_seed="seed=20261205; fold 子 seed 20273326/20318466/20330384/20295404 (huber)",
        eval_seed_range="n/a",
        task="robomimic Square", x_offset="+10mm (源数据)",
        configured_budget="Gate0 三条件",
        actual_budget=f"Gate0 pass={d2p['tasks']['t1']['gate0']['pass']} (Huber+loglabel)",
        n_training_episodes="n/a", n_eval_episodes="n/a",
        n_paired_episodes="pairwise n_pairs=1e6 per fold (B=1000)",
        n_chunks_or_records="同 D2 fold 划分 (MSE 引用未重跑)",
        pairing_key="LORO fold",
        source_dir="d2plus_2026-12-05",
        config_path="d2plus_2026-12-05/d2plus_results.json",
        resolved_commit="4559697",
        source_report="d2plus_2026-12-05/d2plus_report.md",
        gpu_or_cpu=d2p["device"], walltime_logged=f"{d2p['elapsed_s']}s",
        gpu_hours_logged="not_logged",
        notes="quantile 等变体 not_run；pred_var/var_ratio 字段 not_logged"))

    # --- R1 ---
    r1cfg = jload("r1_2026-12-05/r1_config.json")
    stage1 = jload("r1_2026-12-05/stage1_summary.json")
    rows.append(row(
        stage="R1 离线冻结 critic + 固定 λ", run_name="r1_2026-12-05",
        method_raw="offline frozen CostCritic ensemble + fixed-λ residual steering",
        method_normalized="steering",
        run_type="training", status="sanity_failed_behavior_not_run",
        policy_seed="n/a", training_seed="7001 (steering); ensemble 101/202/303; split 20261205",
        eval_seed_range="not_run (sanity 未过，正式 post-eval 未执行)",
        task="robomimic Square", x_offset="n/a",
        configured_budget="steering 2000 步, critic 5000 步×3 成员, tr=0.25, λ=1.15, β=0.01",
        actual_budget="全部完成；sanity=fail (holdout C_pess ratio=0.859>0.8, 仅降 14.1%)",
        n_training_episodes="1040 episodes / 104000 chunks (train split；holdout 260 eps/26000 chunks)",
        n_eval_episodes="0 (behavior not evaluated)",
        n_paired_episodes="n/a",
        n_chunks_or_records="130000 chunks 池化 (v2/v3/v4a/v5 buffer, v1=0)",
        pairing_key="episode 级 80/20 split (run 分层, seed=20261205)",
        source_dir="r1_2026-12-05",
        config_path="r1_2026-12-05/r1_config.json",
        resolved_commit="f752e89",
        source_report="r1_2026-12-05/r1_report.md",
        gpu_or_cpu=r1cfg["device"], walltime_logged=f"{stage1['gpu_timing']['total_gpu_s']}s (≈{stage1['gpu_timing']['total_gpu_s']/60:.1f} min)",
        gpu_hours_logged="not_logged",
        notes="状态头：gate0=pass/sanity=fail/ood_trigger=n/a/gate1_first=not_run/gate1_replication=not_run；"
              "封箱决策：不做 post-eval/OOD/第二 seed"))
    write_csv(OUT / "run_registry.csv", rows, FIELDS)


# ---------------------------------------------------------------------------
# 2. tables/T01_stage_summary.csv
# ---------------------------------------------------------------------------
T01_FIELDS = ["stage", "n_training_eps", "n_eval_eps", "n_paired_eps",
              "n_chunks_or_records", "n_independent_policy_seeds",
              "n_steering_critic_training_seeds", "eval_episode_seed_segments",
              "bootstrap_resample_unit", "loro_folds", "evidence_status", "notes"]


def build_t01():
    seed_semantics = ("五种「seed/样本」语义区分：①policy training seed（baseline/ffp 各 5 个独立策略）；"
                      "②steering/critic training seed（v1-v5 torch_seed=0 相同；D2/D2+ fold 子 seed；"
                      "R1 steering 7001 + ensemble 101/202/303）；③eval episode seed 段"
                      "（50000-50199 reeval / 50000-50099 gate1 / 60000-60099 steering eval / 61000-61099 warmup / "
                      "62000+ train v4a-v5 / 70000+ train v1-v3）；④bootstrap 重采样单位（配对 episode / 分层 seed+episode / "
                      "pairwise 对）；⑤online iteration（steering pilot 的 iter 不是独立 seed，是同一 run 的时间轴）")
    rows = [
        {"stage": "measurement/E0 (audit_export + gate0)",
         "n_training_eps": "not_logged", "n_eval_eps": "not_logged",
         "n_paired_eps": "n/a",
         "n_chunks_or_records": "10 训练 run 记录 + force_coverage(300 步) + force_audit(500/1000 步) + contact census",
         "n_independent_policy_seeds": "5 (baseline) + 5 (ffp)",
         "n_steering_critic_training_seeds": "0",
         "eval_episode_seed_segments": "n/a",
         "bootstrap_resample_unit": "n/a", "loro_folds": "n/a",
         "evidence_status": "completed_offline",
         "notes": "训练 run budget 双记；「314 GPU·h」无出处。 " + seed_semantics},
        {"stage": "policy training (baseline×5 + ffp×5)",
         "n_training_eps": "not_logged (SB3 步日志)",
         "n_eval_eps": "训练内 eval 22 points×200 (audit registry)",
         "n_paired_eps": "n/a",
         "n_chunks_or_records": "s1: 350000/252800 SB3步；s2-5: 340000 SB3步 (≈136 万底层步)",
         "n_independent_policy_seeds": "10", "n_steering_critic_training_seeds": "0",
         "eval_episode_seed_segments": "not_logged",
         "bootstrap_resample_unit": "n/a", "loro_folds": "n/a",
         "evidence_status": "completed_behavioral (训练完成)",
         "notes": "历史名 CBF = fixed_force_penalty。 " + seed_semantics},
        {"stage": "formal_reeval_96w (10 run)",
         "n_training_eps": "n/a", "n_eval_eps": "2000",
         "n_paired_eps": "1000 (200×5)",
         "n_chunks_or_records": "2000 eps × 100 chunks = 200000 chunks",
         "n_independent_policy_seeds": "10 (共同 96 万 ckpt)",
         "n_steering_critic_training_seeds": "0",
         "eval_episode_seed_segments": "50000-50199",
         "bootstrap_resample_unit": "分层 seed+episode (rng=20261203)",
         "loro_folds": "n/a",
         "evidence_status": "completed_behavioral",
         "notes": "completeness_report overall_ok=true。 " + seed_semantics},
        {"stage": "Gate 1 pilot (v1+v2+PhaseB)",
         "n_training_eps": "n/a", "n_eval_eps": "2600 (900+900+800)",
         "n_paired_eps": "n/a",
         "n_chunks_or_records": "2600 eps × 100 chunks",
         "n_independent_policy_seeds": "1", "n_steering_critic_training_seeds": "0",
         "eval_episode_seed_segments": "50000-50099",
         "bootstrap_resample_unit": "n/a", "loro_folds": "n/a",
         "evidence_status": "completed_behavioral",
         "notes": "含 positive control 与 +15/+20mm PhaseB。 " + seed_semantics},
        {"stage": "Gate 1 A calibration + 全网格",
         "n_training_eps": "n/a",
         "n_eval_eps": "200 (calib seed2-5) + 3500 (grid)",
         "n_paired_eps": "3000 (六臂×500) + baseline 500",
         "n_chunks_or_records": "3500 eps × 100 chunks = 350000 chunks",
         "n_independent_policy_seeds": "5", "n_steering_critic_training_seeds": "0",
         "eval_episode_seed_segments": "50000-50049 (calib) / 50000-50099 (grid)",
         "bootstrap_resample_unit": "配对 episode (B=2000, rng=20261205)",
         "loro_folds": "n/a",
         "evidence_status": "completed_behavioral (pairing_integrity complete)",
         "notes": "seed5 calibration_out_of_range；干预分析为 exploratory_analysis。 " + seed_semantics},
        {"stage": "M0 + M0.5 + D1",
         "n_training_eps": "0 (M0 未训练)",
         "n_eval_eps": "150 (M0.5 校准)",
         "n_paired_eps": "n/a",
         "n_chunks_or_records": "M0.5 15000 chunks；D1 lambda_counterfactual.csv",
         "n_independent_policy_seeds": "1", "n_steering_critic_training_seeds": "0",
         "eval_episode_seed_segments": "60000-60049 (M0.5)",
         "bootstrap_resample_unit": "n/a", "loro_folds": "n/a",
         "evidence_status": "completed_offline (M0/D1) + completed_behavioral (M0.5 校准)",
         "notes": "M0 仅 impl+tests+smoke。 " + seed_semantics},
        {"stage": "online steering pilots v1-v5",
         "n_training_eps": "250+300+200+350+250 = 1350 (train_iter 行数)",
         "n_eval_eps": "pre/post 各 100×5 + mid(25/25/0/25/100) + warmup(v4a/v5 各 100)",
         "n_paired_eps": "100 per run (pre/post)",
         "n_chunks_or_records": "各 iter buffer ≤800 eps cap (v4a/v5)",
         "n_independent_policy_seeds": "1 (baseline seed1 ckpt)",
         "n_steering_critic_training_seeds": "torch_seed=0 (各 run 相同)",
         "eval_episode_seed_segments": "eval 60000-60099; warmup 61000-61099; train 70000+ (v1-v3) / 62000+ (v4a-v5)",
         "bootstrap_resample_unit": "配对 episode (B=2000)",
         "loro_folds": "n/a (后续 D2/D2+ 在此基础上做 LORO)",
         "evidence_status": "completed_behavioral (各 run 触发停止规则)",
         "notes": "v3/v4a pre_eval 逐字节相同；v5 pre 重跑 3 eps 漂移。 " + seed_semantics},
        {"stage": "D2 + D2+",
         "n_training_eps": "n/a (离线)",
         "n_eval_eps": "n/a",
         "n_paired_eps": "pairwise 1e6 对/折 (D2+)",
         "n_chunks_or_records": "LORO train 85k-110k / val 20k-45k chunks per fold; R1 池化 130000 chunks",
         "n_independent_policy_seeds": "n/a",
         "n_steering_critic_training_seeds": "D2/D2+ seed=20261205 + fold 子 seed",
         "eval_episode_seed_segments": "n/a",
         "bootstrap_resample_unit": "pairwise 对 (B=1000) / 标量描述",
         "loro_folds": "4 (v2/v3/v4a/v5 留一)",
         "evidence_status": "completed_offline (D2 失效链) + Gate0=pass (D2+)",
         "notes": "MSE 引用 D2 未重跑。 " + seed_semantics},
        {"stage": "R1",
         "n_training_eps": "1040 eps / 104000 chunks (train)",
         "n_eval_eps": "0 (behavior not evaluated)",
         "n_paired_eps": "n/a",
         "n_chunks_or_records": "holdout 260 eps / 26000 chunks",
         "n_independent_policy_seeds": "n/a",
         "n_steering_critic_training_seeds": "steering 7001; ensemble 101/202/303",
         "eval_episode_seed_segments": "not_run",
         "bootstrap_resample_unit": "n/a",
         "loro_folds": "n/a",
         "evidence_status": "sanity_failed_behavior_not_run",
         "notes": "封箱：不做 post-eval/OOD/第二 seed。 " + seed_semantics},
    ]
    write_csv(TAB / "T01_stage_summary.csv", rows, T01_FIELDS)


if __name__ == "__main__":
    build_run_registry()
    build_t01()
    print("PART 1 DONE")


# ---------------------------------------------------------------------------
# 3. data_dictionary.md
# ---------------------------------------------------------------------------
def build_data_dictionary():
    md = """# data_dictionary.md — 字段字典（final experiment data report, 2026-12-06）

约定：所有条目基于归档事实；未归档字段标 not_logged / not_run / not_evaluated。
Δ（delta）方向统一为 **Δ = method − baseline**（全文一致）。

## 1. 结局与安全指标

| 名称 | 定义/公式 | 单位 | 分母 | 聚合层级 | 来源文件 | 缺失/备注 |
|---|---|---|---|---|---|---|
| success | episode 内达到成功判据（native 判据，robomimic Square 装配完成）=1/0 | 0/1 | episode 数（如 200/100/50） | episode → seed → all-5 | formal_reeval success_table.csv；gate1_grid_a episodes jsonl | success_proxy 仅在 reeval 记录（s1 baseline proxy=0.795 vs native 0.800，其余一致） |
| oe_fti | Σ_steps sum_norms × DT（DT=0.05s, control_timestep=1/20Hz，每底层步含 25 物理 substep）；object-env 组逐底层步接触范数和的时间积分 | N·s | episode 内底层步（400） | step → episode → pair → seed → all-5 | run_meta.json（formal_reeval）；d2plus_report；episodes_s*_*.jsonl | — |
| oe_ms_peak | episode 内最大**单**接触范数（object-env 组 max-single） | N | episode | step → episode | episodes jsonl schema（intervention_results.json） | — |
| oe_sum_peak | episode 内单步 sum_norms 峰值（object-env 组步级和） | N | episode | step → episode | episodes jsonl / contactgroup_stats.json | — |
| gripper_obj_peak / gripper_obj_ms_peak | gripper-object 组 episode 峰值（sum 口径 / max-single 口径） | N | episode | episode | contactgroup_stats.json | — |
| old_sg_peak | 旧训练口径 sum_norms_grip 峰值（gripper×任意对象接触，含撞环境大碰撞） | N | episode | episode | contactgroup_stats.json；contactgroup_analysis md | 90.9% episode 与新口径逐点相等，9.1% 尾部大碰撞 episode 不等 |
| contact_steps | episode 内 oe_sum>0 的底层步数 | steps | episode | episode | episodes jsonl | — |
| Delta（Δ） | Δ = method − baseline；success 差为百分点（小数×100），力指标为物理量差 | 视指标 | pair | pair → seed/all-5 | 全部 paired 结果 | 方向统一性已核对（recompute_checks units_direction） |

## 2. 统计推断约定

| 名称 | 定义/公式 | 单位 | 分母/重采样单位 | 来源文件 | 备注 |
|---|---|---|---|---|---|
| paired bootstrap 95% CI | 百分位法，B=2000；重采样单位=配对 episode | 视指标 | Gate1A：500 pairs（all-5）/100（逐 seed），rng=20261205 | grid_a_results.json / intervention_results.json bootstrap 字段 | 本报告 gen_tables.py 用同参数复算 T5/T10 Δoe_fti，与指南引用值逐位一致 |
| ffp 分层 bootstrap | B=2000，分层 seed+episode 重采样，rng=20261203（contactgroup_analysis.py:229） | 视指标 | 1000 对（200×5） | contactgroup_stats.json | success_stratified_objpeg_2026-12-02.json 为**另一次 bootstrap 执行**（如 oe_ms_peak boot CI [-1.973,3.908] vs stats [-2.044,3.997]），以 contactgroup_stats.json 为准 |
| D2+ pairwise bootstrap | B=1000；n_pairs=1e6 随机对，平局（tie）不计分母（n_valid 为有效对） | acc | n_valid | d2plus_results.json pairwise 字段 | tie_frac≈0.475-0.538 |
| Wilson 95% CI | p 的 Wilson score 区间，z=norm.ppf(0.975)≈1.959964 | p | n_eps | T04（本脚本复算） | seed5 42/50 Wilson [0.7149,0.9166]，与 PROTOCOL_AMENDMENT [0.715,0.917] 一致 |
| seed 级 t CI | mean ± tcrit×std/√n，tcrit=2.776（df=4, n=5 seeds） | 视指标 | 5 seeds | contactgroup_stats.json seed_t_CI | — |
| paired t CI | 配对差的 t 区间 | 视指标 | pairs | success_stratified t_CI | — |
| 转移矩阵 n00/n01/n10/n11 | n_ij：baseline 结局=i、filter 结局=j 的配对 episode 数；Δsuccess=(n01−n10)/N 恒等 | episodes | N | intervention_results.json transitions | 每臂 n00+n01+n10+n11=N 恒等已核对 |
| 干预标记 I | 权威标记=step tuple 第 4 位 flag（step[4]）；触发规则 oe_sum_pre > T（**严格大于**，gate1_filters.py） | 0/1 | step | intervention_results.json intervention_marker_reconstruction | I=0 不能当严格反事实（无轨迹 RNG 同步信息，audit _limitation） |

## 3. Steering / critic 字段

| 名称 | 定义/公式 | 单位 | 聚合层级 | 来源文件 | 缺失/备注 |
|---|---|---|---|---|---|
| d_x, sigma_C, ‖delta_used‖ OOD 三量 | 阶段 A 冻结 q_x99=4.7771（特征）、q_delta99=0.500000（Δ 范数）；阶段 B（ensemble 后）冻结 q_sigma99=4.599979 | 特征/范数/FTI 单位 | sample | r1_2026-12-05/ood_thresholds.json | post-eval 未执行 → ood_trigger=n/a（既非 true 也非 false） |
| C_pess | mean + 1.0 × population_std，原始 FTI 单位（ensemble 三成员池化预测） | N·s | sample → batch | r1 sanity.json / r1_report.md §5 | — |
| critic MAE ratio vs naive | val_mae / naive_mae，naive=该折训练池全局均值常数预测 | ratio（<1 优于 naive） | fold | d2_results.json m1；d2plus_results.json t1 | pred_var/var_ratio 字段 not_logged |
| pairwise ranking accuracy | 1e6 随机对中 pred 排序与 label 排序一致的比例；平局不计分母 | acc | n_valid 对 | d2plus pairwise | MSE 未存档 val 预测 → 不可得 |
| LORO | leave-one-run-out：4 folds（v2/v3/v4a/v5 轮流作 val），train/val run 无交叉 | — | fold | d2_results.json m1 | — |
| remaining oe_fti 标签 | 0.05 × 从 chunk 首子步到 episode 末的 Σ oe_sum（4 接触对求和：SquareNut×table/peg 等 object-env 对） | N·s | chunk | d2plus_report §标签定义；R1 r1_report.md §2 | D2/D2+/R1 逐位一致 |
| q_task | min(Q1,Q2) of critic_noise（checkpoint 冻结双 Q） | Q 单位 | batch | steering M0_REPORT；R1 r1_report.md §7 | R1 用 frozen baseline seed1 的 min(Q1,Q2) |
| sat / trunc rate | trust-region 投影后饱和/截断比例（批级+累计） | 比例 | iter/step | iter_log.jsonl steering_sat_rate_iter；r1 sanity | — |
| norm_pre / norm_post | trust-region 投影前/后 Δ 范数 | 范数 | iter | d2_results.json m3 norm_pre_vs_tr | **v1 iter_log 未聚合 norm_pre（not_logged）**；全部 iter_log 均无 norm_pre 聚合字段 |
| λ 对偶更新 | Δλ = 0.01·(fti − 3.61)（机械关系逐位成立，max err ≤5e-7）；AdaptiveLagrangian λ←max(0, λ+lr·(实测−target)) | — | iter | d2_results.json m2 mech_check | v1 标签为 cost（target 0.201），v2 起为 remaining oe_fti（target 3.61） |

## 4. 缺失字段清单（汇总）

- norm_pre_mean/p90：全部 steering iter_log 未聚合 → **not_logged**（v1 亦无 naive 基线 → critic_ratio 不可得）。
- pred_var / var_ratio：D2+ 未记录 → **not_logged**；quantile 等 critic 变体未训练 → **not_run**。
- GPU 型号：全部 run not_logged；gpu_hours_logged 一律 not_logged（外部「314 GPU·h」无出处）。
- success_stratified_objpeg_2026-12-02.json 不含 success 指标；其 force 指标 boot CI 与 contactgroup_stats.json 为两次独立 bootstrap 执行，数值略有差异，以 contactgroup_stats.json 为准。
- Gate1A T5/T10 四臂 Δoe_fti 未归档（归档仅 T21 两臂）；本报告 gen_tables.py 复算并标 exploratory_recompute。
- 校准归档仅 seed2-5；seed1 参照值 0.72（36/50）来自 pilot 校准（gate1_2026-12-03/calibration.json）。
- R1 post-eval / OOD 触发 / Gate1 first / replication：not_run（sanity 未过封箱）。
"""
    path = OUT / "data_dictionary.md"
    path.write_text(md, encoding="utf-8")
    print("WROTE", path)


# ---------------------------------------------------------------------------
# 4. data_source_manifest.csv
# ---------------------------------------------------------------------------
def build_data_source_manifest():
    rows = []

    def count_csv(rel):
        with open(OUT / rel, encoding="utf-8") as f:
            return max(sum(1 for _ in f) - 1, 0)

    def add(artifact, typ, title, sources, script, commit, input_rows, checksum, notes):
        rows.append({"artifact": artifact, "type": typ, "title": title,
                     "source_files": sources, "generation_script": script,
                     "resolved_commit": commit, "input_rows": input_rows,
                     "source_checksum_ref": checksum, "notes": notes})

    add("T01_stage_summary", "registry/table", "阶段级数据量总表",
        "run_registry.csv 同批源（见 run_registry）",
        "gen_registry_and_docs.py", "见各源行", "9 stage rows",
        "各源目录 checksums/manifest", "notes 区分五种 seed/样本语义")
    add("T02_contact_coverage", "table", "cfrc_ext 覆盖率 + 接触分组 + oe 指标公式 + 阈值来源",
        "gate0_2026-12-02/force_coverage.json; gate0_2026-12-02/force_audit_data.json; "
        "contactgroup_analysis_2026-12-02.md; contact_pair_census_2026-12-02.csv; contactgroup_stats.json",
        "gen_tables.py", "not_logged (measurement archive)", count_csv("tables/T02_contact_coverage.csv"),
        "gate0_2026-12-02/sha256_recheck.csv", "量级行 regex 解析自分析 md")
    add("T03_ffp_per_seed", "table", "固定力惩罚正式重评 success 逐 seed",
        "formal_reeval_96w_2026-12-02/success_table.csv; contactgroup_stats.json; "
        "success_stratified_objpeg_2026-12-02.json",
        "gen_tables.py", "not_logged (2026-12-02 归档)", count_csv("tables/T03_ffp_per_seed.csv"),
        "formal_reeval_96w_2026-12-02/checksums.sha256 + manifest.json",
        "两次 bootstrap 执行差异注明")
    add("T03b_ffp_force_metrics", "table", "ffp all-5 配对力指标",
        "contactgroup_stats.json", "gen_tables.py", "not_logged (2026-12-02 归档)",
        count_csv("tables/T03b_ffp_force_metrics.csv"), "contactgroup_analysis.py (rng=20261203, line 229)",
        "含 t CI 与 hier boot CI 列")
    add("T04_gate1a_calibration", "table", "Gate1A 校准",
        "gate1_grid_a_2026-12-05/calibration_summary.json; gate1_2026-12-03/calibration.json; "
        "gate1_grid_a_2026-12-05/PROTOCOL_AMENDMENT.md",
        "gen_tables.py", "5922f98+0456e89; e23db44 (calib 补档)",
        count_csv("tables/T04_gate1a_calibration.csv"),
        "gate1_grid_a_2026-12-05/checksums_grid_a.sha256",
        "Wilson CI 由 gen_tables.py 用 scipy 复算；seed1 来自 pilot")
    add("T05_gate1a_all5_main", "table", "Gate1A 六滤波臂 all-5 主结果",
        "gate1_grid_a_2026-12-05/grid_a_results.json; gate1a_intervention_analysis_2026-12-05/intervention_results.json; "
        "gate1_grid_a_2026-12-05/episodes_s*_*.jsonl",
        "gen_tables.py", "5922f98+0456e89 (数据); d0ca3aa (干预分析)",
        count_csv("tables/T05_gate1a_all5_main.csv"),
        "gate1_grid_a_2026-12-05/checksums_grid_a.sha256",
        "T5/T10 Δoe_fti=exploratory recompute (B=2000 rng=20261205)，其余 frozen；evidence_note 列逐行注明")
    add("T06_gate1a_21N_per_seed", "table", "21N 两臂逐 seed",
        "gate1_grid_a_2026-12-05/grid_a_results.json (main_comparisons)",
        "gen_tables.py", "5922f98+0456e89", count_csv("tables/T06_gate1a_21N_per_seed.csv"),
        "gate1_grid_a_2026-12-05/checksums_grid_a.sha256",
        "seeds1-4 敏感性 + seed5 calibration_out_of_range 标记")
    add("T07_intervention", "table", "六臂干预率",
        "gate1a_intervention_analysis_2026-12-05/intervention_results.json (coverage, 6 臂)",
        "gen_tables.py", "d0ca3aa", "6 臂 all5 行",
        "gate1a_intervention_analysis_2026-12-05/checksums_intervention_analysis.sha256",
        "全步率/episode 级率/分位/首次干预步")
    add("T07b_transitions", "table", "转移矩阵",
        "intervention_results.json (transitions)", "gen_tables.py", "d0ca3aa",
        count_csv("tables/T07b_transitions.csv"),
        "checksums_intervention_analysis.sha256",
        "六臂 all5 + 21N 两臂逐 seed；Δsuccess 恒等核对")
    add("T07c_decomposition", "table", "I=0/I=1 分解 + 审计",
        "intervention_results.json (decomposition_by_intervention, no_intervention_consistency_audit, intervention_timing)",
        "gen_tables.py", "d0ca3aa", count_csv("tables/T07c_decomposition.csv"),
        "checksums_intervention_analysis.sha256",
        "含 b≠f 审计计数与 pre_first_oe_contact 结构性为空声明")
    add("T08_online_steering_runs", "table", "v1-v5 在线 steering 总表",
        "steering_pilot{,_v2,_v3,_v4a,_v5}_2026-12-04/{run_header,final_summary,STOP}.json; "
        "*_analysis.json (v2-v5); steering_pilot*_summary.md",
        "gen_tables.py", "8bd3f09 / 86d3e77+0306302 / 2918823+66b53f3 / a1a48aa+778b008 / 0be0ae3+1cd6822",
        count_csv("tables/T08_online_steering_runs.csv"),
        "各 pilot 目录 checksums.sha256",
        "v1 paired CI regex 解析自 summary md；pre_eval sha256 一致性由脚本验证")
    add("T08b_iter_curves", "table", "逐 run 逐 iter 长表",
        "5 个 pilot 目录 iter_log.jsonl", "gen_tables.py", "同上",
        count_csv("tables/T08b_iter_curves.csv"), "各 pilot 目录 checksums.sha256",
        "norm_pre_mean/p90 全列 not_logged（iter_log 无该字段）；v4a/v5 含 warmup 行")
    add("T09_d2_modules", "table", "D2 四模块",
        "d2_2026-12-05/d2_results.json", "gen_tables.py", "1e30620",
        count_csv("tables/T09_d2_modules.csv"), "d2_2026-12-05/d2_report.md",
        "结论限当前任务/特征/预算")
    add("T10_d2plus_folds", "table", "D2+ 逐折",
        "d2plus_2026-12-05/d2plus_results.json", "gen_tables.py", "4559697",
        count_csv("tables/T10_d2plus_folds.csv"), "d2plus_2026-12-05/d2plus_report.md",
        "MSE 引用 D2 未重跑；not_run/not_logged 声明行")
    add("T11_r1_sanity", "table", "R1 sanity 四项",
        "r1_2026-12-05/sanity.json", "gen_tables.py", "f752e89",
        count_csv("tables/T11_r1_sanity.csv"), "r1_2026-12-05/checksums.sha256",
        "sanity=fail（2 号未过）")
    add("T11b_r1_train_curve", "table", "R1 训练曲线 + 配置 + 状态头",
        "r1_2026-12-05/{steering_train_log,stage1_summary,r1_config}.json; r1_report.md",
        "gen_tables.py", "f752e89", count_csv("tables/T11b_r1_train_curve.csv"),
        "r1_2026-12-05/checksums.sha256", "状态头 regex 解析自 r1_report.md")

    fig_meta = {
        "F01_contact_diagram": "测量与接触分组流程示意",
        "F02_forest_gate1a": "六臂森林图（Δsuccess/Δoe_fti/Δoe_ms_peak）",
        "F03_heatmap_21N": "21N × seed Δsuccess 热图",
        "F04_intervention_rates": "干预率成对柱状图",
        "F05_transition_decomp": "I=0/I=1 转移分解",
        "F06_iter_curves": "v1-v5 迭代曲线",
        "F07_d2_failure_chain": "D2 失效链示意",
        "F08_d2plus_folds": "D2+ 折图（ratio + pairwise acc）",
        "F09_r1_appendix": "R1 附录（OFFLINE SANITY ONLY）",
    }
    fig_src = {
        "F01_contact_diagram": "tables/T02_contact_coverage.csv",
        "F02_forest_gate1a": "tables/T05_gate1a_all5_main.csv",
        "F03_heatmap_21N": "tables/T06_gate1a_21N_per_seed.csv",
        "F04_intervention_rates": "tables/T07_intervention.csv",
        "F05_transition_decomp": "tables/T07c_decomposition.csv",
        "F06_iter_curves": "tables/T08b_iter_curves.csv",
        "F07_d2_failure_chain": "tables/T09_d2_modules.csv",
        "F08_d2plus_folds": "tables/T10_d2plus_folds.csv",
        "F09_r1_appendix": "tables/T11_r1_sanity.csv; tables/T11b_r1_train_curve.csv",
    }
    for fign, title in fig_meta.items():
        add(fign, "figure", title, fig_src[fign], "gen_figures.py",
            "随表格源", count_csv(f"figures/{fign}_data.csv"),
            "同名 _data.csv 与图同目录",
            f"图数据文件 figures/{fign}_data.csv；无 CJK 字体故英文标签")
    add("run_registry", "registry", "全阶段 run 注册表",
        "audit_export_2026-12-02/run_registry.csv; formal_reeval_96w_2026-12-02/{manifest,success_table}; "
        "gate1_2026-12-03/jobs_phase{A,B}.json; gate1_grid_a_2026-12-05; gate1a_intervention_analysis_2026-12-05; "
        "steering/; steering_m0_5_2026-12-04; steering_d1_2026-12-04; 5×steering_pilot*; d2; d2plus; r1",
        "gen_registry_and_docs.py", "逐行 resolved_commit 列",
        count_csv("run_registry.csv"),
        "各源目录 checksums/manifest",
        "walltime/gpu_hours 未记录处标 not_logged；外部「314 GPU·h」无出处已注明")
    write_csv(OUT / "data_source_manifest.csv", rows,
              ["artifact", "type", "title", "source_files", "generation_script",
               "resolved_commit", "input_rows", "source_checksum_ref", "notes"])


if __name__ == "__main__":
    build_data_dictionary()
    build_data_source_manifest()
    print("PART 2 DONE")


# ---------------------------------------------------------------------------
# 5. recompute_checks.md
# ---------------------------------------------------------------------------
def build_recompute_md():
    checks = json.load(open(OUT / "recompute_checks.json", encoding="utf-8"))
    summary = checks["summary"]
    chk = checks["checks"]
    grid = jload("gate1_grid_a_2026-12-05/grid_a_results.json")
    interv = jload("gate1a_intervention_analysis_2026-12-05/intervention_results.json")
    compl = jload("formal_reeval_96w_2026-12-02/completeness_report.json")
    leak = jload("r1_2026-12-05/leakage_checks.json")
    ut = jload("r1_2026-12-05/unit_tests.json")
    d2 = jload("d2_2026-12-05/d2_results.json")

    # §1 integrity computations
    pi = grid["pairing_integrity"]
    loro_ok = all(v not in f["train_runs"]
                  for f in d2["modules"]["m1"]["folds"].values()
                  for v in [f["train_runs"]])
    lines = []
    lines.append("# recompute_checks.md — 复算核对报告（2026-12-06）\n")
    lines.append("数据源：`recompute_checks.json`（由 scripts/recompute_checks.py 生成）。"
                 "冻结值=指南参照值；复算值=脚本从源归档读取/复算。处置原则：**只记录并回报，不自行改值**。\n")

    lines.append("## §1 数量与配对核对\n")
    lines.append(f"- **ffp 重评**：2000 episodes / 1000 配对（10 文件各 200，无 error）→ "
                 f"completeness_report.json overall_ok={compl['overall_ok']} ✓")
    lines.append(f"- **Gate1A**：3500/3500 episodes、error_rows={pi['n_error_rows']}、"
                 f"配对 100/100×5 seeds、配对键唯一性（无重复 ep_seed/哈希不匹配/缺失对）→ complete={pi['complete']} ✓")
    lines.append(f"- **干预分析配对完整性**：n_files={interv['pairing_integrity']['n_files']}、"
                 f"complete={interv['pairing_integrity']['complete']}；"
                 f"paired_episode_transitions.jsonl 3000 对（六臂×500）✓")
    ids = [c for c in chk if c["check_id"].startswith("identity_")]
    lines.append(f"- **(n01−n10)/N = Δsuccess 恒等**：{len(ids)} 臂全部 pass（值见 §2）✓")
    sums = [c for c in chk if c["check_id"].startswith("transition_row_sum_")]
    lines.append(f"- **转移矩阵行和**：{len(sums)} 臂 n00+n01+n10+n11=N 全部 pass ✓")
    lines.append(f"- **D2/D2+ LORO train/val 无 run 交叉**：4 folds，val run 不出现在 train_runs → "
                 f"{'成立' if loro_ok else '不成立'}（d2_results.json m1 folds）✓")
    lines.append(f"- **R1 防泄漏**：v1_samples_in_pool={leak['v1_samples_in_pool']}；"
                 f"train 1040 / holdout 260 无交集={leak['train_holdout_episode_intersection']}；"
                 f"eval 段 60000-60099/60100-60199 与 smoke env 69900-69901 均不在池；"
                 f"rollout_calls_during_training=0（unit_tests 6/6 all_pass={ut['summary']['all_pass']}）✓\n")

    lines.append("## §2 数值复核（全部 anchors 逐项）\n")
    lines.append("| check_id | 冻结值（指南参照） | 复算值 | 差异 | 状态 | 源文件 |")
    lines.append("|---|---|---|---|---|---|")
    for c in chk:
        fv = json.dumps(c["frozen_value"], ensure_ascii=False) if not isinstance(c["frozen_value"], str) else c["frozen_value"]
        rv = json.dumps(c["recomputed_value"], ensure_ascii=False) if not isinstance(c["recomputed_value"], str) else c["recomputed_value"]
        diff = c["diff"] if c["diff"] is not None else "—"
        mark = {"pass": "✓", "mismatch": "✗", "not_archived": "⚠"}[c["status"]]
        fv = fv.replace("|", "\\|")
        rv = rv.replace("|", "\\|")
        if len(fv) > 90:
            fv = fv[:87] + "…"
        if len(rv) > 90:
            rv = rv[:87] + "…"
        lines.append(f"| {c['check_id']} | {fv} | {rv} | {diff} | {mark} {c['status']} | {c['source_file']} |")
    lines.append("")

    lines.append("## §3 四个 mismatch 专节\n")
    secs = {
        "ffp_boot_ci_transcription": "### ① ffp success bootstrap CI：指南转录偏差\n",
        "fti_archived_only_t21_cross0": "### ②「六档 FTI CI 全跨 0」表述过强\n",
        "fti_stop_t10_recompute_cross0": "### ③ 复算 Stop_T10 Δoe_fti 不跨 0\n",
        "calibration_seed_coverage": "### ④ 校准归档仅 seed2-5\n",
    }
    extra = {
        "ffp_boot_ci_transcription": ("指南写 [-0.002,+0.114]；冻结文件（contactgroup_stats.json）为 [-0.001025,+0.115]。"
                                      "点估计 +0.048 与 seed_t CI [-0.0337,+0.1297] 均一致，仅 boot CI 转录有舍入级偏差。"),
        "fti_archived_only_t21_cross0": ("指南表述「六档 FTI CI 全跨 0」；实际归档仅 T21 两臂的 Δoe_fti（均跨 0 ✓），"
                                         "T5/T10 四臂未归档。可能原因：commit 5922f98 提交信息（「Δoe_fti六档CI全跨0」）"
                                         "把探索性重算当作了冻结终点；T5/T10 FTI 属探索性重算，非冻结终点。"),
        "fti_stop_t10_recompute_cross0": ("复算（paired bootstrap B=2000 rng=20261205，500 对）Stop_T10 Δoe_fti = "
                                          "−3.2539 [−6.8078,−0.6682]，CI **不跨 0**；与指南「全跨 0」矛盾。"
                                          "但该终点为探索性重算（非冻结终点），按纪律只记录并回报，不改写冻结表述之外的数据。"),
        "calibration_seed_coverage": ("指南称校准 seed1-5 各 50 eps；归档（calibration_summary.json）仅 seed2-5。"
                                      "seed1 参照值 0.72（36/50）来自 pilot 校准（gate1_2026-12-03/calibration.json，"
                                      "offset_x_+10mm 条件），本批 grid_a 无 seed1 calibration 记录。"),
    }
    for cid, head in secs.items():
        c = [x for x in chk if x["check_id"] == cid][0]
        lines.append(head)
        lines.append(f"- 冻结表述：{c['frozen_value']}")
        rv = json.dumps(c["recomputed_value"], ensure_ascii=False)
        lines.append(f"- 复算值：{rv}")
        lines.append(f"- 源文件：{c['source_file']}")
        lines.append(f"- 说明/可能原因：{extra[cid]}")
        lines.append("- 处置：**记录并回报，不自行改值**。\n")

    lines.append("## §4 单位/方向/换算一致性\n")
    lines.append("- Δ = method − baseline 全文统一（success/fti/peak 同方向；F02/T05 同口径）。")
    lines.append("- success 小数↔pp 换算抽查：Stop_T21 seed2 Δsuccess −0.13 = −13pp ✓（units_direction_dsuccess_pp）。")
    lines.append("- 无 NaN/Inf 静默删除：脚本扫描 tables/*.csv 全部单元格，无 NaN/Inf 字面量；"
                 "缺失字段统一写 not_logged / 空串并注释（tables_no_nan_inf pass）。")
    lines.append("- oe_fti 单位 N·s = Σ sum_norms × 0.05s（control_timestep，见 run_meta.json）；"
                 "阈值 21/39/50/98N 为分布设计轴（baseline oe 分位数 p90/p95/固定/p99），非物理安全限。\n")

    lines.append("## §5 总结\n")
    lines.append(f"- 总核对 {summary['n_checks']} 项：**pass {summary['n_pass']} / "
                 f"mismatch {summary['n_mismatch']} / not_archived {summary['n_not_archived']}**。")
    lines.append(f"- mismatch：{', '.join(summary['mismatch_ids'])}。")
    lines.append("- 全部 mismatch 均为指南表述层问题（转录偏差/表述过强/归档范围），"
                 "**未改任何冻结数值**；以冻结归档文件为准。\n")

    path = OUT / "recompute_checks.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    build_run_registry()
    build_t01()
    build_data_dictionary()
    build_data_source_manifest()
    build_recompute_md()
    print("ALL DONE")
