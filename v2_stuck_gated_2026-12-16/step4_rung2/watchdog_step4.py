#!/usr/bin/env python3
"""Step 4 无人值守看门狗（v2，2026-12-23；2026-12-24 参数化以支持独立 run 目录）。

自治进程（setsid 脱离会话），职责：
1. 存活监控：训练进程异常退出（无 TRAIN_DONE 标记）→ 写 ALERT 并退出；
2. 早停保护（可选）：iter>=15 且连续 3 个 iter 的 succ_rate_last200 < early_stop_thresh
   → SIGTERM 停训，写 ALERT_early_stop（early_stop_thresh<0 时完全关闭早停）；
3. 完成接力：检测到 TRAIN_DONE → 宽限等待人工接管 → 若无人完成评估，
   自动跑 eval_step4.py（79500-79599，100 局，显式校验封箱段禁触）
   → analyze_step4.py → STEP4_AUTO_SUMMARY.md；
4. 全局超时自毁（global_hours<=0 时关闭）。全程写 watchdog.log（append-only）。

看门狗不修改既有训练日志；停训只发 SIGTERM。支持 --train-pid 精确盯死指定训练进程，
避免 pgrep 误匹配其它 run。
"""
import argparse
import json
import os
import signal
import subprocess
import time

BASE = "/data/coding/dsrl"
DEFAULT_OUT = f"{BASE}/v2_stuck_gated_2026-12-16/step4_rung2"
PY = "/data/miniconda/envs/dsrl/bin/python"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=DEFAULT_OUT)
    ap.add_argument("--train-pid", type=int, default=0,
                    help="精确监控的训练进程 PID（推荐；0 则退回 pgrep 匹配）")
    ap.add_argument("--match", default="train_rung2_ppo.py --total_episodes")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--global-hours", type=float, default=9.0,
                    help="看门狗全局寿命（小时），<=0 表示不自毁")
    ap.add_argument("--grace", type=float, default=600.0, help="TRAIN_DONE 后人工接管宽限秒数")
    ap.add_argument("--early-stop-thresh", type=float, default=0.20,
                    help="succ200 早停阈值；<0 关闭早停")
    ap.add_argument("--tag", default="", help="eval/analyze 臂后缀")
    return ap.parse_args()


args = parse_args()
OUT = args.outdir
TRAIN_LOG = f"{OUT}/train.log"
ITERS = f"{OUT}/step4_iters.jsonl"
ARM_NAME = "rung2" + args.tag
EVAL_JSONL = f"{OUT}/step4_{ARM_NAME}.jsonl"
WLOG = f"{OUT}/watchdog.log"
INTERVAL = args.interval
EARLY_STOP_MIN_ITER = 15
EARLY_STOP_CONSEC = 3

t_start = time.time()


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    with open(WLOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def train_pid():
    if args.train_pid > 0:
        try:
            os.kill(args.train_pid, 0)
            with open(f"/proc/{args.train_pid}/cmdline", "rb") as f:
                return args.train_pid if b"train_rung2_ppo.py" in f.read() else None
        except (ProcessLookupError, FileNotFoundError):
            return None
    try:
        out = subprocess.check_output(["pgrep", "-f", args.match], text=True)
        pids = [int(p) for p in out.split() if int(p) != os.getpid()]
        return pids[0] if pids else None
    except subprocess.CalledProcessError:
        return None


def train_done():
    if not os.path.exists(TRAIN_LOG):
        return False
    with open(TRAIN_LOG, "rb") as f:
        f.seek(max(0, os.path.getsize(TRAIN_LOG) - 4096))
        return b"TRAIN_DONE" in f.read()


def last_iters(n):
    if not os.path.exists(ITERS):
        return []
    rows = []
    with open(ITERS) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows[-n:]


def eval_lines():
    if not os.path.exists(EVAL_JSONL):
        return 0
    with open(EVAL_JSONL) as f:
        return sum(1 for _ in f)


def run_analysis_only():
    r = subprocess.run([PY, f"{BASE}/v2_stuck_gated_2026-12-16/step4_rung2/analyze_step4.py",
                        "--step4-dir", OUT, "--tag", args.tag],
                       cwd=BASE, capture_output=True, text=True)
    return r


def run_eval_and_analysis():
    log(f"启动自动评估：eval_step4.py --ckpt {OUT}/ckpt_latest.pt (79500-79599, tag='{args.tag}')")
    subprocess.run([PY, f"{BASE}/v2_stuck_gated_2026-12-16/step4_rung2/eval_step4.py",
                    "--ckpt", f"{OUT}/ckpt_latest.pt", "--tag", args.tag],
                   cwd=BASE, stdout=open(f"{OUT}/eval_step4{args.tag}.log", "a"),
                   stderr=subprocess.STDOUT)
    n = eval_lines()
    log(f"评估结束，jsonl 行数={n}")
    if n < 100:
        log("ALERT: 评估 jsonl 不足 100 行，跳过分析")
        return
    log("启动分析：analyze_step4.py")
    r = run_analysis_only()
    summary_path = f"{OUT}/STEP4_AUTO_SUMMARY{args.tag}.md"
    with open(summary_path, "a") as f:
        f.write(f"# Step 4 自动摘要（看门狗生成，{time.strftime('%Y-%m-%d %H:%M')}）\n\n")
        f.write("```\n" + r.stdout[-6000:] + "\n```\n")
        if r.returncode != 0:
            f.write("\n## 分析脚本 stderr\n```\n" + r.stderr[-2000:] + "\n```\n")
    log(f"分析完成 -> {os.path.basename(summary_path)}")


def main():
    log(f"看门狗启动 pid={os.getpid()} sid={os.getsid(0)} outdir={OUT} "
        f"train_pid_arg={args.train_pid} early_stop={args.early_stop_thresh} "
        f"global_hours={args.global_hours}")
    bad_streak = 0
    done_since = None
    while True:
        if args.global_hours > 0 and time.time() - t_start > args.global_hours * 3600:
            log(f"全局超时 {args.global_hours}h，看门狗自毁")
            return
        time.sleep(INTERVAL)
        pid = train_pid()
        done = train_done()
        rows = last_iters(1)
        latest = rows[0] if rows else {}
        if int(time.time() - t_start) % 1800 < INTERVAL:
            log(f"心跳: train_pid={pid} done={done} "
                f"iter={latest.get('iter')} succ200={latest.get('succ_rate_last200')}")

        if done:
            if done_since is None:
                done_since = time.time()
                log(f"检测到 TRAIN_DONE，进入完成接力（{args.grace:.0f}s 宽限等待人工接管）")
            if time.time() - done_since >= args.grace:
                if eval_lines() >= 100:
                    log("评估 jsonl 已达 100 行（人工已接管评估），仅补分析")
                    run_analysis_only()
                    return
                if os.path.exists(EVAL_JSONL):
                    log("评估文件已存在（人工接管中），等待其达到 100 行")
                    t0 = time.time()
                    while eval_lines() < 100 and time.time() - t0 < 3600:
                        time.sleep(INTERVAL)
                    log(f"等待结束，jsonl 行数={eval_lines()}")
                    if eval_lines() >= 100:
                        run_analysis_only()
                    return
                run_eval_and_analysis()
                return
            continue

        if pid is None:
            log("ALERT: 训练进程消失且无 TRAIN_DONE —— 异常退出，现场见 train.log 尾部")
            tail = ""
            if os.path.exists(TRAIN_LOG):
                with open(TRAIN_LOG, "rb") as f:
                    f.seek(max(0, os.path.getsize(TRAIN_LOG) - 3000))
                    tail = f.read().decode(errors="replace")
            with open(f"{OUT}/ALERT_abnormal_exit.txt", "w") as f:
                f.write(f"time={time.strftime('%Y-%m-%d %H:%M:%S')}\n\n train.log tail:\n{tail}")
            return

        if args.early_stop_thresh < 0:
            continue
        rows = last_iters(EARLY_STOP_CONSEC)
        if (len(rows) == EARLY_STOP_CONSEC
                and rows[-1]["iter"] >= EARLY_STOP_MIN_ITER
                and all(r.get("succ_rate_last200", 1.0) < args.early_stop_thresh for r in rows)):
            bad_streak += 1
        else:
            bad_streak = 0
        if bad_streak >= 2:
            log(f"ALERT_EARLY_STOP: iter={rows[-1]['iter']} 连续 {EARLY_STOP_CONSEC} 个 iter "
                f"succ200<{args.early_stop_thresh}，SIGTERM 停训 pid={pid}")
            os.kill(pid, signal.SIGTERM)
            time.sleep(30)
            with open(f"{OUT}/ALERT_early_stop.txt", "w") as f:
                f.write(f"time={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"reason=succ_rate_last200<{args.early_stop_thresh} "
                        f"for {EARLY_STOP_CONSEC} consecutive iters "
                        f"(rows={json.dumps(rows)})\n"
                        f"ckpt_latest.pt 保留最近迭代，可断点诊断。\n")
            return


if __name__ == "__main__":
    main()
