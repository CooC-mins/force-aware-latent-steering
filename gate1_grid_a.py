#!/usr/bin/env python3
"""Gate 1 A 全网格评估 runner（执行单 07）。

5 个训练 seed × 7 臂（baseline + ForceDamp/ForceStop@{5,10,21}）× 配对 eval seeds，
+10mm offset 紧条件。幂等断点续跑：每臂一个 episodes_s{seed}_{arm}.jsonl，逐行 episode，
已完成的 ep_seed 跳过。逐 step 明细（10 字段 v2 格式）内嵌于 episode 行 `steps`，
paired bootstrap 所需全部输入可复原。

用法（在 hydra 之前剥离自定义参数，兼容 hydra argv）：
  python gate1_grid_a.py --seed 2 --arms baseline,ForceDamp_T10 --eval-seeds 50000-50049 --outdir gate1_grid_a_2026-12-05

产物：
  {outdir}/episodes_s{seed}_{arm}.jsonl   每臂 episode 行
  {outdir}/run_header.json                公共配置头（先写者为准，内容各进程一致）
  {outdir}/run_header_s{seed}.json        本进程 seed/arms/eval seeds 明细
"""
import os, sys, time, json, argparse, warnings, hashlib, traceback
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append("./dppo")

# ===== 自定义 CLI 参数（剥离后再交 hydra）=====
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True, choices=[1, 2, 3, 4, 5],
                help="训练 ckpt seed 1..5")
ap.add_argument("--arms", type=str, default="all",
                help="逗号分隔臂名，默认 all = 全部 7 臂")
ap.add_argument("--eval-seeds", type=str, required=True,
                help="eval seeds 范围（闭区间 50000-50049）或逗号列表")
ap.add_argument("--outdir", type=str, default="gate1_grid_a")
ARGS, _remaining = ap.parse_known_args()
sys.argv = [sys.argv[0]] + _remaining   # 剥离自定义参数，避免 hydra 报未知参数

import numpy as np, torch, hydra
from omegaconf import OmegaConf
import math
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from stable_baselines3 import DSRL
from utils import load_base_policy
from gate1_filters import ForceReader, ForceStopFilter, ForceDampFilter

DT = 0.05                      # 底层步长（fti 口径与 gate1_diagnostic 一致）
OFFSET_DX = 0.01               # +10mm 紧条件（固定）

# ===== 5 个 baseline ckpt（audit_export checkpoint_manifest 映射）=====
R = "logs/robomimic-dsrl"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}

# ===== 7 臂定义 =====
ARMS = {
    "baseline":      {"filter": None},
    "ForceDamp_T5":  {"filter": "damp", "threshold": 5},
    "ForceDamp_T10": {"filter": "damp", "threshold": 10},
    "ForceDamp_T21": {"filter": "damp", "threshold": 21},
    "ForceStop_T5":  {"filter": "stop", "threshold": 5},
    "ForceStop_T10": {"filter": "stop", "threshold": 10},
    "ForceStop_T21": {"filter": "stop", "threshold": 21},
}

def make_filter(spec):
    """按臂 spec 构造滤波器（参照 gate1_pilot_v2.py）。"""
    f = spec["filter"]
    if f == "stop":
        return ForceStopFilter(spec["threshold"])
    if f == "damp":
        return ForceDampFilter(spec["threshold"])
    return None

def parse_eval_seeds(s):
    """'50000-50049'（闭区间）或 '50000,50001,...'。"""
    s = s.strip()
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",") if x.strip()]

def sha256_file(path):
    """流式 sha256（455MB ckpt 也可用）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()

def git_commit():
    """不调用 git 命令（禁止 git 操作），直接读 .git 文件解析 HEAD。"""
    try:
        head = open(".git/HEAD").read().strip()
        if head.startswith("ref: "):
            ref = head[5:].strip()
            p = os.path.join(".git", ref)
            if os.path.exists(p):
                return open(p).read().strip()
            for line in open(".git/packed-refs"):
                if line.startswith("#"):
                    continue
                parts = line.strip().split(" ")
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
        return head   # detached HEAD：HEAD 即 commit hash
    except Exception:
        return "unknown"

def write_run_headers(outdir, seed, arms, eval_seeds):
    """公共头 run_header.json（先写者为准，内容跨进程一致，避免 4-lane 竞态）+ 本进程明细。"""
    common = {
        "git_commit": git_commit(),
        "ckpt_manifest_path": "audit_export_2026-12-02/checkpoint_manifest.csv",
        "ckpts": {str(s): {"path": p, "sha256": sha256_file(p)} for s, p in CKPTS.items()},
        "offset_dx_m": OFFSET_DX, "offset_note": "+10mm x 偏移紧条件（env.reset(seed)→qpos[9]+=0.01→sim.forward()→env.step(zeros(7)) 同步 obs）",
        "eval_seed_pool": "50000-50099",
        "filters_code_sha256": sha256_file("gate1_filters.py"),
        "runner_code_sha256": sha256_file(os.path.abspath(__file__)),
        "dt": DT,
        "deterministic": False,
        "ignore_done": True,
        "arms_all": list(ARMS.keys()),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    hdr_path = os.path.join(outdir, "run_header.json")
    if not os.path.exists(hdr_path):     # 先写者为准；公共内容各进程一致
        with open(hdr_path, "w") as f:
            json.dump(common, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, f"run_header_s{seed}.json"), "w") as f:
        json.dump({**common, "seed": seed, "arms": arms, "eval_seeds": eval_seeds},
                  f, ensure_ascii=False, indent=2)
    return common

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    MAX_CHUNKS = int(cfg.env.max_episode_steps / cfg.act_steps)
    ACT = int(cfg.act_steps)
    OUTDIR = ARGS.outdir
    SEED = ARGS.seed
    EVAL_SEEDS = parse_eval_seeds(ARGS.eval_seeds)
    arms = list(ARMS.keys()) if ARGS.arms == "all" else [a.strip() for a in ARGS.arms.split(",")]
    for a in arms:
        assert a in ARMS, f"未知臂 {a}；可选：{list(ARMS.keys())}"
    os.makedirs(OUTDIR, exist_ok=True)
    ckpt = CKPTS[SEED]
    assert os.path.exists(ckpt), f"ckpt 不存在: {ckpt}"
    write_run_headers(OUTDIR, SEED, arms, EVAL_SEEDS)

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    reader = ForceReader(sim)
    rob = e.robots[0]
    nut_adr = 9

    base_policy = load_base_policy(cfg)
    t0 = time.time()
    model = DSRL.load(ckpt, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
    model.diffusion_policy = base_policy
    print(f"[load] seed{SEED} ckpt loaded in {time.time()-t0:.1f}s: {ckpt}", flush=True)

    total = len(arms) * len(EVAL_SEEDS)
    done_global = 0
    t_global = time.time()
    ep_secs = []
    for arm in arms:
        spec = ARMS[arm]
        T = spec.get("threshold")
        epath = f"{OUTDIR}/episodes_s{SEED}_{arm}.jsonl"
        done_seeds = set()
        if os.path.exists(epath):
            with open(epath) as f:
                for line in f:
                    try:
                        done_seeds.add(json.loads(line)["ep_seed"])
                    except Exception:
                        pass
        todo = [s for s in EVAL_SEEDS if s not in done_seeds]
        print(f"=== s{SEED} {arm}: {len(done_seeds)} done, {len(todo)} todo", flush=True)
        if not todo:
            done_global += len(done_seeds)
            continue
        flt = make_filter(spec)
        f_out = open(epath, "a", buffering=1)
        try:
            with torch.no_grad():
                for i, ep_seed in enumerate(todo):
                    t_ep = time.time()
                    row = {"seed": SEED, "arm": arm, "filter": spec["filter"],
                           "threshold": T, "ep_seed": ep_seed, "dx_m": OFFSET_DX}
                    try:
                        ret = env.reset(seed=ep_seed)
                        obs = ret[0] if isinstance(ret, tuple) else ret
                        # +10mm offset：复位后移动 nut 并 zero-step 同步 obs
                        q = sim.data.qpos.copy()
                        q[nut_adr] += OFFSET_DX
                        sim.data.qpos[:] = q
                        sim.forward()
                        ret2 = env.step(np.zeros(7))
                        obs = ret2[0]
                        init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
                        obs_b = obs[None, :] if obs.ndim == 1 else obs
                        steps = []
                        native = False
                        first_succ_step = None
                        ep_len = 0
                        for ci in range(MAX_CHUNKS):
                            act, _ = model.predict_diffused(obs_b, deterministic=False)
                            a = act[0] if act.ndim == 2 else act
                            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
                            for si in range(ACT):
                                fr_pre = reader.read()
                                a_raw = np.asarray(a_chunk[si], dtype=np.float64)
                                if flt is not None:
                                    a_use, finfo = flt.apply(a_raw, fr_pre["oe_sum"])
                                else:
                                    a_use, finfo = a_raw, {"intervened": False, "type": None, "diff_norm": 0.0}
                                p0 = sim.data.site_xpos[rob.eef_site_id].copy()
                                ret = env.step(a_use)
                                obs, r_i, d_i, info_i = ret[0], ret[1], ret[2], ret[3]
                                p1 = sim.data.site_xpos[rob.eef_site_id].copy()
                                obs_b = obs[None, :] if obs.ndim == 1 else obs
                                fr_post = reader.read()
                                succ_i = bool(info_i.get('is_success', False))
                                gidx = ep_len * ACT + si
                                if succ_i and first_succ_step is None:
                                    first_succ_step = gidx
                                steps.append([
                                    round(fr_pre["oe_sum"], 3),
                                    round(fr_post["oe_sum"], 3), round(fr_post["oe_ms"], 3),
                                    round(fr_post["ge_ms"], 3),
                                    int(finfo["intervened"]), finfo["type"] or "",
                                    round(finfo["diff_norm"], 4),
                                    round(float(np.linalg.norm(p1 - p0)) * 1000, 2),
                                    [round(x, 3) for x in (fr_post["oe_normal"] or [0, 0, 0])],
                                    int(succ_i),
                                ])
                                if succ_i:
                                    native = True
                            ep_len += 1
                        # ===== 紧凑指标（口径同 gate1_diagnostic.parse）=====
                        f_pre = np.array([s[0] for s in steps])
                        oe_sum = np.array([s[1] for s in steps])
                        oe_ms = np.array([s[2] for s in steps])
                        ge_ms = np.array([s[3] for s in steps])
                        intv = np.array([s[4] for s in steps])
                        dnorm = np.array([s[6] for s in steps])
                        n = len(steps)
                        contact = f_pre > 0
                        contact_steps = int(contact.sum())
                        n_int = int((intv > 0).sum())
                        int_df_mean = int_ineff = None
                        if n_int:
                            df = oe_sum[intv > 0] - f_pre[intv > 0]   # 干预步 Δf = 步后力 − 决策力
                            int_df_mean = round(float(df.mean()), 4)
                            int_ineff = round(float((df >= 0).mean()), 5)   # 无效触发率=Δf≥0 占比
                        exceed_steps = None if T is None else int((oe_sum > T).sum())  # 越限步=步后 oe_sum>T；baseline 记 NA
                        row.update({
                            "init_state_hash": init_hash,
                            "success_native": int(native),
                            "first_success_env_step": first_succ_step,
                            "first_success_chunk": (first_succ_step // ACT) if first_succ_step is not None else None,
                            "oe_ms_peak": round(float(oe_ms.max()), 3) if n else None,
                            "oe_sum_peak": round(float(oe_sum.max()), 3) if n else None,
                            "oe_fti": round(float(oe_sum.sum()) * DT, 4) if n else None,
                            "contact_steps": contact_steps,
                            "ge_flag": int(n and (ge_ms > 0).any()),
                            "ge_peak": round(float(ge_ms.max()), 3) if n else None,
                            "n_intervened": n_int,
                            "intervention_rate_all": round(n_int / max(n, 1), 5),
                            "intervention_rate_contact": round(n_int / max(contact_steps, 1), 5) if contact_steps else 0.0,
                            "int_dnorm_mean": round(float(dnorm[intv > 0].mean()), 4) if n_int else 0.0,
                            "int_df_mean": int_df_mean,
                            "int_ineffective_rate": int_ineff,
                            "exceed_steps": exceed_steps,
                            "exceed_rate": None if exceed_steps is None else round(exceed_steps / max(n, 1), 5),
                            "n_steps": n,
                            "steps": steps,
                        })
                    except Exception as ex:
                        row["error"] = repr(ex)
                        row["traceback_tail"] = traceback.format_exc()[-500:]
                        print(f"  [ERROR] s{SEED} {arm} seed={ep_seed}: {ex!r}", flush=True)
                    f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f_out.flush()
                    ep_secs.append(time.time() - t_ep)
                    done_global += 1
                    if (i + 1) % 10 == 0 or i == len(todo) - 1:
                        el = time.time() - t_global
                        eta = el / done_global * (total - done_global)
                        print(f"  s{SEED} {arm} {i+1}/{len(todo)} global={done_global}/{total} "
                              f"ep_avg={np.mean(ep_secs):.1f}s elapsed={el/60:.1f}m eta={eta/60:.1f}m", flush=True)
        except KeyboardInterrupt:
            print(f"[INTERRUPT] s{SEED} {arm}; 已落盘可续跑", flush=True)
            f_out.close()
            raise
        f_out.close()
    env.close()
    print(f"[ALL DONE] s{SEED} {done_global}/{total}, ep_avg={np.mean(ep_secs):.1f}s, total={time.time()-t_global:.0f}s", flush=True)

if __name__ == "__main__":
    main()
