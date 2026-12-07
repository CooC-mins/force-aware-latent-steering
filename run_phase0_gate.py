#!/usr/bin/env python3
"""run_phase0_gate.py — M1 corrected+synchronized Phase-0 运行器（按预注册 2026-12-07）。

corrected force extraction（bulk 访问器）+ synchronized policy sampling（EpisodeRNGSync）。
7 臂：baseline / stop21 / damp21 / stop10 / adm10 / adm15 / adm21。
5 policy seeds（baseline 共同 96 万 ckpt）× eval seeds（默认 50000–50099）× +10mm。

用法：
  python run_phase0_gate.py --smoke          # 验证门小规模（s1, 10 seeds, baseline/stop21/adm15）
  python run_phase0_gate.py --seed 1 --arm adm15
  python run_phase0_gate.py --summary        # 汇总已产出的 episodes → phase0_summary
断点续跑：扫描已有 JSONL 的 ep_seed 跳过已完成 episode。
"""
import os, sys, warnings, time, math, json, hashlib, argparse
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np
import torch

from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
OmegaConf.register_new_resolver("now", lambda fmt="%Y-%m-%d": time.strftime(fmt), replace=True)
cfg = OmegaConf.load("cfg/robomimic/dsrl_square.yaml")
OmegaConf.resolve(cfg)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from utils import load_base_policy
from stable_baselines3.dsrl.dsrl import DSRL
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance
from gate1_filters import ForceStopFilter, ForceDampFilter

R = "logs/robomimic-dsrl"
OUT = "m1_gate_2026-12-07/phase0"
CKPTS = {
    1: f"{R}/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip",
    2: f"{R}/robomimic_square_dsrl_2026-11-22_14-47-33_2/2026-11-22_14-47-33_2/checkpoint/ft_policy_240000_steps.zip",
    3: f"{R}/robomimic_square_dsrl_2026-11-26_23-26-53_3/2026-11-26_23-26-53_3/checkpoint/ft_policy_240000_steps.zip",
    4: f"{R}/robomimic_square_dsrl_2026-11-28_17-44-40_4/2026-11-28_17-44-40_4/checkpoint/ft_policy_240000_steps.zip",
    5: f"{R}/robomimic_square_dsrl_2026-11-30_11-18-07_5/2026-11-30_11-18-07_5/checkpoint/ft_policy_240000_steps.zip",
}
ARMS = ["baseline", "stop21", "damp21", "stop10", "adm10", "adm15", "adm21"]
DT = 0.05
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
SALT = "m1_phase0_v1"

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def make_filter(arm):
    if arm == "baseline":
        return None
    if arm.startswith("stop"):
        return ("old", ForceStopFilter(float(arm[4:])))
    if arm.startswith("damp"):
        return ("old", ForceDampFilter(float(arm[4:])))
    if arm.startswith("adm"):
        return ("adm", NormalAdmittance(f_th=float(arm[3:])))
    raise ValueError(arm)

def h_bytes(arr):
    return hashlib.md5(np.ascontiguousarray(np.asarray(arr)).tobytes()).hexdigest()[:12]

def run_arm(policy_seed, arm, eval_seeds, outdir, offset_dx=OFFSET_DX):
    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                             dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    rob = e.robots[0]
    fx = EnvForceExtractor(sim)
    base_policy = load_base_policy(cfg)
    model = DSRL.load(CKPTS[policy_seed], env=None, device='cuda',
                      custom_objects={"diffusion_policy": base_policy})

    os.makedirs(outdir, exist_ok=True)
    epath = os.path.join(outdir, f"episodes_s{policy_seed}_{arm}.jsonl")
    done = set()
    if os.path.exists(epath):
        with open(epath) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["ep_seed"])
                except Exception:
                    pass
    kind_flt, flt = (None, None) if arm == "baseline" else make_filter(arm)

    with open(epath, "a") as fout:
        for ep_seed in eval_seeds:
            if ep_seed in done:
                continue
            t0 = time.time()
            obs, ep_rng_seed = EpisodeRNGSync.seed_all_for_episode(env, policy_seed, ep_seed, SALT)
            q = sim.data.qpos.copy(); q[NUT_ADR] += offset_dx; sim.data.qpos[:] = q; sim.forward()
            obs = env.step(np.zeros(7))[0]
            init_hash = h_bytes(obs)
            obs_b = obs[None, :] if obs.ndim == 1 else obs
            if flt is not None and kind_flt == "adm":
                flt.reset()

            steps = []
            act_hashes, obs_hashes = [], []
            native = False
            first_succ_step = None
            for ci in range(MAX_CHUNKS):
                with torch.no_grad():
                    act, _ = model.predict_diffused(obs_b, deterministic=False)
                a = act[0] if act.ndim == 2 else act
                a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
                for si in range(ACT):
                    fr_pre = fx.read()
                    a_raw = np.asarray(a_chunk[si], dtype=np.float64)
                    if flt is None:
                        a_use, finfo = a_raw, {"intervened": False, "type": None, "diff_norm": 0.0}
                    elif kind_flt == "old":
                        a_use, finfo = flt.apply(a_raw, fr_pre["oe_sum"])
                    else:
                        a_use, finfo = flt.apply(a_raw, fr_pre)
                    p0 = sim.data.site_xpos[rob.eef_site_id].copy()
                    ret = env.step(a_use)
                    obs, r_i, d_i, info_i = ret[0], ret[1], ret[2], ret[3]
                    p1 = sim.data.site_xpos[rob.eef_site_id].copy()
                    obs_b = obs[None, :] if obs.ndim == 1 else obs
                    fr_post = fx.read()
                    succ_i = bool(info_i.get('is_success', False))
                    native = native or succ_i
                    gstep = ci * ACT + si
                    if succ_i and first_succ_step is None:
                        first_succ_step = gstep
                    act_hashes.append(h_bytes(a_use))
                    obs_hashes.append(h_bytes(obs))
                    steps.append([
                        round(fr_pre["f_ctl_norm"], 3),
                        round(fr_pre["oe_sum"], 3),
                        round(fr_post["oe_sum_pegenv"], 3),
                        round(fr_post["oe_ms"], 3),
                        round(fr_post["ge_ms"], 3),
                        int(finfo["intervened"]),
                        finfo.get("type") or "",
                        round(float(np.linalg.norm(a_use - a_raw)), 5),
                        round(float(np.linalg.norm(p1 - p0)) * 1000, 3),
                        [round(float(x), 3) for x in fr_post["oe_normal"]],
                        int(succ_i),
                        round(fr_pre["cancel_ratio"], 4),
                        round(fr_pre["f_manipall_norm"], 3),
                        round(float(np.linalg.norm(fr_pre["f_ctl_vec"])), 3),
                    ])
            steps_arr = np.array([s[:5] + s[10:] for s in steps], dtype=object)
            oe_sum_post = np.array([s[2] for s in steps], dtype=float)
            oe_ms_post = np.array([s[3] for s in steps], dtype=float)
            f_ctl_pre = np.array([s[0] for s in steps], dtype=float)
            oe_sum_pre = np.array([s[1] for s in steps], dtype=float)
            iv_flags = np.array([s[5] for s in steps], dtype=int)
            cancel = np.array([s[11] for s in steps], dtype=float)
            ep = {
                "policy_seed": policy_seed, "arm": arm, "ep_seed": ep_seed,
                "ep_rng_seed": ep_rng_seed, "salt": SALT,
                "init_state_hash": init_hash,
                "act_hash": hashlib.md5("".join(act_hashes).encode()).hexdigest()[:16],
                "obs_hash": hashlib.md5("".join(obs_hashes).encode()).hexdigest()[:16],
                "success": bool(native),
                "first_succ_step": first_succ_step,
                "oe_fti": round(float(oe_sum_post.sum()) * DT, 4),
                "oe_ms_peak": round(float(oe_ms_post.max()), 3),
                "oe_sum_peak": round(float(oe_sum_post.max()), 3),
                "oe_contact_steps": int((oe_sum_post > 0).sum()),
                "f_ctl_peak": round(float(f_ctl_pre.max()), 3),
                "oe_sum_pre_peak": round(float(oe_sum_pre.max()), 3),
                "cancel_ratio_mean": round(float(cancel[oe_sum_post > 0].mean()), 4) if (oe_sum_post > 0).any() else 1.0,
                "intervention_steps": int(iv_flags.sum()),
                "intervention_episode": bool(iv_flags.any()),
                "steps": steps,
                "elapsed_s": round(time.time() - t0, 2),
            }
            fout.write(json.dumps(ep, ensure_ascii=False) + "\n")
            fout.flush()
    env.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="验证门小规模：seed1, eval 50000-50009, baseline/stop21/adm15")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arm", type=str, default=None)
    ap.add_argument("--eval-seeds", type=str, default="50000-50099")
    ap.add_argument("--outdir", type=str, default=OUT)
    args = ap.parse_args()
    lo, hi = args.eval_seeds.split("-")
    eval_seeds = list(range(int(lo), int(hi) + 1))
    if args.smoke:
        seeds, arms, eval_seeds = [1], ["baseline", "stop21", "adm15"], list(range(50000, 50010))
    else:
        seeds = [args.seed] if args.seed else [1, 2, 3, 4, 5]
        arms = [args.arm] if args.arm else ARMS
    header = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": "corrected force extraction + synchronized policy sampling（替代性重估）",
        "arms": arms, "policy_seeds": seeds, "eval_seeds": eval_seeds,
        "n_episodes_total": len(seeds) * len(arms) * len(eval_seeds),
        "offset": f"+{OFFSET_DX*1000:g}mm (qpos[9]+={OFFSET_DX}, 与 Gate 1 A 相同)",
        "rng_sync_salt": SALT,
        "force_extractor": "src/steer_comply/force_sensor.py (bulk accessor; 统一接口)",
        "max_chunks": MAX_CHUNKS, "act_steps": ACT, "dt_s": DT,
        "ckpts": {str(s): {"path": CKPTS[s], "sha256": sha256_file(CKPTS[s])} for s in seeds},
        "config_echo": {
            "quantity_note": "3500 = 5 policy seeds × 7 arms × 100 eval seeds × 单偏移条件(+10mm)；+15mm 仅用于 Oracle 阶段，不计入本 3500",
            "pairing_key": "(policy_seed, eval_ep_seed, init_state_hash)",
            "old_gate1a_merge": "不与旧非同步、错误力值 Gate 1 A 合并；不作独立复现合并",
        },
    }
    hpath = os.path.join(args.outdir, f"run_header_{seeds[0] if len(seeds)==1 else 'all'}.json")
    os.makedirs(args.outdir, exist_ok=True)
    if not os.path.exists(hpath):
        with open(hpath, "w") as f:
            json.dump(header, f, ensure_ascii=False, indent=2)
    for s in seeds:
        for arm in arms:
            print(f"[run] policy_seed={s} arm={arm} n={len(eval_seeds)}")
            t0 = time.time()
            run_arm(s, arm, eval_seeds, args.outdir)
            print(f"  done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
