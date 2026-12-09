#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_oracle_m1c.py — Gate-M1c Oracle（Best-of-K）运行器（按预注册 §6，2026-12-08 冻结口径）。

冻结口径（数据产生前固定，详见 oracle/oracle_run_header.json）：
- 候选族 w：固定 L2 范数半径——w = r·u，u 为 28 维单位随机方向（沿用 calib_m0_5 惯例）；
  full_gaussian = 标准 N(0,I) 不约束范数。r∈{0.25,1.0,2.0} 三档 + full_gaussian 共 4 族互不等价。
- 每 try 独立 RNG：EpisodeRNGSync.seed_all_for_episode(env, ps, es, salt=f"m1c_oracle_v1:{offset}:{radius}:t{try_idx}")，
  env.reset(seed=es) 保证同一 (ps,es) 的 32 tries 共享初始状态；w 由 torch 全局流逐 chunk 采样，
  可由 try_seed 逐位复现（DDIM eta=0、controllable_noise=True，无隐藏随机源）。
- 底座路线：直接 base_policy(obs, w)（DPPOBasePolicyWrapper），不加载 SAC actor；
  policy_seed 仅用于初始状态/RNG 配对。
- 全程 NormalAdmittance@15N；每 try 前 flt.reset()（I=0 语义含衰减期 y）。
- 协议与 Phase-0 一致：qpos[9]+=dx → sim.forward() → env.step(zeros(7))；100 chunks×4 步无早停；
  corrected-force bulk extractor（EnvForceExtractor 统一接口）。
- Gate-M1c（冻结判定）：逐种子恢复率（前 16 tries 内 ≥1 成功即恢复）在 r=2.0 与 full_gaussian
  两个放开半径上均 ≥30% → PASS；主判定 +10mm，+15mm 单列报告。（保守读取，仿 M1b 双对照先例。）

用法：
  python run_oracle_m1c.py --smoke                          # 2 种子×2 tries×1 半径(+10mm) 验证
  python run_oracle_m1c.py --offset 10mm --radius 2.0       # 单 lane（141 种子×32 tries）
  python run_oracle_m1c.py --all                            # 8 lanes 顺序跑（不建议；并行用单 lane）
断点续跑：扫描已有 JSONL 的 (policy_seed, ep_seed, try_idx) 跳过已完成 try。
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
from src.steer_comply import EpisodeRNGSync, EnvForceExtractor, NormalAdmittance

OUT = "m1_gate_2026-12-07/oracle"
HARD_SEEDS = "m1_gate_2026-12-07/phase0/adm15_fail_seeds.json"
OFFSETS = {"10mm": 0.01, "15mm": 0.015}
RADII = ["0.25", "1.0", "2.0", "full_gaussian"]
TRIES = 32
DT = 0.05
NUT_ADR = 9
MAX_CHUNKS = 100
ACT = 4
SALT_BASE = "m1c_oracle_v1"
DEVICE = str(cfg.device)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sample_w(radius, device):
    """候选 w 采样（torch 全局流，已由 per-try salt 播种）。返回 (1,4,7) tensor。"""
    eps = torch.randn(1, ACT, cfg.action_dim, device=device)
    if radius == "full_gaussian":
        return eps
    r = float(radius)
    u = eps / eps.norm().clamp_min(1e-12)
    return r * u


def run_lane(offset_tag, radius, pairs, outdir, smoke=False):
    dx = OFFSETS[offset_tag]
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
    flt = NormalAdmittance(f_th=15.0)

    os.makedirs(outdir, exist_ok=True)
    tpath = os.path.join(outdir, f"tries_{offset_tag}_{radius.replace('.', 'p')}.jsonl")
    done = set()
    if os.path.exists(tpath):
        with open(tpath) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    done.add((d["policy_seed"], d["ep_seed"], d["try_idx"]))
                except Exception:
                    pass

    tries_per_seed = 2 if smoke else TRIES
    use_pairs = pairs[:2] if smoke else pairs
    total = len(use_pairs) * tries_per_seed
    n_done = 0
    t_start = time.time()
    with open(tpath, "a") as fout:
        for ps, es in use_pairs:
            for try_idx in range(tries_per_seed):
                if (ps, es, try_idx) in done:
                    n_done += 1
                    continue
                t0 = time.time()
                salt = f"{SALT_BASE}:{offset_tag}:{radius}:t{try_idx}"
                obs, try_seed = EpisodeRNGSync.seed_all_for_episode(env, ps, es, salt)
                q = sim.data.qpos.copy(); q[NUT_ADR] += dx; sim.data.qpos[:] = q; sim.forward()
                obs = env.step(np.zeros(7))[0]
                flt.reset()

                native = False
                first_succ_step = None
                oe_fti_acc = 0.0
                oe_ms_peak = 0.0
                oe_sum_peak = 0.0
                contact_steps = 0
                iv_steps = 0
                w_norms = []
                for ci in range(MAX_CHUNKS):
                    w = sample_w(radius, DEVICE)
                    w_norms.append(float(w.norm()))
                    obs_t = torch.as_tensor(obs[None, :] if obs.ndim == 1 else obs,
                                            dtype=torch.float32, device=DEVICE)
                    act = base_policy(obs_t, w, return_numpy=True)
                    a_chunk = np.asarray(act[0] if act.ndim == 3 else act).reshape(ACT, -1)
                    for si in range(ACT):
                        fr_pre = fx.read()
                        a_raw = np.asarray(a_chunk[si], dtype=np.float64)
                        a_use, finfo = flt.apply(a_raw, fr_pre)
                        ret = env.step(a_use)
                        obs, _, _, info_i = ret[0], ret[1], ret[2], ret[3]
                        fr_post = fx.read()
                        succ_i = bool(info_i.get('is_success', False))
                        native = native or succ_i
                        gstep = ci * ACT + si
                        if succ_i and first_succ_step is None:
                            first_succ_step = gstep
                        oe_fti_acc += fr_post["oe_sum_pegenv"]
                        oe_ms_peak = max(oe_ms_peak, fr_post["oe_ms"])
                        oe_sum_peak = max(oe_sum_peak, fr_post["oe_sum_pegenv"])
                        contact_steps += int(fr_post["oe_sum_pegenv"] > 0)
                        iv_steps += int(finfo["intervened"])
                rec = {
                    "policy_seed": int(ps), "ep_seed": int(es),
                    "offset": offset_tag, "radius": radius, "try_idx": int(try_idx),
                    "try_seed": int(try_seed), "salt": salt,
                    "success": bool(native),
                    "first_succ_step": first_succ_step,
                    "oe_fti": round(oe_fti_acc * DT, 4),
                    "oe_ms_peak": round(oe_ms_peak, 3),
                    "oe_sum_peak": round(oe_sum_peak, 3),
                    "oe_contact_steps": int(contact_steps),
                    "intervention_steps": int(iv_steps),
                    "intervention_episode": bool(iv_steps > 0),
                    "w_norm_mean": round(float(np.mean(w_norms)), 4),
                    "elapsed_s": round(time.time() - t0, 2),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1
                if n_done % 100 == 0 or n_done == total:
                    el = time.time() - t_start
                    print(f"[{offset_tag}/{radius}] {n_done}/{total} elapsed={el:.0f}s "
                          f"eta={el/max(n_done,1)*(total-n_done):.0f}s", flush=True)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--offset", type=str, default=None, choices=["10mm", "15mm"])
    ap.add_argument("--radius", type=str, default=None, choices=RADII)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pair-part", type=str, default=None,
                    help="并行分片 'i:n'：只跑 pairs 中下标 i mod n == 0 的种子（默认 None=全部）")
    ap.add_argument("--outdir", type=str, default=OUT)
    args = ap.parse_args()

    with open(HARD_SEEDS) as f:
        hard = json.load(f)
    pairs = [(s["policy_seed"], s["eval_ep_seed"]) for s in hard["seeds"]]
    assert len(pairs) == hard["count"] == 141, f"hard seeds mismatch: {len(pairs)}"
    if args.pair_part:
        pi, pn = args.pair_part.split(":")
        pi, pn = int(pi), int(pn)
        pairs = [p for idx, p in enumerate(pairs) if idx % pn == pi]
        print(f"[pair-part] {pi}:{pn} -> {len(pairs)} seeds")

    if args.smoke:
        lanes = [("10mm", "2.0")]
    elif args.all:
        lanes = [(o, r) for o in OFFSETS for r in RADII]
    else:
        assert args.offset and args.radius, "--offset and --radius required (or --smoke/--all)"
        lanes = [(args.offset, args.radius)]

    header = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": "Gate-M1c Oracle Best-of-K（底座 BC DP 路线，corrected force + synchronized RNG）",
        "hard_seeds_file": HARD_SEEDS,
        "hard_seeds_sha256": sha256_file(HARD_SEEDS),
        "n_hard_seeds": len(pairs),
        "offsets": {k: f"qpos[9]+={v}" for k, v in OFFSETS.items()},
        "radii": RADII,
        "radius_semantics": "固定 L2 范数半径：w=r·u，u=randn/‖randn‖（28 维，沿用 calib_m0_5 惯例）；"
                            "full_gaussian=标准 N(0,I) 不约束范数（E‖w‖≈√28≈5.29）",
        "tries_per_radius_per_seed": TRIES,
        "budget_total_tries": len(pairs) * len(RADII) * TRIES * len(OFFSETS),
        "rng": f"per-try salt=f'{SALT_BASE}:<offset>:<radius>:t<try_idx>' → EpisodeRNGSync.derive_seed；"
               "env.reset(seed=ep_seed) 共享初始状态；w 由 torch 全局流逐 chunk 采样，try_seed 可逐位复现",
        "base_policy": "DPPOBasePolicyWrapper(obs, w) 直接注入 DDIM 初始噪声；不加载 SAC actor；"
                       "controllable_noise=True, DDIM eta=0（无隐藏随机源）",
        "admittance": "NormalAdmittance(f_th=15.0) 全程开启，每 try reset()",
        "protocol": "与 Phase-0 一致：qpos 偏移→sim.forward→env.step(zeros(7))；100 chunks×4 步无早停；"
                    "corrected bulk extractor（EnvForceExtractor）",
        "metrics": "success(native is_success), first_succ_step, oe_fti(=Σ oe_sum_pegenv×0.05), "
                   "oe_ms_peak, oe_sum_peak, oe_contact_steps, intervention_steps/episode, w_norm_mean",
        "pass_at_k": "K∈{1,4,8,16,32} 从同一组 32 tries 累计（前 K 个 try 中成功数/K）",
        "gate_m1c_frozen": "逐种子恢复率（前 16 tries ≥1 成功即恢复）在 r=2.0 与 full_gaussian 两个放开半径上"
                           "均 ≥30% → PASS；主判定 +10mm，+15mm 单列报告（保守读取，仿 M1b 双对照先例）",
        "secondary_endpoint": "平均 Pass@16（全体 141 种子）与各半径逐种子恢复率均报告",
        "notes": "oracle 阶段无 Gate-M1a 恒等式要求；adm reset 正确性仍按 I=0 语义核验（含衰减期 y）",
    }
    hpath = os.path.join(args.outdir, "oracle_run_header.json")
    os.makedirs(args.outdir, exist_ok=True)
    if not os.path.exists(hpath):
        with open(hpath, "w") as f:
            json.dump(header, f, ensure_ascii=False, indent=2)
        print(f"[header] {hpath}")

    for o, r in lanes:
        print(f"[run] offset={o} radius={r} hard_seeds={len(pairs)} tries={TRIES}")
        run_lane(o, r, pairs, args.outdir, smoke=args.smoke)
        print(f"  lane {o}/{r} done")


if __name__ == "__main__":
    main()
