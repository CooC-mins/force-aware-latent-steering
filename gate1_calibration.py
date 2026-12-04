#!/usr/bin/env python3
"""Gate 1 紧条件 calibration（执行单 05 §四）。
baseline seed1 96 万 ckpt，条件：default → nut 初始位姿 +x 偏移 0.01/0.02(/0.03) m；
每条件 50 个 eval seeds（50000~50049），找 baseline native success ∈ [0.3, 0.8] 的紧条件。
偏移实现：reset 后传送 SquareNut（free joint qposadr=9，仅改 xy，z/quat 不变），sim.forward()，
再 step 一次零动作刷新 obs；同一条件内各 seed 偏移一致 → 配对成立。
只评估、不训练。输出 gate1_2026-12-03/calibration.json。
"""
import os, sys, time, json, warnings, hashlib
warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.append("./dppo")
import numpy as np, torch, hydra
from omegaconf import OmegaConf
import math
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)
from env_utils import ObservationWrapperRobomimic, make_robomimic_env
from stable_baselines3 import DSRL
from utils import load_base_policy

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
SEEDS = list(range(50000, 50050))
OUTDIR = "gate1_2026-12-03"
# (条件名, dx, dy) 单位米
CONDITIONS = [("default", 0.0, 0.0), ("offset_x_+10mm", 0.01, 0.0), ("offset_x_+20mm", 0.02, 0.0)]
ESCALATE = [("offset_x_+30mm", 0.03, 0.0), ("offset_xy_+20mm", 0.02, 0.02)]

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    MAX_CHUNKS = int(cfg.env.max_episode_steps / cfg.act_steps)
    ACT = int(cfg.act_steps)
    os.makedirs(OUTDIR, exist_ok=True)

    env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                             low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path)
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    e = env
    while hasattr(e, 'env'):
        e = e.env
    sim = e.sim
    nut_adr = 9   # SquareNut_joint0 qposadr（审计实测）

    base_policy = load_base_policy(cfg)
    model = DSRL.load(CKPT, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
    model.diffusion_policy = base_policy

    def run_condition(name, dx, dy):
        rows = []
        t0 = time.time()
        with torch.no_grad():
            for ep_seed in SEEDS:
                ret = env.reset(seed=ep_seed)
                obs = ret[0] if isinstance(ret, tuple) else ret
                if dx or dy:
                    q = sim.data.qpos.copy()
                    q[nut_adr] += dx
                    q[nut_adr + 1] += dy
                    sim.data.qpos[:] = q
                    sim.forward()
                    # 刷新 obs（零动作一步，螺母静置桌面不受扰）
                    ret2 = env.step(np.zeros(7))
                    obs = ret2[0]
                init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
                obs_b = obs[None, :] if obs.ndim == 1 else obs
                native = False
                for ci in range(MAX_CHUNKS):
                    act, _ = model.predict_diffused(obs_b, deterministic=False)
                    a = act[0] if act.ndim == 2 else act
                    a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
                    for si in range(ACT):
                        ret = env.step(a_chunk[si])
                        obs = ret[0]
                        obs_b = obs[None, :] if obs.ndim == 1 else obs
                        if bool(ret[3].get('is_success', False)):
                            native = True
                rows.append({"ep_seed": ep_seed, "success_native": int(native), "init_hash": init_hash})
            sr = float(np.mean([r["success_native"] for r in rows]))
        print(f"[calib] {name} (dx={dx}m={dx*1000:.0f}mm, dy={dy}m={dy*1000:.0f}mm): "
              f"success={sr:.3f} ({int(sr*len(rows))}/{len(rows)}), {time.time()-t0:.0f}s", flush=True)
        return {"condition": name, "dx_m": dx, "dy_m": dy, "dx_mm": dx*1000, "dy_mm": dy*1000,
                "n": len(rows), "success": sr, "rows": rows}

    results = []
    tight = None
    for name, dx, dy in CONDITIONS:
        res = run_condition(name, dx, dy)
        results.append(res)
        if 0.3 <= res["success"] <= 0.8 and name != "default":
            tight = res
            break
        if name == "default" and 0.3 <= res["success"] <= 0.8:
            tight = res   # default 落界内也用，但继续跑偏移组作参照
    # 若前三组都不在区间内，逐组升级
    for name, dx, dy in ESCALATE:
        if tight is not None:
            break
        res = run_condition(name, dx, dy)
        results.append(res)
        if 0.3 <= res["success"] <= 0.8:
            tight = res
            break
    out = {"results": [{k: v for k, v in r.items() if k != "rows"} for r in results],
           "tight_condition": tight["condition"] if tight else None,
           "tight_dx_m": tight["dx_m"] if tight else None,
           "tight_dy_m": tight["dy_m"] if tight else None,
           "tight_success": tight["success"] if tight else None,
           "note": "紧条件选择：首个 success∈[0.3,0.8] 的非默认条件；若 default 即落界内仍跑偏移组作参照"}
    with open(f"{OUTDIR}/calibration.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    # 详细行单独存
    with open(f"{OUTDIR}/calibration_episodes.jsonl", "w") as f:
        for r in results:
            for row in r["rows"]:
                row2 = dict(row); row2["condition"] = r["condition"]
                f.write(json.dumps(row2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items()}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
