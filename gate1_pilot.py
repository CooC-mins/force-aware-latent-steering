#!/usr/bin/env python3
"""Gate 1 pilot（执行单 05 §五）：紧条件上 3 臂 × 4 阈值 × 100 配对 episodes。
臂：baseline（无滤波）、ForceDamp@{21,39,50,98}、ForceStop@{21,39,50,98}（共 9 组运行）。
ckpt：baseline seed1 ft_policy_240000；条件：读 calibration.json 的紧条件偏移。
每底层步记录（干预日志口径）：f_pre(决策力)、oe_sum/oe_ms/oe_normal(步后)、ge_ms、
intervened/itype/diff_norm/disp_mm。逐 episode 落盘、断点续评。不训练。
"""
import os, sys, time, json, warnings, hashlib, traceback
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
from gate1_filters import ForceReader, ForceStopFilter, ForceDampFilter

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
SEEDS = list(range(50000, 50100))
THRESHOLDS = [21.0, 39.0, 50.0, 98.0]
OUTDIR = "gate1_2026-12-03"
ARMS = [("baseline", None, None)] + \
       [("ForceDamp", "damp", T) for T in THRESHOLDS] + \
       [("ForceStop", "stop", T) for T in THRESHOLDS]

@hydra.main(config_path="cfg/robomimic", config_name="dsrl_square.yaml", version_base=None)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    MAX_CHUNKS = int(cfg.env.max_episode_steps / cfg.act_steps)
    ACT = int(cfg.act_steps)
    os.makedirs(OUTDIR, exist_ok=True)

    calib = json.load(open(f"{OUTDIR}/calibration.json"))
    assert calib.get("tight_condition"), "calibration 未找到紧条件，先跑 gate1_calibration.py"
    dx, dy = calib["tight_dx_m"], calib["tight_dy_m"]
    print(f"[pilot] 紧条件: {calib['tight_condition']} (dx={dx}m, dy={dy}m, calib success={calib['tight_success']})", flush=True)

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
    model = DSRL.load(CKPT, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
    model.diffusion_policy = base_policy

    total = len(ARMS) * len(SEEDS)
    done_global = 0
    t_global = time.time()
    for arm_name, ftype, T in ARMS:
        tag = arm_name if T is None else f"{arm_name}_T{int(T)}"
        epath = f"{OUTDIR}/pilot_episodes_{tag}.jsonl"
        done_seeds = set()
        if os.path.exists(epath):
            with open(epath) as f:
                for line in f:
                    try:
                        done_seeds.add(json.loads(line)['ep_seed'])
                    except Exception:
                        pass
        todo = [s for s in SEEDS if s not in done_seeds]
        print(f"=== {tag}: {len(done_seeds)} done, {len(todo)} todo", flush=True)
        if not todo:
            done_global += len(done_seeds)
            continue
        flt = None
        if ftype == "stop":
            flt = ForceStopFilter(T)
        elif ftype == "damp":
            flt = ForceDampFilter(T)
        f_out = open(epath, "a", buffering=1)
        try:
            with torch.no_grad():
                for i, ep_seed in enumerate(todo):
                    row = {"arm": arm_name, "filter": ftype, "threshold": T, "ep_seed": ep_seed,
                           "dx_m": dx, "dy_m": dy}
                    try:
                        ret = env.reset(seed=ep_seed)
                        obs = ret[0] if isinstance(ret, tuple) else ret
                        if dx or dy:
                            q = sim.data.qpos.copy()
                            q[nut_adr] += dx
                            q[nut_adr + 1] += dy
                            sim.data.qpos[:] = q
                            sim.forward()
                            ret2 = env.step(np.zeros(7))
                            obs = ret2[0]
                        init_hash = hashlib.md5(np.ascontiguousarray(obs).tobytes()).hexdigest()[:12]
                        obs_b = obs[None, :] if obs.ndim == 1 else obs
                        steps = []
                        proxy = native = False
                        ep_len = 0
                        n_int = 0
                        dnorms = []
                        acts_exec = []
                        for ci in range(MAX_CHUNKS):
                            act, _ = model.predict_diffused(obs_b, deterministic=False)
                            a = act[0] if act.ndim == 2 else act
                            a_chunk = a.reshape(ACT, -1) if a.ndim == 1 else a
                            chunk_rew = 0.0
                            for si in range(ACT):
                                fr_pre = reader.read()          # 决策力 = 上一步后状态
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
                                fr_post = reader.read()         # 步后力（主指标口径）
                                steps.append([
                                    round(fr_pre["oe_sum"], 3),
                                    round(fr_post["oe_sum"], 3), round(fr_post["oe_ms"], 3),
                                    round(fr_post["ge_ms"], 3),
                                    int(finfo["intervened"]), finfo["type"] or "",
                                    round(finfo["diff_norm"], 4),
                                    round(float(np.linalg.norm(p1 - p0)) * 1000, 2),
                                    [round(x, 3) for x in (fr_post["oe_normal"] or [0, 0, 0])],
                                ])
                                chunk_rew += r_i
                                acts_exec.append(a_use)
                                if finfo["intervened"]:
                                    n_int += 1
                                    dnorms.append(finfo["diff_norm"])
                                if bool(info_i.get('is_success', False)):
                                    native = True
                            ep_len += 1
                            if chunk_rew > -cfg.env.reward_offset:
                                proxy = True
                        acts_exec = np.array(acts_exec)
                        row.update({
                            "init_state_hash": init_hash,
                            "success_native": int(native), "success_proxy": int(proxy),
                            "ep_len_chunks": ep_len,
                            "n_intervened": n_int,
                            "intervention_rate": round(n_int / max(len(steps), 1), 4),
                            "intervention_diff_norm_mean": round(float(np.mean(dnorms)), 4) if dnorms else 0.0,
                            "act_mean_abs": round(float(np.abs(acts_exec).mean()), 4),
                            "steps": steps,
                        })
                    except Exception as ex:
                        row["error"] = repr(ex)
                        row["traceback_tail"] = traceback.format_exc()[-500:]
                        print(f"  [ERROR] {tag} seed={ep_seed}: {ex!r}", flush=True)
                    f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f_out.flush()
                    done_global += 1
                    if (i + 1) % 20 == 0 or i == len(todo) - 1:
                        el = time.time() - t_global
                        eta = el / done_global * (total - done_global)
                        print(f"  {tag} {i+1}/{len(todo)} global={done_global}/{total} "
                              f"elapsed={el/3600:.2f}h eta={eta/3600:.2f}h", flush=True)
        except KeyboardInterrupt:
            print(f"[INTERRUPT] {tag}; 已落盘可续评", flush=True)
            f_out.close()
            raise
        f_out.close()
    env.close()
    print(f"[ALL DONE] {done_global}/{total}, {time.time()-t_global:.0f}s", flush=True)

if __name__ == "__main__":
    main()
