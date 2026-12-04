#!/usr/bin/env python3
"""Gate 1 pilot v2（执行单 06）：带首次成功时间记录 + 条件参数（位姿偏移/接触刚度）的通用运行器。
读取 jobs JSON（chain 生成），每 job = 一个条件 × 一组臂。逐 episode 落盘、断点续跑。
step 记录 v2：[f_pre, oe_sum_post, oe_ms_post, ge_ms_post, intervened, itype, dnorm, disp_mm, oe_normal, is_success]
首次成功时间 = 首个 is_success=True 的底层步（chunk = idx//4，env step = idx）。
刚度参数：stiff≠1 时，SquareNut + peg（无名）geom 的 solref timeconst /= stiff（约束变硬代理），
确切参数记录在每 job 输出头与报告中。不训练。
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
from gate1_filters import ForceReader, ForceStopFilter, ForceDampFilter, ContactFreezeFilter, ContactDampHalfFilter

CKPT = "logs/robomimic-dsrl/robomimic_square_dsrl_2026-11-17_21-11-19_1/2026-11-17_21-11-19_1/checkpoint/ft_policy_240000_steps.zip"
OUTDIR = "gate1_2026-12-03"
JOBS = json.load(open(os.environ["GATE1_JOBS"])) if os.environ.get("GATE1_JOBS") else []

def make_filter(spec):
    f = spec["filter"]
    if f == "stop":
        return ForceStopFilter(spec["threshold"])
    if f == "damp":
        return ForceDampFilter(spec["threshold"])
    if f == "freeze":
        return ContactFreezeFilter()
    if f == "damp_half":
        return ContactDampHalfFilter()
    return None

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
    reader = ForceReader(sim)
    rob = e.robots[0]
    nut_adr = 9

    base_policy = load_base_policy(cfg)
    model = DSRL.load(CKPT, env=None, device=cfg.device, custom_objects={"diffusion_policy": base_policy})
    model.diffusion_policy = base_policy

    # 条件列表按顺序执行；刚度只在切换时应用，基准始终为模型原始默认 solref（首次记录）
    stiff_log = {}
    orig_solref = {}   # geom id -> 原始 solref
    cur_stiff = 1.0
    total = sum(len(j["seeds"]) for j in JOBS for _ in j["arms"])
    done_global = 0
    t_global = time.time()
    for job in JOBS:
        cond = job["condition"]
        dx, dy, stiff = cond.get("dx", 0.0), cond.get("dy", 0.0), cond.get("stiff", 1.0)
        # 刚度设置：SquareNut 碰撞 geom + peg（无名）geom 的 solref timeconst /= stiff
        if stiff != cur_stiff:
            m = sim.model._model
            gnames = reader.geom_names
            changed = []
            for g in range(sim.model.ngeom):
                nm = gnames[g]
                if (nm is not None and nm.startswith('SquareNut') and 'visual' not in nm) or nm is None:
                    orig_solref.setdefault(g, m.geom_solref[g].copy())
                    m.geom_solref[g] = [orig_solref[g][0] / stiff, orig_solref[g][1]]
                    changed.append((nm, orig_solref[g].tolist(), m.geom_solref[g].tolist()))
            stiff_log[f"{stiff}"] = {"n_geoms": len(changed), "example": changed[0] if changed else None,
                                     "semantics": "solref timeconst = 原始值/stiff（约束时间常数减小≈接触变硬代理）"}
            sim.forward()
            cur_stiff = stiff
            print(f"[stiff] ×{stiff}: {len(changed)} geoms solref timeconst {changed[0][1][0]}→{changed[0][2][0]}", flush=True)
        for spec in job["arms"]:
            tag = spec["tag"]
            epath = f"{OUTDIR}/{tag}.jsonl"
            done_seeds = set()
            if os.path.exists(epath):
                with open(epath) as f:
                    for line in f:
                        try:
                            done_seeds.add(json.loads(line)['ep_seed'])
                        except Exception:
                            pass
            todo = [s for s in job["seeds"] if s not in done_seeds]
            print(f"=== {tag} [{cond['name']}] {len(done_seeds)} done, {len(todo)} todo", flush=True)
            if not todo:
                done_global += len(done_seeds)
                continue
            flt = make_filter(spec)
            f_out = open(epath, "a", buffering=1)
            try:
                with torch.no_grad():
                    for i, ep_seed in enumerate(todo):
                        row = {"arm": spec["arm"], "filter": spec["filter"], "threshold": spec.get("threshold"),
                               "ep_seed": ep_seed, "condition": cond["name"], "dx_m": dx, "dy_m": dy,
                               "stiff": stiff}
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
                            first_succ_step = None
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
                                    chunk_rew += r_i
                                    acts_exec.append(a_use)
                                    if finfo["intervened"]:
                                        n_int += 1
                                        dnorms.append(finfo["diff_norm"])
                                    if succ_i:
                                        native = True
                                ep_len += 1
                                if chunk_rew > -cfg.env.reward_offset:
                                    proxy = True
                            acts_exec = np.array(acts_exec)
                            contact_steps = sum(1 for s in steps if s[0] > 0)   # 决策口径接触步（f_pre>0），与干预基数对齐
                            row.update({
                                "init_state_hash": init_hash,
                                "success_native": int(native), "success_proxy": int(proxy),
                                "ep_len_chunks": ep_len,
                                "first_success_env_step": first_succ_step,
                                "first_success_chunk": (first_succ_step // ACT) if first_succ_step is not None else None,
                                "contact_steps_oe": contact_steps,
                                "n_intervened": n_int,
                                "intervention_rate_all": round(n_int / max(len(steps), 1), 5),
                                "intervention_rate_contact": round(n_int / max(contact_steps, 1), 5) if contact_steps else 0.0,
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
                print(f"[INTERRUPT] {tag}; 已落盘可续跑", flush=True)
                f_out.close()
                raise
            f_out.close()
    with open(f"{OUTDIR}/stiffness_params.json", "a") as f:
        json.dump(stiff_log, f, ensure_ascii=False, indent=2)
        f.write("\n")
    env.close()
    print(f"[ALL DONE] {done_global}/{total}, {time.time()-t_global:.0f}s", flush=True)

if __name__ == "__main__":
    main()
