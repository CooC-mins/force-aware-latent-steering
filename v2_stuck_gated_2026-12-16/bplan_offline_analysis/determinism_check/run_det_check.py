#!/usr/bin/env python3
"""跨进程确定性对照诊断（仅训练段 seed，写本目录诊断文件，绝不触碰 dev/sealed 或正式 jsonl）。

用法: python run_det_check.py --impl m3|mg --n 20 --out <path.jsonl> --tag <label> [--lock]
"""
import os
import sys
import json
import time
import argparse
import math
import warnings

warnings.filterwarnings("ignore")
os.chdir("/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl")
sys.path.insert(0, "/data/coding/dsrl/dppo")

ap = argparse.ArgumentParser()
ap.add_argument("--impl", required=True, choices=["m3", "mg"])
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--start", type=int, default=760000)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--lock", action="store_true")
args = ap.parse_args()

import numpy as np
import torch
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

lock_info = {"env_CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
             "requested_lock": args.lock}
if args.lock:
    torch.use_deterministic_algorithms(True)
    lock_info["deterministic_algorithms"] = True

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
import importlib.util

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

m3 = load_mod("m3_eval_det", "/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1/eval_step3.py")
mg = load_mod("mg_eval_det", "/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1/eval_gate_search.py")
from src.steer_comply import EnvForceExtractor, NormalAdmittance

seeds = list(range(args.start, args.start + args.n))
for s in seeds:
    assert 760000 <= s <= 760999, f"TRAINING SEGMENT GUARD violated: {s}"

env = make_robomimic_env(env=cfg.env_name, normalization_path=cfg.normalization_path,
                         low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys,
                         dppo_path=cfg.dppo_path)
env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
e = env
while hasattr(e, "env"):
    e = e.env
sim, rob = e.sim, e.robots[0]
fx = EnvForceExtractor(sim)
bp = load_base_policy(cfg)
models = {ps: DSRL.load(m3.CKPTS[ps], env=None, device="cuda", custom_objects={"diffusion_policy": bp})
          for ps in [1, 2, 3, 4, 5]}
npz = np.load("/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1/gate_clf.npz")
clf = {k: npz[k] for k in ("w", "b", "mu_x", "sd_x")}

with open(args.out, "w") as f:
    f.write(json.dumps({"meta": True, "tag": args.tag, "impl": args.impl, "lock": lock_info,
                        "torch_version": torch.__version__,
                        "py_sha16": __import__("hashlib").sha256(open(__file__, "rb").read()).hexdigest()[:16]}) + "\n")
    for s in seeds:
        ps = 1
        t0 = time.time()
        if args.impl == "m3":
            r = m3.run_episode(env, sim, rob, fx, NormalAdmittance(15.0), models, bp, "baseline", s, ps)
            flagged, p_fail = False, None
        else:
            r = mg.run_episode_gate_search(env, models, bp, sim, rob, fx, clf, 20, 0.7, s, ps,
                                           force_flag=None)
            flagged, p_fail = r["flagged"], r["p_fail"]
        rec = dict(ep_seed=s, policy_seed=ps, impl=args.impl, outcome=r["outcome"],
                   flagged=flagged, p_fail=p_fail, n_chunks=r["n_chunks"], oe_fti=r["oe_fti"],
                   chunks=r["chunks"], elapsed_s=round(time.time() - t0, 2))
        f.write(json.dumps(rec) + "\n")
        f.flush()
print(f"DONE {args.tag} lock={lock_info}", flush=True)
