#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""m2_chunk_env.py — M2 chunk 级 MDP 环境（预注册 §3.1–3.4，2026-12-09 冻结）。

状态：Steer+Comply 31D = [s_k(23), h_{k-1}(8)]；Blind Steer Only 23D = [s_k]。
动作：a ∈ [-1,1]^28（tanh 输出），w = 2.0 × clip(a, -1, 1) 逐元素 → DDIM 初始噪声 (1,4,7)。
底层：与 Phase-0/M1c 同协议——底座 BC DP（DPPOBasePolicyWrapper, DDIM eta=0）生成 4 步动作，
逐步 corrected bulk 力读取，Steer+Comply 全程 NormalAdmittance@15N（锁定参数）。
奖励（每 chunk）：r_k = r_task,k − clip(0.15·yield_mag + 0.10·max(0,(F_peak−15)/15), 0, 0.25)/100；
Blind 臂仅 r_task,k。

8D 接触记忆 h_k（本 chunk 4 个底层步 post-step 读取）：
  h[0:3] = mean f_ctl_vec / 25.0；h[3] = max oe_ms / 25.0；
  h[4:7] = mean dp_yield_exec / 0.015（执行口径：(a_use[:3]−a_raw[:3])×output_max，未干预=0）；
  h[7]   = #{‖f_ctl_vec‖>1N}/4。
泄漏纪律：h_k 只在本 chunk 4 步全部完成后计算，下一 chunk 才进入观测；h_{-1}=0_8。
"""
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

DT = 0.05
NUT_ADR = 9
OFFSET_DX = 0.01
MAX_CHUNKS = 100
ACT = 4
W_MAX = 2.0
F_TH = 15.0
ETA_Y = 0.15
ETA_F = 0.10
C_MAX = 0.25
K_MAX = 100
D_MAX = 0.015
H_FORCE_SCALE = 25.0
CONTACT_ACTIVE_TH = 1.0


class M2ChunkEnv(gym.Env):
    """arm: 'steer_comply' (31D+adm15+full reward) | 'blind_steer' (23D, no adm, task reward)."""

    def __init__(self, arm, env, sim, rob, fx, base_policy, admittance=None,
                 train_mode=True, train_seed=7101, train_salt="m2_pilot_train_v1"):
        super().__init__()
        assert arm in ("steer_comply", "blind_steer")
        self.arm = arm
        self.env = env
        self.sim = sim
        self.rob = rob
        self.fx = fx
        self.base_policy = base_policy
        self.flt = admittance if arm == "steer_comply" else None
        self.use_memory = (arm == "steer_comply")
        self.train_mode = train_mode
        self.train_seed = int(train_seed)
        self.train_salt = train_salt
        self.ep_counter = 0
        obs_dim = 31 if self.use_memory else 23
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(28,), dtype=np.float32)
        self._s = None           # 23D 低层观测
        self._h_prev = np.zeros(8, dtype=np.float64)
        self._chunk_idx = 0
        self.ep_seed = None
        self.ep_log = None       # 逐 chunk 日志（机制记录，D2）

    # ---- 观测构造（只读历史信息，无泄漏） ----
    def _obs(self):
        if self.use_memory:
            return np.concatenate([self._s, self._h_prev]).astype(np.float32)
        return self._s.astype(np.float32)

    def reset(self, ep_seed=None, rng_sync=None):
        """rng_sync: callable(env, policy_seed, ep_seed, salt)->(obs, derived_seed)。
        train_mode 下 ep_seed=None → 71010000+counter。"""
        if ep_seed is None:
            ep_seed = self.train_seed * 10000 + self.ep_counter   # W1 参数化: seed*10000+counter（7101 时与旧 71010000+ 等价）
            self.ep_counter += 1
        self.ep_seed = int(ep_seed)
        policy_seed = self.train_seed if self.train_mode else 1
        salt = self.train_salt if self.train_mode else "m1_phase0_v1"
        obs, derived = rng_sync(self.env, policy_seed, self.ep_seed, salt)
        q = self.sim.data.qpos.copy(); q[NUT_ADR] += OFFSET_DX; self.sim.data.qpos[:] = q; self.sim.forward()
        obs = self.env.step(np.zeros(7))[0]
        self._s = np.asarray(obs, dtype=np.float64)
        self._h_prev = np.zeros(8, dtype=np.float64)
        self._chunk_idx = 0
        if self.flt is not None:
            self.flt.reset()
        self.ep_log = {"ep_seed": self.ep_seed, "derived_seed": int(derived), "chunks": [],
                       "r_task_sum": 0.0, "r_yield_pen_sum": 0.0, "r_force_pen_sum": 0.0,
                       "r_total_sum": 0.0, "success": False, "first_succ_step": None,
                       "intervention_steps": 0,
                       "oe_fti": 0.0, "oe_ms_peak": 0.0, "oe_contact_steps": 0}
        return self._obs()

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        assert a.shape == (28,), f"action dim {a.shape} != 28"
        w = W_MAX * np.clip(a, -1.0, 1.0)                    # 逐元素 clip，|w_i| ≤ 2.0
        w_t = torch.as_tensor(w.reshape(1, ACT, 7), dtype=torch.float32,
                              device=next(self.base_policy.base_policy.parameters()).device)
        obs_t = torch.as_tensor(self._s[None, :], dtype=torch.float32, device=w_t.device)
        act = self.base_policy(obs_t, w_t, return_numpy=True)     # (1,4,7)
        a_chunk = np.asarray(act[0]).reshape(ACT, -1)

        f_vecs, oe_mss, dp_yields, actives = [], [], [], []
        r_task = 0.0
        f_peak = 0.0
        for si in range(ACT):
            fr_pre = self.fx.read()
            a_raw = np.asarray(a_chunk[si], dtype=np.float64)
            if self.flt is None:
                a_use, finfo = a_raw, {"intervened": False}
            else:
                a_use, finfo = self.flt.apply(a_raw, fr_pre)
            ret = self.env.step(a_use)
            obs, r_t, _d, info_i = ret[0], ret[1], ret[2], ret[3]
            fr_post = self.fx.read()
            self.ep_log["oe_fti"] += float(fr_post["oe_sum_pegenv"]) * DT
            self.ep_log["oe_ms_peak"] = max(self.ep_log["oe_ms_peak"], float(fr_post["oe_ms"]))
            self.ep_log["oe_contact_steps"] += int(float(fr_post["oe_sum_pegenv"]) > 0)
            succ_i = bool(info_i.get('is_success', False))
            gstep = self._chunk_idx * ACT + si
            if succ_i and self.ep_log["first_succ_step"] is None:
                self.ep_log["first_succ_step"] = gstep
            self.ep_log["success"] = self.ep_log["success"] or succ_i
            self.ep_log["intervention_steps"] += int(bool(finfo.get("intervened", False)))
            r_task += float(r_t)
            f_vecs.append(np.asarray(fr_post["f_ctl_vec"], dtype=np.float64))
            oe_mss.append(float(fr_post["oe_ms"]))
            dp_yields.append((np.asarray(a_use[:3]) - np.asarray(a_raw[:3])) * 0.05)  # 执行口径
            actives.append(float(np.linalg.norm(fr_post["f_ctl_vec"])) > CONTACT_ACTIVE_TH)
            f_peak = max(f_peak, float(fr_post["oe_ms"]))
        self._s = np.asarray(obs, dtype=np.float64)

        # ---- 8D 记忆（本 chunk 全部结束后才计算） ----
        h = np.zeros(8, dtype=np.float64)
        h[0:3] = np.mean(f_vecs, axis=0) / H_FORCE_SCALE
        h[3] = max(oe_mss) / H_FORCE_SCALE
        h[4:7] = np.mean(dp_yields, axis=0) / D_MAX
        h[7] = float(np.mean(actives))
        self._h_prev = h                                     # 仅供下一 chunk 使用

        # ---- 奖励（C4 锁定公式） ----
        yield_mag = float(np.mean([np.linalg.norm(d) for d in dp_yields]))
        pen_raw = ETA_Y * yield_mag + ETA_F * max(0.0, (f_peak - F_TH) / F_TH)
        pen = min(max(pen_raw, 0.0), C_MAX) / K_MAX
        if self.arm == "steer_comply":
            r_k = r_task - pen
            y_pen = ETA_Y * yield_mag / K_MAX
            f_pen = ETA_F * max(0.0, (f_peak - F_TH) / F_TH) / K_MAX
        else:
            r_k = r_task
            y_pen = f_pen = 0.0
        assert np.isfinite(r_k) and np.isfinite(y_pen) and np.isfinite(f_pen)

        self.ep_log["r_task_sum"] += r_task
        self.ep_log["r_yield_pen_sum"] += y_pen
        self.ep_log["r_force_pen_sum"] += f_pen
        self.ep_log["r_total_sum"] += r_k
        self.ep_log["chunks"].append({
            "ci": self._chunk_idx,
            "w": [round(float(x), 4) for x in w],
            "w_norm": round(float(np.linalg.norm(w)), 4),
            "h": [round(float(x), 5) for x in h],
            "f_ctl_mean_norm": round(float(np.mean([np.linalg.norm(v) for v in f_vecs])), 4),
            "oe_ms_chunk": round(max(oe_mss), 4),
            "contact_active": round(float(np.mean(actives)), 4),
            "yield_mag": round(yield_mag, 6),
            "r_task": round(r_task, 4), "r_yield_pen": round(y_pen, 6),
            "r_force_pen": round(f_pen, 6), "r_total": round(r_k, 5),
            "intervened_steps": int(sum(1 for d in dp_yields if np.linalg.norm(d) > 1e-5)),
        })

        self._chunk_idx += 1
        done = self._chunk_idx >= MAX_CHUNKS
        info = {"is_success": self.ep_log["success"], "h": h.copy(),
                "yield_mag": yield_mag, "f_peak": f_peak, "r_task": r_task}
        return self._obs(), float(r_k), done, info
