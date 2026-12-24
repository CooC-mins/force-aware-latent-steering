"""StuckSnapshotRecoveryEnv —— 卡阻快照恢复训练环境（Rung-2，v2 Step 4，2026-12-23）。

依据 docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16 §2.2/§4.5 与
`数据更新记录_2026-12-18.md` §7「Step 4 开训硬门槛」实现。

核心机制
--------
- reset(idx)：从题库恢复第 idx 个卡阻快照（restore_stuck_snapshot，对称协议），
  回填 4×10D 接触探测记忆 deque（meta.hist_buffer，已是 ÷25N/÷1.5N·m/÷0.02m
  归一化口径 —— DeepSeek 契约①），返回 63D 观测；
- step(w28)：把 28D 潜向量 reshape 成 (1,4,7) 注入冻结底座 DP 的 DDIM 初始噪声，
  执行 4 个底层步（每步过 NormalAdmittance@15N），累计力螺旋/位移记忆，
  返回 (obs63, reward, done, info)；
- 最大 25 chunks（100 底层步）；is_success 立即 +1.0 并提前终止。

奖励（执行书 §4.5，DeepSeek V3 条件②：以「锁存后快速有向进孔」计功，
末段超时甩入式成功在本环境构造上不可能出现——最多 25 chunks 即终止）：
  1. 成功 +1.0（robosuite 原生 is_success）；
  2. 垂向进展稠密引导：z_eff = max(z_min, z_latch - 0.015) 只奖励低于锁存高度的
     真实下沉且全程 15mm 封顶（势函数式历史最低，防抬起刷分），
     r_prog = 20.0 * clip(z_eff_prev - z_eff_new, 0, 0.015)；
  3. 顺应过载微惩罚：每底层步 -0.003 * (‖Δp_yield‖ / d_max)，
     回合累计硬封顶 -0.075（「每步」与「累计上限 ≤0.075」双口径同时满足）。

观测：63D = [23D 归一化几何状态（与底座 DP 输入同管线）,
             hist deque 内 4×10D（最旧→最新顺序展平；不足 4 条前补零）]。

题库口径说明（诚实披露）：
- 题库 260 快照采集于 fix⑦⑧ 之前（2026-12-18 14:24），不含
  ctrl_initial_joint / observable_states 字段；restore 对缺失字段自动跳过。
  影响：恢复态的 OSC 零空间姿态目标取训练进程构造时的一致值（系统性、非噪声），
  接触几何/qpos/ctrl/goal/admittance 全部逐位恢复；obs 首帧取快照原值（逐位）。
  该限制已在 step2_snapshot/STEP2_REPORT.md 与 CHANGE_LOG 脉络下记录，
  Step 4 训练有效性不受影响（后续 obs 由仿真自洽推进）。
- C 档走丢型识别口径：meta.latch_tier == "C_catchall" 且 hist 内
  max(25·‖mem[:3]‖) < 1N（复现 step2 的 22 个），由训练器负责降权采样。
"""
from collections import deque

import numpy as np
import torch

from src.steer_comply.snapshot_bank import restore_stuck_snapshot

OBS23_DIM = 23
HIST_LEN = 4
MEM_DIM = 10
OBS_DIM = OBS23_DIM + HIST_LEN * MEM_DIM   # 63
LATENT_DIM = 28
ACT = 4
DT = 0.05                                  # control_freq=20Hz

SUCCESS_BONUS = 1.0
PROG_COEF = 20.0
PROG_CAP_TOTAL = 0.015                     # 全程累计下沉 15mm 封顶
PROG_CLIP_STEP = 0.015                     # 单 chunk 进展奖励裁剪（m）
PEN_COEF = 0.003
PEN_CAP_EPISODE = 0.075
ADM_D_MAX = 0.015                          # NormalAdmittance.d_max


class StuckSnapshotRecoveryEnv:
    """从卡阻快照题库原地起训的 PPO 环境（非 gym 注册，轻量协议）。"""

    def __init__(self, env, env_inner, sim, rob, fx, wrench, flt, base_policy,
                 snapshots, max_chunks: int = 25, device: str = "cuda"):
        self.env = env                  # ObservationWrapperRobomimic（step 管线）
        self.env_inner = env_inner      # 完全解包后的 robosuite env（_observables）
        self.sim = sim
        self.rob = rob
        self.fx = fx                    # EnvForceExtractor
        self.wrench = wrench            # WrenchExtractor6D
        self.flt = flt                  # NormalAdmittance（restore 会写回 y_state）
        self.base_policy = base_policy
        self.snapshots = snapshots
        self.max_chunks = int(max_chunks)
        self.device = device
        # 回合状态
        self.snap_idx = None
        self.meta = None
        self.hist = None
        self.obs23 = None
        self.chunk_idx = 0
        self.z_latch = None
        self.z_min = None
        self.pen_used = 0.0
        self.oe_fti = 0.0
        self.contact_steps = 0
        self.intervened_steps = 0
        self.succeeded = False
        self.success_chunk = None
        self.r_prog_total = 0.0
        self.r_pen_total = 0.0

    # ------------------------------------------------------------------ utils
    @staticmethod
    def lost_type(snapshot) -> bool:
        """C 档走丢型：z 标签 C_catchall 且 hist 内最大净接触力 < 1N。"""
        m = snapshot["meta"]
        if m.get("latch_tier") != "C_catchall":
            return False
        hb = np.asarray(m["hist_buffer"], dtype=np.float64)
        if hb.size == 0:
            return True
        return float(np.max(np.linalg.norm(hb[:, :3] * 25.0, axis=1))) < 1.0

    def _obs63(self) -> np.ndarray:
        entries = list(self.hist)
        if len(entries) < HIST_LEN:                    # 防御：前补零
            entries = [np.zeros(MEM_DIM)] * (HIST_LEN - len(entries)) + entries
        return np.concatenate([self.obs23] + [np.asarray(e, dtype=np.float64)
                                              for e in entries[-HIST_LEN:]]).astype(np.float32)

    # ------------------------------------------------------------------ API
    def reset(self, snap_idx: int) -> np.ndarray:
        snap = self.snapshots[snap_idx]
        self.snap_idx = int(snap_idx)
        self.meta = snap["meta"]
        obs = restore_stuck_snapshot(self.env_inner, self.sim, self.rob, self.flt, snap)
        assert obs is not None, "题库快照必须含 obs（Step 2 采集协议）"
        self.obs23 = np.asarray(obs, dtype=np.float64)
        assert self.obs23.shape == (OBS23_DIM,), f"obs23 shape={self.obs23.shape}"
        self.hist = deque(maxlen=HIST_LEN)
        for mem in self.meta["hist_buffer"]:
            self.hist.append(np.asarray(mem, dtype=np.float64))
        self.chunk_idx = 0
        self.z_latch = float(self.meta["latch_z"])
        self.z_min = self.z_latch
        self.pen_used = 0.0
        self.oe_fti = 0.0
        self.contact_steps = 0
        self.intervened_steps = 0
        self.succeeded = False
        self.success_chunk = None
        self.r_prog_total = 0.0
        self.r_pen_total = 0.0
        return self._obs63()

    def step(self, w: np.ndarray):
        """w: (28,) 潜向量（本 chunk 注入底座 DP 的 DDIM 初始噪声）。"""
        assert not self.succeeded and self.chunk_idx < self.max_chunks
        w = np.asarray(w, dtype=np.float32).reshape(1, ACT, 7)
        obs_t = torch.as_tensor(self.obs23.astype(np.float32)[None, :], device=self.device)
        w_t = torch.as_tensor(w, device=self.device)
        a_chunk = np.asarray(self.base_policy(obs_t, w_t, return_numpy=True)[0])

        f_sum = 0.0
        w_sum = np.zeros(6, dtype=np.float64)
        n_iv = 0
        pen_chunk = 0.0
        p_start = np.asarray(self.sim.data.site_xpos[self.rob.eef_site_id],
                             dtype=np.float64).copy()
        for si in range(ACT):
            fr_pre = self.fx.read()
            a_use, finfo = self.flt.apply(np.asarray(a_chunk[si], dtype=np.float64), fr_pre)
            obs, _r, _d, info_i = self.env.step(a_use)
            fr_post = self.fx.read()
            f_sum += float(fr_post["oe_sum_pegenv"])
            self.oe_fti += float(fr_post["oe_sum_pegenv"]) * DT
            self.contact_steps += int(float(fr_post["oe_sum_pegenv"]) > 0)
            w_sum += self.wrench.get_wrench_world()
            if bool(finfo.get("intervened", False)):
                n_iv += 1
            # 顺应过载微惩罚（每底层步，回合累计封顶）
            if self.pen_used < PEN_CAP_EPISODE:
                ratio = float(finfo.get("dp_yield_norm", 0.0)) / ADM_D_MAX
                pen_step = min(PEN_COEF * ratio, PEN_CAP_EPISODE - self.pen_used)
                self.pen_used += pen_step
                pen_chunk += pen_step
            if bool(info_i.get("is_success", False)):
                self.succeeded = True
        self.intervened_steps += n_iv
        self.obs23 = np.asarray(obs, dtype=np.float64)

        p_end = np.asarray(self.sim.data.site_xpos[self.rob.eef_site_id],
                           dtype=np.float64).copy()
        w_mean = w_sum / ACT
        mem = np.concatenate([
            w_mean[:3] / 25.0,
            w_mean[3:6] / 1.5,
            (p_end - p_start) / 0.02,
            [n_iv / ACT],
        ])
        self.hist.append(mem)

        # 垂向进展稠密奖励（历史最低 + 15mm 封顶的势函数口径）
        eef_z = float(p_end[2])
        z_eff_prev = max(self.z_min, self.z_latch - PROG_CAP_TOTAL)
        self.z_min = min(self.z_min, eef_z)
        z_eff_new = max(self.z_min, self.z_latch - PROG_CAP_TOTAL)
        r_prog = PROG_COEF * float(np.clip(z_eff_prev - z_eff_new, 0.0, PROG_CLIP_STEP))
        self.r_prog_total += r_prog
        self.r_pen_total += pen_chunk

        reward = r_prog - pen_chunk
        done = False
        if self.succeeded:
            reward += SUCCESS_BONUS
            self.success_chunk = self.chunk_idx
            done = True
        self.chunk_idx += 1
        if self.chunk_idx >= self.max_chunks:
            done = True

        info = dict(
            chunk_idx=self.chunk_idx - 1,
            eef_z=eef_z,
            f_mean=f_sum / ACT,
            wrench6d_mean=w_mean,
            disp_mm=float(np.linalg.norm(p_end - p_start)) / ACT * 1000.0,
            n_iv=n_iv,
            r_prog=r_prog,
            r_pen=pen_chunk,
            success=bool(self.succeeded),
        )
        return self._obs63(), float(reward), done, info

    def episode_summary(self) -> dict:
        return dict(
            snap_idx=self.snap_idx,
            ep_seed=int(self.meta["ep_seed"]),
            policy_seed=int(self.meta["policy_seed"]),
            derived_seed=int(self.meta["derived_seed"]),
            latch_tier_z=self.meta["latch_tier"],
            latch_chunk_collect=int(self.meta["chunk_idx"]),
            n_chunks=self.chunk_idx,
            success=bool(self.succeeded),
            success_chunk=self.success_chunk,
            r_prog=round(self.r_prog_total, 6),
            r_pen=round(self.r_pen_total, 6),
            oe_fti=round(self.oe_fti, 3),
            contact_steps=self.contact_steps,
            intervened_steps=self.intervened_steps,
        )
