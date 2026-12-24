"""
StuckDetector —— v2 卡阻门控检测器（运行时版，**disp 口径**，2026-12-18 切换）。

依据 docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16 §4.2 实现，并按 Step 1 离线标定
（v2_stuck_gated_2026-12-16/step1_calibration/stuck_detector_calibration.json）扩展为
分层锁存：

  A) 早期精确触发（执行书原文）：c >= min_chunk_idx 且最近 window 个 chunk 平均外接触力
     >= f_contact_min 且 **平均逐步位移模长 <= disp_stall_max**（压在柱顶/孔口且停滞）；
  B) 超时兜底（标定扩展）：c >= T1 且最近 Wt 个 chunk 内有接触证据（max 力 >= f_lo）——
     覆盖「间歇接触/横向滑移」型卡阻（离线标定中占 hard 失败局 43%）；
  C) 安全网（标定扩展）：c >= T2 无条件锁存——覆盖「走丢/从未建立接触」型失败
     （离线标定中占 39%），保证失败局 Recall -> 1。

口径沿革：
  - Step 1 离线标定（Phase-0 adm15 500 eps 归档）：disp 代理口径，
    FPR_strict = 8.3% (<10% ✓)，FPR_physical = 2.9%，Recall = 1.0。
  - 初版运行时用 eef_z 口径（执行书默认 dz_stall_max=0.0015m），Step 1 §5 遗留复核。
  - **z 口径复核结论（2026-12-18，z_recal 202 局训练段旁观采集，replay==runtime 逐点
    一致）：z 版 FPR = 18.0% [12.7,24.9] 远超 10% 门，dz_stall_max ∈
    {0.0003..0.002} × f_min ∈ {8,10} 网格无一达标（最低 13.3%）——z 只测垂向，
    成功插入中 z 暂停但横向仍在动的窗口被误判停滞；disp 版同批局 FPR = 7.3%
    [4.1,12.7] ✓ Recall = 1.0 ✓。**
  - 按 DeepSeek 阻断级④处置规则（调参或改口径），经用户拍板：A 档切 disp 口径
    （d_max=0.2mm/step，与 Step 1 标定完全同源）。z 仍记录用于 latch_z/unlatch。

可选解锁（hysteresis unlatch）：末端较锁存高度下落超过 unlatch_drop_z 时
交还标称策略收尾；None 表示触发后全程由恢复器接管（Step 3 只跑 None）。
"""
from collections import deque

import numpy as np


class StuckDetector:
    def __init__(
        self,
        min_chunk_idx: int = 18,        # 跳过抓取阶段（Step 1 选定，与执行书一致）
        window: int = 3,
        f_contact_min: float = 8.0,     # N；标定显示 6–10 N 为不敏感平台期
        disp_stall_max: float = 0.2,    # mm/step；window 内平均逐步位移阈值（z 复核选定）
        steps_per_chunk: int = 4,       # ACT，用于把 chunk 位移折算成逐步位移
        T1: int = 60,                   # 超时兜底 chunk（接触证据）
        Wt: int = 10,                   # 接触证据回看窗
        f_lo: float = 2.0,              # 接触证据力阈值 N
        T2: int = 80,                   # 安全网 chunk（无条件）
        unlatch_drop_z: float = None,   # None=全程接管；0.006 为 Step 4 消融项
    ):
        self.min_chunk_idx = min_chunk_idx
        self.window = window
        self.f_contact_min = f_contact_min
        self.disp_stall_max = disp_stall_max
        self.steps_per_chunk = steps_per_chunk
        self.T1 = T1
        self.Wt = Wt
        self.f_lo = f_lo
        self.T2 = T2
        self.unlatch_drop_z = unlatch_drop_z

        self._f_hist = deque(maxlen=window)
        self._d_hist = deque(maxlen=window)      # 每 chunk 的逐步位移（mm/step）
        self._f_long = deque(maxlen=Wt)
        self._prev_pos = None
        self.latched = False
        self.latch_z = None
        self.latch_chunk = None
        self.latch_tier = None

    def reset(self):
        self._f_hist.clear()
        self._d_hist.clear()
        self._f_long.clear()
        self._prev_pos = None
        self.latched = False
        self.latch_z = None
        self.latch_chunk = None
        self.latch_tier = None

    def update(self, chunk_idx: int, eef_pos, chunk_mean_force_norm: float,
               succeeded: bool = False) -> bool:
        """每 chunk 调用一次；eef_pos 为 chunk 末的 3D 末端位置（m）。
        succeeded=True 时不再锁存（成功后锁存无意义）。"""
        pos = np.asarray(eef_pos, dtype=float)
        eef_z = float(pos[2])
        if self._prev_pos is not None:
            disp_mm = float(np.linalg.norm(pos - self._prev_pos)) \
                / self.steps_per_chunk * 1000.0
            self._d_hist.append(disp_mm)
        self._prev_pos = pos.copy()
        self._f_hist.append(float(chunk_mean_force_norm))
        self._f_long.append(float(chunk_mean_force_norm))

        if not self.latched:
            if not succeeded and chunk_idx >= self.min_chunk_idx:
                # A) 早期精确触发：持续接触 + 位移停滞（disp 口径）
                if len(self._f_hist) == self.window and len(self._d_hist) == self.window:
                    mean_f = float(np.mean(self._f_hist))
                    mean_d = float(np.mean(self._d_hist))
                    if mean_f >= self.f_contact_min and mean_d <= self.disp_stall_max:
                        self._latch(chunk_idx, eef_z, "A_early")
                # B) 超时兜底：接触证据
                if not self.latched and self.T1 is not None and chunk_idx >= self.T1:
                    if len(self._f_long) > 0 and max(self._f_long) >= self.f_lo:
                        self._latch(chunk_idx, eef_z, "B_timeout_contact")
                # C) 安全网
                if not self.latched and self.T2 is not None and chunk_idx >= self.T2:
                    self._latch(chunk_idx, eef_z, "C_catchall")
        else:
            if self.unlatch_drop_z is not None and (self.latch_z - eef_z) >= self.unlatch_drop_z:
                self.latched = False  # 解锁后参数/历史保留，可再次触发

        return self.latched

    def _latch(self, chunk_idx: int, eef_z: float, tier: str):
        self.latched = True
        self.latch_z = float(eef_z)
        self.latch_chunk = int(chunk_idx)
        self.latch_tier = tier
