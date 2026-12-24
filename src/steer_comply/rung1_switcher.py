"""Rung-1 零训练门控排斥潜空间模态切换器（v2，2026-12-18）。

依据执行书 §4.4（docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md）参考代码实现，
并落实 DeepSeek Step-3 设计审查（deepseek_audit/STEP2_REVIEW_STEP3_DESIGN.md §3.1）的
四项修正：

1. 【熔断】新增 ``max_fails``：连续 ``max_fails`` 个方向均未产生 >= ``sink_thresh``
   的下潜后，置 ``exhausted=True``，``select_latent`` 返回 ``None`` —— 调用方应
   兜底（SpiralMacro 或提前结束本局），严禁无限每 hold_chunks 换向空转。
2. 【口径对齐】失败方向记忆长度参数化为 ``fail_memory``（默认 8），余弦排斥检查与
   记忆裁剪使用同一参数，消除参考代码 ``[-8:]`` 与文档 ``L=5`` 的不一致。
3. 【y_state 语义声明】切换 w 时**不**重置导纳层 ``y_state``（导纳记忆跨模态保留），
   这是期望行为：导纳是物理接触的低通，换潜方向不应清空接触力积分状态。
4. 【unlatch 语义】若检测器 ``unlatch_drop_z`` 触发解锁，调用方必须调用
   ``reset()`` 并把控制权交还标称 adm15 策略；本类内部不感知检测器状态。

RNG 纪律：选 w 的随机数必须走 ``make_rng`` 的独立 default_rng 流
（salt 默认 ``v2_rung1_v1``），严禁消耗 EpisodeRNGSync 播种的全局流，
避免与基线臂的配对对齐被破坏。
"""
import numpy as np

from src.steer_comply.rng_sync import EpisodeRNGSync


class Rung1RepulsiveLatentSwitcher:
    """触发 stuck 后，在底座 DP 合法球面半径 r=2.0 上采样潜空间方向；
    hold_chunks 个周期内末端下潜 < sink_thresh 则拒绝旧方向群（余弦相似度
    >= cos_thresh 的方向不再采样）切换新模态；连续 max_fails 次失败熔断。"""

    def __init__(self, latent_dim: int = 28, radius: float = 2.0,
                 hold_chunks: int = 2, cos_thresh: float = 0.2,
                 fail_memory: int = 8, max_fails: int = 8,
                 sink_thresh: float = 0.002):
        self.dim = latent_dim
        self.radius = radius
        self.hold_chunks = hold_chunks
        self.cos_thresh = cos_thresh
        self.fail_memory = fail_memory      # 修正②：统一记忆长度口径
        self.max_fails = max_fails          # 修正①：熔断阈值
        self.sink_thresh = sink_thresh
        self._failed_dirs = []
        self._curr_w = None
        self._hold_count = 0
        self._anchor_z = None
        self.exhausted = False              # 熔断标志

    def reset(self):
        self._failed_dirs.clear()
        self._curr_w = None
        self._hold_count = 0
        self._anchor_z = None
        self.exhausted = False

    @property
    def n_fails(self) -> int:
        return len(self._failed_dirs)

    @staticmethod
    def make_rng(policy_seed: int, ep_seed: int,
                 salt: str = "v2_rung1_v1") -> np.random.Generator:
        """独立 RNG 流（修正④），与 EpisodeRNGSync 全局流分离。"""
        seed = EpisodeRNGSync.derive_seed(policy_seed, ep_seed, salt)
        return np.random.default_rng(seed)

    def _sample_repulsive(self, rng: np.random.Generator):
        best_u, best_max_cos = None, 2.0
        for _ in range(64):
            z = rng.normal(0.0, 1.0, size=self.dim)
            u = z / (np.linalg.norm(z) + 1e-8)
            if not self._failed_dirs:
                return (self.radius * u).astype(np.float32)
            max_cos = max(float(np.dot(u, prev_u))
                          for prev_u in self._failed_dirs[-self.fail_memory:])
            if max_cos < self.cos_thresh:
                return (self.radius * u).astype(np.float32)
            if max_cos < best_max_cos:
                best_max_cos, best_u = max_cos, u
        import warnings
        warnings.warn(
            f"Rung1 _sample_repulsive: 64 次采样均 cos>={self.cos_thresh}，"
            f"回落到最优可用方向 best_max_cos={best_max_cos:.3f}（可能接近已失败方向）")
        return (self.radius * best_u).astype(np.float32)

    def select_latent(self, eef_z: float, rng: np.random.Generator):
        """返回当前注入的 w（float32, shape=(dim,)）；熔断后返回 None。"""
        if self.exhausted:
            return None

        if self._curr_w is None:
            self._anchor_z = eef_z
            self._hold_count = 1
            self._curr_w = self._sample_repulsive(rng)
            return self._curr_w

        if self._hold_count >= self.hold_chunks:
            # 过去 hold_chunks 内下潜 >= sink_thresh：保留有效模态；否则记失败方向并切换
            if (self._anchor_z - eef_z) < self.sink_thresh:
                u = self._curr_w / (np.linalg.norm(self._curr_w) + 1e-8)
                self._failed_dirs.append(u)
                if len(self._failed_dirs) > self.fail_memory:
                    self._failed_dirs = self._failed_dirs[-self.fail_memory:]
                if len(self._failed_dirs) >= self.max_fails:
                    self.exhausted = True
                    self._curr_w = None
                    return None
                self._curr_w = self._sample_repulsive(rng)
            self._anchor_z = eef_z
            self._hold_count = 1
        else:
            self._hold_count += 1
        return self._curr_w
