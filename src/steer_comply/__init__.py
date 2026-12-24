"""steer_comply：corrected-force 接触力提取 + 法向导纳顺应层 + RNG 同步。

重要：所有力读取使用 mujoco 2.3.5 中已验证正确的 bulk 访问器
（raw_data.contact.frame 批量数组），严禁使用 struct 逐项访问器
（d.contact[i].frame，已证实字段偏移错位，见 m1_gate_2026-12-07/contact_frame_bug_audit.md）。
评估指标与控制器共用同一接口（EnvForceExtractor），禁止各自维护力变换代码。
"""
from .rng_sync import EpisodeRNGSync
from .force_sensor import EnvForceExtractor
from .admittance_wrapper import NormalAdmittance
from .stuck_detector import StuckDetector
from .wrench_6d import WrenchExtractor6D
from .snapshot_bank import capture_stuck_snapshot, restore_stuck_snapshot, snapshot_sha256
from .rung1_switcher import Rung1RepulsiveLatentSwitcher
from .spiral_macro import SpiralMacro
from .recovery_env import StuckSnapshotRecoveryEnv
from .wrench_ppo import SphericalGaussianLatentActorCritic

__all__ = ["EpisodeRNGSync", "EnvForceExtractor", "NormalAdmittance", "StuckDetector",
           "WrenchExtractor6D", "capture_stuck_snapshot", "restore_stuck_snapshot",
           "snapshot_sha256", "Rung1RepulsiveLatentSwitcher", "SpiralMacro",
           "StuckSnapshotRecoveryEnv", "SphericalGaussianLatentActorCritic"]
