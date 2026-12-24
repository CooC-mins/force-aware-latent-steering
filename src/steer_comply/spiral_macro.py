"""Comply+SpiralMacro：手写笛卡尔螺旋搜索基线（v2，2026-12-18）。

定位（执行书 §2/§4.4）：**经典控制强基线**，不是主方法。卡阻锁存后脱离
Diffusion Policy，以锁存点 eef_pos 为圆心在孔平面做阿基米德螺旋扫描，
同时恒定低速下压；输出仍过 adm15 导纳层（Comply），保证接触安全。

动作接口：OSC_POSE delta（control_delta=True，input [-1,1] → Δpos ±0.05m/step，
已用 robosuite 1.4.1 默认 OSC_POSE 配置核实），7D = [dx,dy,dz, dax,day,daz, grip]。
grip 默认 0（保持当前夹爪位置，不开合）。

也作为 Rung-1 熔断后的兜底器（DeepSeek 审查修正①：切换器 exhausted 后
调用方启动本宏跑剩余预算）。

覆盖度说明：96 步预算内扫描 r=12mm 圆盘，路径总长下界 ≈ π·r²/s（s=扫描分辨率）
→ 每步横向弧长必然 ~3-4mm（单测 test_spiral_macro.py 锁定该几何约束）；
OSC_POSE 上限 50mm/step，安全裕度 >12x，导纳层负责接触平滑。

**姿态保持（2026-12-18 探针发现，关键）**：OSC_POSE control_delta 下，输出姿态
delta=0 时 robosuite **不更新 goal_ori**（osc.py set_goal 的 isclose(0) 跳过分支），
goal_ori 冻结在策略期最后一个值——接触期实际姿态被约束时 goal 会超前累积，
接管后姿态伺服到过期 goal 会把 eef 拖走（实测 zeros(7) 24 步上漂 +32mm）。
因此宏必须**主动姿态伺服**：每步输出「当前姿态 → 锁存时姿态」的轴角误差，
把 goal_ori 持续锁定在锁存姿态。
"""
import numpy as np
from robosuite.utils.control_utils import orientation_error

ACTION_POS_SCALE = 0.05  # OSC_POSE output_max（m），action∈[-1,1] 线性映射
ACTION_ORI_SCALE = 0.5   # OSC_POSE 姿态 output_max（rad）


class SpiralMacro:
    def __init__(self, r_max: float = 0.012, max_steps: int = 96,
                 omega: float = 2 * np.pi / 20.0, dz_press: float = -1e-3,
                 f_hi: float = 25.0, gripper_action: float = 0.0):
        """
        r_max: 螺旋最大半径（m）。+10mm 偏移协议下需覆盖 ~12mm。
        max_steps: 步数预算（默认 96 = 24 chunk × 4，锁存后剩余恢复窗）。
        omega: 角速度（rad/step），默认 20 step/圈。
        dz_press: 每步下压 delta（m），默认 -1mm/step。量级依据（两轮探针实测，
            diag_smoke760900.py / diag_variants_760900.py，2026-12-18）：
            - 初版 -0.05mm/step 被导纳退让吃掉（DeepSeek Q1.3）；
            - -0.25mm/step + 姿态保持后仍上漂 +0.17mm/step：锁存姿态是深插入蹲姿，
              OSC 零空间姿态控制（initial_joint 站位）持续上拉，小主任务误差产生的
              力矩打不过零空间偏置 → 需 -1mm/step 量级的主任务指令才能净下潜；
            - 过载安全由两道防线承担：f>=f_hi 暂停下压 + adm15 导纳退让。
        f_hi: 过载暂停阈值（N）；上一 chunk 均力 >= f_hi 时该步 dz=0（不硬怼，
            让导纳层消力），螺旋横向扫描继续。
        """
        self.r_max = r_max
        self.max_steps = max_steps
        self.omega = omega
        self.dz_press = dz_press
        self.f_hi = f_hi
        self.gripper_action = gripper_action
        self._t = None
        self._prev_xy = None
        self._anchor_ori = None

    def start(self, ee_ori_mat=None):
        """锁存点启动/重启螺旋。ee_ori_mat：锁存时姿态（3x3），传入则开启姿态保持伺服。"""
        self._t = 0
        self._prev_xy = np.zeros(2)
        self._anchor_ori = None if ee_ori_mat is None else np.asarray(ee_ori_mat, dtype=float).copy()

    @property
    def running(self) -> bool:
        return self._t is not None and self._t < self.max_steps

    @property
    def finished(self) -> bool:
        return self._t is not None and self._t >= self.max_steps

    def _spiral_xy(self, t: int) -> np.ndarray:
        r = self.r_max * (t / self.max_steps)
        th = self.omega * t
        return r * np.array([np.cos(th), np.sin(th)])

    def next_action(self, f_mean=None, ee_ori_mat=None):
        """返回 7D OSC_POSE delta 动作；预算耗尽返回 None。
        f_mean: 上一 chunk 的平均接触力（N），用于过载暂停下压（>= f_hi 时 dz=0）。
        ee_ori_mat: 当前姿态（3x3）；与 start() 的锚定姿态配合做主动姿态保持。"""
        if self._t is None:
            raise RuntimeError("call start() first")
        if self._t >= self.max_steps:
            return None
        xy_next = self._spiral_xy(self._t + 1)
        dxy = (xy_next - self._prev_xy) / ACTION_POS_SCALE
        self._prev_xy = xy_next
        self._t += 1
        a = np.zeros(7, dtype=np.float64)
        a[0], a[1] = dxy
        if f_mean is None or f_mean < self.f_hi:
            a[2] = self.dz_press / ACTION_POS_SCALE
        if self._anchor_ori is not None and ee_ori_mat is not None:
            err = orientation_error(self._anchor_ori, np.asarray(ee_ori_mat, dtype=float))
            a[3:6] = np.clip(err / ACTION_ORI_SCALE, -1.0, 1.0)
        a[6] = self.gripper_action
        return np.clip(a, -1.0, 1.0)

    def hold_action(self, ee_ori_mat=None):
        """预算耗尽后的保持动作：位置/下压全零，但姿态伺服继续（防止 zeros(7)
        触发 goal_ori 过期漂移——探针实测耗尽后 zeros 会 +1mm/step 上漂 + 姿态旋转）。"""
        a = np.zeros(7, dtype=np.float64)
        if self._anchor_ori is not None and ee_ori_mat is not None:
            err = orientation_error(self._anchor_ori, np.asarray(ee_ori_mat, dtype=float))
            a[3:6] = np.clip(err / ACTION_ORI_SCALE, -1.0, 1.0)
        a[6] = self.gripper_action
        return a
