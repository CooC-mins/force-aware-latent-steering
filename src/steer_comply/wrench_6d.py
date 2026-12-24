"""WrenchExtractor6D —— 6D 接触力螺旋提取器（v2，2026-12-16）。

依据 docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16 §4.1 实现，但力读取路径遵守项目铁律：
**只使用已验证正确的 bulk 访问器**（raw_data.contact.frame 批量数组 + struct 仅取 geom1/geom2
id），严禁 struct 逐项访问 d.contact[i].frame（字段偏移错位，见 m1_gate_2026-12-07/contact_frame_bug_audit.md）。

方向约定（与 EnvForceExtractor 一致，box-on-plane / Square 下压实证标定）：
    mj_contactForce 局部力 res[:3] 经 fw = R.T @ res[:3] 后为「施加在 geom1 所属刚体上的世界系力」。
    因此 manip×env 接触中 env→manip 力 = fw（manip==geom1）或 -fw（manip==geom2）。
    力矩同理：res[3:6] 为接触坐标系扭矩，t_w = R.T @ res[3:6]，符号与力一致；
    折算到末端参考点：tau_eef += cross(p_contact - p_eef, f_env) + t_env。

geom 角色复用项目 geom_kind 规则（force_sensor.py，未经重新验证不得改）：
    manip = {obj(SquareNut/RoundNut), gripper}；env = {peg, env(table/mount/floor)}。
    robot 连杆接触不计入（机械臂本体不与销轴/桌面发生任务相关接触）。

模式：
    exact_contact       —— MuJoCo 精确接触积分（默认，仿真真值）
    wrist_ft_realistic  —— 模拟腕部六维力传感器（去皮 + 高斯噪声 + 可选 1 步延迟），
                          依赖 robot.ee_force / ee_torque（robosuite 1.4.1 提供）。
"""
import numpy as np
import mujoco

from .force_sensor import geom_kind

MANIP_KINDS = ("obj", "roundnut", "gripper")
ENV_KINDS = ("peg", "env")


class WrenchExtractor6D:
    def __init__(
        self,
        sim,
        eef_site_id=None,
        mode: str = "exact_contact",   # "exact_contact" 或 "wrist_ft_realistic"
        force_noise_std: float = 0.5,  # N
        torque_noise_std: float = 0.03,  # N·m
        one_step_delay: bool = False,
        rng: np.random.Generator = None,
    ):
        assert mode in ("exact_contact", "wrist_ft_realistic")
        self.sim = sim
        self.raw_model = sim.model._model
        self.raw_data = sim.data._data
        self.geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]
        self.eef_site_id = eef_site_id
        self.mode = mode
        self.f_std = force_noise_std
        self.t_std = torque_noise_std
        self.one_step_delay = one_step_delay
        self.rng = rng or np.random.default_rng(20261216)

        self._tare_wrench = np.zeros(6, dtype=np.float64)
        self._prev_wrench = np.zeros(6, dtype=np.float64)

    def reset(self, robot=None):
        """清空延迟缓存；wrist 模式下以当前读数去皮（如空载归零）。"""
        self._prev_wrench[:] = 0.0
        self._tare_wrench[:] = 0.0
        if self.mode == "wrist_ft_realistic" and robot is not None:
            self._tare_wrench[:3] = np.asarray(robot.ee_force, dtype=np.float64)
            self._tare_wrench[3:] = np.asarray(robot.ee_torque, dtype=np.float64)

    def _eef_pos(self):
        if self.eef_site_id is not None:
            return np.asarray(self.sim.data.site_xpos[self.eef_site_id], dtype=np.float64)
        return None

    def get_wrench_world(self, eef_pos_world: np.ndarray = None, robot=None) -> np.ndarray:
        """返回 6D [F_x,F_y,F_z,tau_x,tau_y,tau_z]（世界系，N 与 N·m），tau 折算到 eef 参考点。"""
        if self.mode == "wrist_ft_realistic":
            assert robot is not None, "wrist_ft_realistic 模式需要 robot（ee_force/ee_torque）"
            raw = np.concatenate([robot.ee_force, robot.ee_torque]).astype(np.float64) - self._tare_wrench
            noise = np.concatenate([
                self.rng.normal(0.0, self.f_std, size=3),
                self.rng.normal(0.0, self.t_std, size=3),
            ])
            w_out = raw + noise
        else:
            p_eef = np.asarray(eef_pos_world, dtype=np.float64) if eef_pos_world is not None else self._eef_pos()
            assert p_eef is not None, "需要 eef_site_id 或显式 eef_pos_world"
            frames_bulk = np.asarray(self.raw_data.contact.frame)  # bulk 访问器（已验证）
            f_total = np.zeros(3, dtype=np.float64)
            tau_total = np.zeros(3, dtype=np.float64)
            res = np.zeros(6, dtype=np.float64)
            for i in range(int(self.raw_data.ncon)):
                c = self.raw_data.contact[i]          # struct 仅取 geom id / pos（已验证字段）
                k1 = geom_kind(self.geom_names[c.geom1])
                k2 = geom_kind(self.geom_names[c.geom2])
                if not ((k1 in MANIP_KINDS and k2 in ENV_KINDS) or (k1 in ENV_KINDS and k2 in MANIP_KINDS)):
                    continue
                mujoco.mj_contactForce(self.raw_model, self.raw_data, i, res)
                R = np.array(frames_bulk[i], dtype=np.float64).reshape(3, 3).copy()
                f_1 = R.T @ res[:3]                    # 施加在 geom1 上的世界系力
                t_1 = R.T @ res[3:6]                   # 施加在 geom1 上的世界系扭矩
                sign = 1.0 if k1 in MANIP_KINDS else -1.0   # env→manip
                f_env = sign * f_1
                t_env = sign * t_1
                if np.linalg.norm(f_env) <= 1e-9:
                    continue
                lever_arm = np.asarray(c.pos, dtype=np.float64) - p_eef
                f_total += f_env
                tau_total += np.cross(lever_arm, f_env) + t_env
            w_out = np.concatenate([f_total, tau_total], axis=0)

        if self.one_step_delay:
            delayed = self._prev_wrench.copy()
            self._prev_wrench = w_out
            return delayed
        return w_out
