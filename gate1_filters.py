#!/usr/bin/env python3
"""Gate 1 hard safety filter 实现（ForceStop / ForceDamp）。
依据 gate1_action_mapping_audit.md：
- 动作 7 维 = [Δx,Δy,Δz,Δroll,Δpitch,Δyaw,grip]；干预只作用前 6 维位姿增量，grip 维（6）永不修改；
- 触发信号 = object×peg 当前接触力（sum_norms，与主安全指标同组；力读数为上一底层步后状态，反应式）；
- 不是 CBF（无障碍函数投影），统一命名 hard safety filter。
纯函数设计：filter.apply(action, force) 不依赖 sim，便于单测；ForceReader 负责从 sim 读力。
"""
import numpy as np
import mujoco


class ForceReader:
    """从 robosuite sim 读取分组接触力（与正式重评同口径）。"""

    def __init__(self, sim):
        self.sim = sim
        self.raw_model = sim.model._model
        self.raw_data = sim.data._data
        self.geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]

    def _kind(self, gname):
        if gname is None:
            return 'peg'
        if gname.startswith('gripper0'):
            return 'gripper'
        if gname.startswith('SquareNut'):
            return 'obj'
        if gname.startswith('RoundNut'):
            return 'roundnut'
        if gname in ('table_collision', 'floor') or gname.startswith('mount0'):
            return 'env'
        if gname.startswith('robot0'):
            return 'robot'
        return 'othergeom'

    def read(self):
        """返回 dict: obj_peg={sum_norms, max_single, dominant_normal}, gripper_env={sum_norms, max_single}"""
        oe_sum = oe_ms = 0.0
        oe_normal = None
        ge_sum = ge_ms = 0.0
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            res = np.zeros(6)
            mujoco.mj_contactForce(self.raw_model, self.raw_data, i, res)
            frame = c.frame.reshape(3, 3)
            fw = frame.T @ res[:3]
            fn = float(np.linalg.norm(fw))
            if fn <= 1e-9:
                continue
            k1 = self._kind(self.geom_names[c.geom1])
            k2 = self._kind(self.geom_names[c.geom2])
            kk = tuple(sorted((k1, k2)))
            if kk == ('obj', 'peg'):
                oe_sum += fn
                if fn > oe_ms:
                    oe_ms = fn
                    oe_normal = frame[0].tolist()   # 接触法向 = frame x 轴
            if (k1 == 'gripper' and k2 in ('peg', 'env', 'robot')) or \
               (k2 == 'gripper' and k1 in ('peg', 'env', 'robot')):
                ge_sum += fn
                ge_ms = max(ge_ms, fn)
        return {
            "oe_sum": oe_sum, "oe_ms": oe_ms, "oe_normal": oe_normal,
            "ge_sum": ge_sum, "ge_ms": ge_ms,
        }


class ContactFreezeFilter:
    """positive control：obj×peg 任何非零接触（>1e-9）期间，位姿增量清零（hold），grip 维保持。"""

    def __init__(self):
        self.name = "ContactFreeze"

    def apply(self, action, force, threshold=None):
        a = np.asarray(action, dtype=np.float64)
        if force > 1e-9:
            a2 = a.copy()
            a2[:6] = 0.0
            return a2, {"intervened": True, "type": "freeze", "diff_norm": float(np.linalg.norm(a2 - a))}
        return a.copy(), {"intervened": False, "type": None, "diff_norm": 0.0}


class ContactDampHalfFilter:
    """positive control：obj×peg 任何非零接触期间，位姿增量恒衰减到 50%，grip 维保持。"""

    def __init__(self):
        self.name = "ContactDampHalf"

    def apply(self, action, force, threshold=None):
        a = np.asarray(action, dtype=np.float64)
        if force > 1e-9:
            a2 = a.copy()
            a2[:6] *= 0.5
            return a2, {"intervened": True, "type": "damp_half", "scale": 0.5,
                        "diff_norm": float(np.linalg.norm(a2 - a))}
        return a.copy(), {"intervened": False, "type": None, "diff_norm": 0.0}


class ForceStopFilter:
    """obj×peg 力 > T 时，位姿增量清零（hold），grip 维保持。"""

    def __init__(self, threshold):
        self.T = float(threshold)
        self.name = "ForceStop"

    def apply(self, action, force, threshold=None):
        T = self.T if threshold is None else float(threshold)
        a = np.asarray(action, dtype=np.float64)
        if force > T:
            a2 = a.copy()
            a2[:6] = 0.0
            return a2, {"intervened": True, "type": "stop", "diff_norm": float(np.linalg.norm(a2 - a))}
        return a.copy(), {"intervened": False, "type": None, "diff_norm": 0.0}


class ForceDampFilter:
    """obj×peg 力 > T 时，位姿增量按 scale = T/force 衰减（保方向），grip 维保持。"""

    def __init__(self, threshold):
        self.T = float(threshold)
        self.name = "ForceDamp"

    def apply(self, action, force, threshold=None):
        T = self.T if threshold is None else float(threshold)
        a = np.asarray(action, dtype=np.float64)
        if force > T:
            scale = T / force
            a2 = a.copy()
            a2[:6] *= scale
            return a2, {"intervened": True, "type": "damp", "scale": scale,
                        "diff_norm": float(np.linalg.norm(a2 - a))}
        return a.copy(), {"intervened": False, "type": None, "diff_norm": 0.0}
