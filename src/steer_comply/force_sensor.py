"""corrected-force 接触力提取器（统一接口：评估指标与控制器共用）。

唯一允许的力读取路径：
    frames_bulk = np.asarray(raw_data.contact.frame)   # bulk 访问器（已验证正确）
    R = frames_bulk[i].reshape(3, 3)                   # 同一步内复制
    fw = R.T @ res[:3]                                  # 世界系力

方向约定（验证门以 box-on-plane 与 Square 下压接触实证标定）：
    mj_contactForce 返回的局部力 res[:3] 经 frame 变换后的 fw 为
    「施加在 geom2 所属刚体上的力」（世界系，实测：box-on-plane 中 box 为 geom2
    时 fw=+z ≈ +9.8N，与物理一致）；施加在 geom1 上的力为 -fw。
    因此对 obj×(peg∪env) 接触：
        obj == geom2 → env→obj 力 = +fw
        obj == geom1 → env→obj 力 = -fw
    物理自检：螺母沿 -z 压在桌面/销轴顶面时，F_ctl[2]（env→obj）必须 > 0
    （指向上方脱离侧）；反向即实现错误，测试阻断。

geom 分类规则与 gate1_filters._kind 一致（未经重新验证前不得改规则）；
geom id 使用 struct 访问器（geom1/geom2 字段已验证正确），frame 一律用 bulk。
"""
import numpy as np
import mujoco


def geom_kind(gname):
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


class EnvForceExtractor:
    """从 robosuite sim 提取 corrected 接触力（bulk 访问器唯一路径）。"""

    def __init__(self, sim):
        self.sim = sim
        self.raw_model = sim.model._model
        self.raw_data = sim.data._data
        self.geom_names = [sim.model.geom_id2name(g) for g in range(sim.model.ngeom)]

    def read(self):
        """返回 dict（全部由 bulk frame 路径计算；范数守恒已验证精确 1.0）：

        f_ctl_vec(3)/f_ctl_norm: obj×(peg∪env) 的 env→obj 净三维合力（控制器输入）
        oe_sum:      obj×peg 逐接触范数求和（旧 Damp/Stop 触发口径，诊断用）
        oe_sum_pegenv / oe_ms / oe_normal: 冻结指标口径（评估用）
        f_manipall_norm: (obj∪gripper)×(peg∪env) 净合力模长（诊断）
        cancel_ratio: obj×(peg∪env) 组 ‖ΣF_i‖/Σ‖F_i‖（多接触抵消诊断）
        ge_sum/ge_ms: gripper×{peg,env,robot}（高能碰撞诊断）
        contacts_debug: 逐接触明细（供验证门复核）
        """
        ncon = int(self.sim.data.ncon)
        frames_bulk = np.asarray(self.raw_data.contact.frame)  # live view, 同一步内复制

        f_ctl = np.zeros(3)
        f_manip = np.zeros(3)
        oe_norm_sum_pegenv = 0.0   # Σ‖F_i‖ obj×(peg∪env)
        oe_sum_peg = 0.0           # Σ‖F_i‖ obj×peg（旧口径）
        oe_ms = 0.0
        oe_normal = None
        ge_sum = 0.0
        ge_ms = 0.0
        contacts_debug = []

        for i in range(ncon):
            c = self.raw_data.contact[i]          # struct 访问器仅用于 geom id（已验证）
            res = np.zeros(6)
            mujoco.mj_contactForce(self.raw_model, self.raw_data, i, res)
            R = np.array(frames_bulk[i], dtype=np.float64).reshape(3, 3).copy()
            loc = res[:3].astype(np.float64)
            fw = R.T @ loc                        # 施加在 geom1 上的世界系力
            fn = float(np.linalg.norm(fw))
            if fn <= 1e-9:
                continue
            g1 = self.geom_names[c.geom1]
            g2 = self.geom_names[c.geom2]
            k1 = geom_kind(g1) if g1 else 'peg'
            k2 = geom_kind(g2) if g2 else 'peg'
            contacts_debug.append({
                "i": i, "pair": f"{g1}x{g2}", "kinds": f"{k1}x{k2}",
                "fn": fn, "fw": [float(x) for x in fw],
                "frame_ortho_err": float(np.linalg.norm(R @ R.T - np.eye(3))),
            })

            kk = tuple(sorted((k1, k2)))
            # obj×(peg∪env) 组
            if kk in (('obj', 'peg'), ('env', 'obj')):
                f_on_obj = fw if k2 == 'obj' else -fw   # env→obj
                f_ctl += f_on_obj
                oe_norm_sum_pegenv += fn
                if kk == ('obj', 'peg'):
                    oe_sum_peg += fn
                if fn > oe_ms:
                    oe_ms = fn
                    n = R[0].copy()                   # frame x 轴 = geom1→geom2 法向
                    if k1 == 'obj':                   # obj 为 geom1 时法向指向 obj→env，
                        n = -n                        # 翻转为 env→obj（指向脱离侧）
                    oe_normal = n
            # manip(obj∪gripper)×env(peg∪env) 净合力（诊断）
            manip_side = ('obj', 'gripper')
            env_side = ('peg', 'env')
            if (k1 in manip_side and k2 in env_side) or (k2 in manip_side and k1 in env_side):
                f_on_manip = fw if k2 in manip_side else -fw
                f_manip += f_on_manip
            # gripper×{peg,env,robot} 高能碰撞诊断
            if (k1 == 'gripper' and k2 in ('peg', 'env', 'robot')) or \
               (k2 == 'gripper' and k1 in ('peg', 'env', 'robot')):
                ge_sum += fn
                ge_ms = max(ge_ms, fn)

        cancel_ratio = float(np.linalg.norm(f_ctl) / oe_norm_sum_pegenv) \
            if oe_norm_sum_pegenv > 1e-9 else 1.0

        return {
            "f_ctl_vec": f_ctl,
            "f_ctl_norm": float(np.linalg.norm(f_ctl)),
            "oe_sum": oe_sum_peg,
            "oe_sum_pegenv": oe_norm_sum_pegenv,
            "oe_ms": oe_ms,
            "oe_normal": oe_normal if oe_normal is not None else np.zeros(3),
            "f_manipall_norm": float(np.linalg.norm(f_manip)),
            "cancel_ratio": cancel_ratio,
            "ge_sum": ge_sum,
            "ge_ms": ge_ms,
            "contacts_debug": contacts_debug,
        }
