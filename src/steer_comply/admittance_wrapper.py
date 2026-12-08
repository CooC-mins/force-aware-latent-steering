"""NormalAdmittance：带死区的法向虚拟导纳顺应层（20Hz 控制步级，反应式 1 步延迟）。

与旧 ForceStop/ForceDamp 相同的插槽模式：apply(action_7d, force_reading_dict)
→ (modified_action, info)。触发与退让方向使用 corrected 提取器的
obj×(peg∪env) env→obj 净三维合力 F_ctl（见 PREREGISTRATION §2）。

动作映射：action 7 维 = [Δx,Δy,Δz,Δroll,Δpitch,Δyaw,grip]；
Δxyz 缩放 output_max（默认 0.05 m/step，最终以逐轴实证为准，见 test_action_scaling）；
本层只修改 action[:3]，a[3:6] 与 grip 维永不修改。

I=0 判定说明（预注册附录 A1）：intervened = ‖dp_yield‖ > 1e-5。
退让状态 y 在过载消失后按 beta 衰减，衰减期 y 仍非零时会继续修改动作，
此时 dp_yield ≠ 0 → 该 episode 计为已干预（满足指挥部「I=0 = 整局从未修改动作」定义）。
"""
import numpy as np


class NormalAdmittance:
    def __init__(self, f_th=15.0, k_adm=3.0e-4, beta_adm=0.65,
                 d_max=0.015, output_max=0.05, enabled=True):
        self.f_th = float(f_th)
        self.k_adm = float(k_adm)
        self.beta_adm = float(beta_adm)
        self.d_max = float(d_max)
        self.output_max = float(output_max)
        self.enabled = enabled
        self.name = f"NormalAdmittance@{f_th:g}N"
        self.y_state = np.zeros(3, dtype=np.float64)

    def reset(self):
        self.y_state[:] = 0.0

    def apply(self, action, force_reading):
        a = np.asarray(action, dtype=np.float64)
        if not self.enabled:
            info = {"intervened": False, "type": None, "triggered": False,
                    "dp_yield_norm": 0.0, "alpha_block": 0.0,
                    "y_norm": float(np.linalg.norm(self.y_state)),
                    "dp_inward": 0.0, "f_ctl_norm": float(force_reading["f_ctl_norm"]),
                    "cancel_ratio": float(force_reading["cancel_ratio"])}
            return a.copy(), info

        f_vec = np.asarray(force_reading["f_ctl_vec"], dtype=np.float64)
        f_norm = float(np.linalg.norm(f_vec))
        dp_dp = a[:3] * self.output_max

        y_old = self.y_state.copy()
        triggered = f_norm > self.f_th
        if triggered:
            n_hat = f_vec / (f_norm + 1e-6)
            dp_inward = min(0.0, float(np.dot(dp_dp, n_hat)))
            alpha_block = float(np.clip((f_norm - self.f_th) / max(self.f_th, 1e-6), 0.0, 1.0))
            dp_proj = dp_dp - alpha_block * dp_inward * n_hat     # 切向分量完整保留
            self.y_state = self.beta_adm * self.y_state + self.k_adm * (f_norm - self.f_th) * n_hat
        else:
            dp_inward = 0.0
            alpha_block = 0.0
            dp_proj = dp_dp
            self.y_state = self.beta_adm * self.y_state

        y_norm = float(np.linalg.norm(self.y_state))
        if y_norm > self.d_max:
            self.y_state = self.y_state * (self.d_max / y_norm)
            y_norm = self.d_max

        dp_exec = dp_proj + self.y_state
        dp_yield = dp_exec - dp_dp
        dp_yield_norm = float(np.linalg.norm(dp_yield))
        # 位透明性（Gate-M1a 要求）：不修改动作时逐位返回原动作，
        # 且干预阈值与哈希语义一致（‖dp_yield‖ ≤ 1e-5 视为未干预）。
        if dp_yield_norm <= 1e-5:
            info = {"intervened": False, "type": None,
                    "triggered": triggered, "dp_yield_norm": 0.0,
                    "alpha_block": float(alpha_block if triggered else 0.0),
                    "y_norm": float(np.linalg.norm(self.y_state)),
                    "dp_inward": float(dp_inward), "f_ctl_norm": f_norm,
                    "cancel_ratio": float(force_reading["cancel_ratio"]),
                    "clip_loss_tangential": 0.0}
            return a.copy(), info
        # 运行期安全断言：本步新增的顺应修正（法向阻断项 + 弹性退让项）绝不反向助推硬怼。
        # 注意：衰减排残余 beta*y_old 不计入——接触法向旋转时，上一方向残留的 y 与新 F
        # 点积可合法为负（旧断言把残余算入导致误触发崩溃，2026-12-07 收窄范围；
        # 导纳律本身逐位未变，已落盘数据全部有效）。
        if triggered:
            dp_active = dp_yield - self.beta_adm * y_old
            assert float(np.dot(dp_active, f_vec)) >= -1e-7, "Admittance sign violation!"

        a2 = a.copy()
        a2[:3] = np.clip(dp_exec / self.output_max, -1.0, 1.0)
        info = {"intervened": True, "type": "admittance",
                "triggered": triggered, "dp_yield_norm": dp_yield_norm,
                "alpha_block": float(alpha_block if triggered else 0.0),
                "y_norm": float(np.linalg.norm(self.y_state)),
                "dp_inward": float(dp_inward), "f_ctl_norm": f_norm,
                "cancel_ratio": float(force_reading["cancel_ratio"]),
                "clip_loss_tangential": float(np.linalg.norm(a2[:3] * self.output_max - dp_exec))}
        return a2, info
