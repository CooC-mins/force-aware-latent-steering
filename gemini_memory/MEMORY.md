# Gemini（哈基米）记忆中心

> 建立日期：2026-12-24  
> 定位：独立算法代码审计与研究协作记忆中心（仅维护本目录内笔记，严禁擅改项目源码、训练数据或预注册参数）。

---

## 1. 铁律与红线（永久有效）

1. **封箱测试集绝对禁触**：严禁读取、评测或任何形式触碰种子段 `81000–81199`（仅限另行报批后用 `--allow-sealed` 一次性正式封箱评测）。
2. **只读 / 隔离原则**：训练进程运行期间严禁干扰 GPU、训练目录或 `/dev/pts`；历史数据目录（如 `step4_rung2/`）严格 append-only。
3. **预注册纪律**：不得在当前 run 中搞事后调参；任何机制改动均须立项为新预注册实验、换独立 `--outdir` 从零重跑。

---

## 2. 项目核心上下文速查

- **研究路线**：`正方法 v2` —— 快慢门控双模态协同（`NormalAdmittance@15N` 常开 + `StuckDetector` 门控锁存 + 冻结底座 BC Diffusion Policy 潜空间注入 $w_k \in \mathbb{R}^{28}$）。
- **两级阶梯验证**：
  - **Rung-1**：零训练排斥切换（`src/steer_comply/rung1_switcher.py`）。
  - **Rung-2**：63D 力螺旋记忆（23D 几何 + 4×10D 接触探测历史）→ 28D 球面高斯 PPO（`src/steer_comply/wrench_ppo.py`）。
- **关键规范与变更记录**：
  - 批复与执行书：`docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md`
  - 变更记录：`v2_stuck_gated_2026-12-16/CHANGE_LOG.md`（`CL-001` 停滞判据改 `disp` 口径；`CL-002` 修复 `_bounded_mu` 原点零雅可比自锁）
- **核心代码路径（Step 4 Rung-2）**：
  - 模型：`src/steer_comply/wrench_ppo.py`
  - 环境：`src/steer_comply/recovery_env.py`
  - 训练：`v2_stuck_gated_2026-12-16/step4_rung2/train_rung2_ppo.py`
  - 验证评测：`v2_stuck_gated_2026-12-16/step4_rung2/eval_step4.py`（开发验证段 `79500–79599`）

---

## 3. 记忆档案索引

- [2026-12-24 Step 4 Rung-2 PPO 只读审计归档](./audit_v2_step4_2026-12-24.md)：记录 `CL-002` 修复后（`fix1`）仍存在“KL ~0.50 但训练恢复率徘徊 0.20–0.29”的机制根因、训练-验证协议错位，以及后续两条预注册改进假设（H1 同快照成组优势 / H2 解除方差锁定与防死锁）。
