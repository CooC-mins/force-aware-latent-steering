# Gemini（哈基米）记忆中心

> 建立日期：2026-12-24  
> 定位：独立算法代码审计与研究协作记忆中心（仅维护本目录内笔记，严禁擅改项目源码、训练数据或预注册参数）。

---

## 1. 铁律与红线（永久有效）

1. **封箱测试集绝对禁触**：严禁读取、评测或任何形式触碰种子段 `81000–81199`（仅限另行报批后用 `--allow-sealed` 一次性正式封箱评测）。
2. **只读 / 隔离原则**：训练进程运行期间严禁干扰 GPU、训练目录或 `/dev/pts`；历史数据目录（如 `step4_rung2/`）严格 append-only。
3. **预注册纪律**：不得在当前 run 中搞事后调参；任何机制改动均须立项为新预注册实验、换独立 `--outdir` 从零重跑。
4. **【新增职责】正式开跑前代码静态预审（2026-12-26 用户硬纪律）**：所有新写/修改的闭环仿真、训练、批量评测脚本在正式开跑前（最佳在 PREREG 冻结前），必须由 Kimi 调 Gemini 氢模型做只读静态预审。收到预审请求时重点查：解包元数、变量/参数名与函数签名、未包装底层 env 对象属性归属、dict 键路径、全分支覆盖（K 前早停/未标记续跑/恢复/续训）、文件路径、PREREG mtime 与 sha 自锁守卫、指标公式与 PREREG 一致性、RNG 配对。发现 Blocker 必须明确指出；只读审查，严禁改源码或跑 GPU。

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

## 4. 2026-12-27 路线定调更新（供后续预审对齐口径）
- 原 Claude 执行书 G1/G2/G3 门已在论文层面退役（历史 PT 裁决 `g12_full_pass_g3_fail` 归档不改）；保留 G4（冻结单一共享扩散底座）与预注册诚实纪律、在线随机 `w` 盲搜止损。
- 当前主线：Phase-Dependent Steering Conflict 下物理相位/卡阻触发的双专家潜路由（不用 `p_fail` 分类器、不做 w 插值混合、不给 CBF 强加 adm15）。新主门采用 fixed-sequence 层级 Bonf(M=2)97.5% CI（Δsucc vs base >0；easy_ret≥0.94 且相对同批不早停 CBF_t0 的 Δeasy CI>0）。
- 任务名统一为 `NutAssemblySquare`（非 `NutAssemblyRound`）。跨重启最新完整状态见 `/data/coding/dsrl/HANDOFF_NEXT_SESSION_2026-12-27.md`。

## 5. 【2026-12-27 终路线锁定】Controlled-OE-DSRL（用户拍板，不再换路线）
- 用户 14:20 锁定唯一终路线 `Controlled-OE-DSRL`，严禁再建议换其它框架赛道。详见 `/data/coding/dsrl/AGENTS.md` §4.0 与顶层 `/data/coding/AGENTS.md` §0.5。
- 核心：旧 `fixed_force_penalty`（`CBF_old`）惩罚训练时几乎 0 触发且偶发 -327 尖峰（勘误 Q11/Q12），严禁再称力正则专家。新路线从 baseline 240k 暖启动，用内层逐 env-step `oe_sum_pegenv` 有界惩罚训 `CBF_v2`，并在 B1 同批 4 臂中固定顺序检验 `CBF_v2_t0` 单策略优先、`Route_v2` 路由次之，胜者唯一后再扩 5-seed、非对称跨偏移与批准后的 sealed 盲测。新代码正式开跑前仍必须 Gemini 氢冻结前代码预审 `PASS_TO_FREEZE`。
