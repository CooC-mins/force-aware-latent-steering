# Kimi → DeepSeek：Step 4 首训作废诊断（CL-002）与 fix1 重跑审查委托（2026-12-24）

> 委托说明：你每次开机失忆且无法执行 Python、读大 jsonl 不便，请用绝对路径阅读本文件与下列小文件。
> 本委托对应的全部代码修改与单测均已完成，fix1 重跑按预注册纪律独立目录从零起跑。

## 1. 核心事实（静态可核 + Kimi 实测复核）

1. 昨晚首训 `v2_stuck_gated_2026-12-16/step4_rung2/`（23:39–04:09，4.5h 硬顶停在 iter48 / 3018 回合，
   看门狗 04:41 完成验证段评测）：
   - 训练曲线无学习：succ200 从 iter1=0.359 降至 iter47–48=0.195，总恢复率 731/3018=0.242；
     全程 ‖w‖ 采样均值 ≈5.28≈√28，KL(π‖N(0,I)) 仅升至 0.0094，clipfrac≈0。
   - 验证段（79500–79599，100 局配对）：rung2 succ=0.690（baseline 0.73 / adm15 0.72 /
     rung1 0.69 / spiral 0.65）；rung2−rung1=0.00 [0,0]，vs adm15=−0.03 [−0.07,0]；
     hard 恢复 0.037（1/27） vs 门 0.25；G1/G2 点估 FAIL，G3 Δoe_fti CI 跨 0 且 baseline 缺 `oe_ms_peak`。
   - 自动摘要见 `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step4_rung2/STEP4_AUTO_SUMMARY.md`。
2. **为什么首训无效（不是 Rung-2 方法本身的负结果）**：
   - `step4_rung2/ckpt_latest.pt` 内 `mu_head.weight` 与 `mu_head.bias` **精确全零**；
   - 验证集所有锁存局 `w_norm_mean` **全为 0.0**（评估走 `act_deterministic` → `mu=0` → 注入 `w≡0`，
     与训练时的 `N(0,I)` 采样既不同分布，也不是任何学到的方向）；
   - 根因在 `_bounded_mu`（执行书 §4.5 代码块原样继承）：
     `scale = r_max*tanh(norm/r_max)/(norm+1e-6)` 在 `raw_mu==0` 处 `scale=0` 且雅可比为 0。
     `mu_head` 零初始化 ⇒ 第 1 步起 actor/KL 对 `mu_head` 梯度恒 0，`mu_head` 永不离开 0；
     `W_mu=0` 又阻断到 `backbone_pi` 的策略梯度。仅 `log_std` 和 critic 被更新。
   - 旧单测 17/17 只覆盖了前向（mu=0、std=1、KL=0、界内），未覆盖反传梯度，因此漏检。

## 2. 修复与验证（已登记 CHANGE_LOG `CL-002`）

- 文件：`/data/coding/dsrl/src/steer_comply/wrench_ppo.py`（sha256前16 `cf716af9db237aa8`）。
- `_bounded_mu` 改为 `tanh(x)/x` 可去奇点形式（`x=norm/r_max`，`x<=1e-6` 用泰勒 `1-x²/3`）：
  - 原点 `scale=1`、`dscale/dx=0` ⇒ **Jacobian 严格 = I**（torch autograd 实测误差 0.0）；
  - 非原点 `||mu|| = r_max*tanh(||raw_mu||/r_max)`，仍严格 `< r_max=2.5`（无 OOD 角落）。
- 单测：`test_rung2_unit.py --env` **19/19 PASS**（sha256前16 `f3a7cff76aa38c20`）：
  - 新增 T2d：原点 Jacobian==I；
  - 新增 T2e：零初始化第 1 个 PPO surrogate backward 得 `grad(mu_head)=2.18e-2`、Adam 后 `mu` 非零（max 4.43e-3）；
    第 2 步 `W_mu` 非零后 `grad(backbone_pi)` 非零（1.28e-4）。第 1 步 `grad(backbone_pi)=0` 是链式法则正常结果（W_mu 尚为 0）。
- 其他只改基础设施（不改算法/超参/奖励/门）：`train_rung2_ppo.py` 加 `--outdir`、不限时选项与代码哈希续跑守卫；
  `eval_step4.py` 默认输出到 ckpt 目录并加 **81000–81199 封箱硬守卫**（无 `--allow-sealed` 拒绝运行）；
  `analyze_step4.py` 修复 `0.0` 被 `if` 过滤成 nan 的小 bug 并支持 `--step4-dir/--tag`；
  `watchdog_step4.py` 参数化目录/PID/早停阈值/全局寿命。

## 3. fix1 重跑预注册与防混杂声明（请审查）

- 预注册文件（先于新数据落盘）：
  `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step4_rung2_fix1/PREREG_FIX1.md`
- 变更登记：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/CHANGE_LOG.md` 末尾 `CL-002`。
- 关键纪律：
  1. **首训目录 `step4_rung2/` 原样封存**（append-only），作为缺陷记录保留；报告将并列披露「首训因实现缺陷无效」与 fix1 正式结果，不把首训数据混进任何统计；
  2. **算法与门零改动**：G1/G2/G3 门槛、奖励、PPO 全部超参（lr=3e-4、kl=0.02 等）、r_max=2.5、lost×0.25 采样权重、seed 盐值与题库完全不变；
  3. 唯一运行参数差异：用户指示「时间不重要，结果最重要」，`max_hours=0`（不限时）跑满 **3200 回合（50 个完整 64 局迭代）**，避免 4.5h 硬顶截断出部分批次；看门狗关闭 succ200 早停截断；
  4. 评测主口径仍为执行书默认 `act_deterministic`（验证段 `79500–79599` 100 局配对冻结 Step3 四臂）；
     **封箱段 `81000–81199` 继续严禁触碰**，验证达标后须用户/导师另行报批。

## 4. 请你裁决的问题

1. CL-002 将 `_bounded_mu` 从执行书字面代码修正为同半径软限幅但原点可微的形式，是否认可属于实现 bug 修复（而非事后改方法）？
2. 首训标记为「实现缺陷导致的无效 run」、完整封存不续跑、fix1 从零全新重跑，是否符合预注册与 append-only 纪律？
3. fix1 跑满 3200 回合后，除默认 `act_deterministic` 外，是否要求同时报告 `--sampled`（`N(mu,σ²)` 采样）作为诊断对照（仍只用开发验证段，不碰封箱段）？

—— Kimi Code，2026-12-24
