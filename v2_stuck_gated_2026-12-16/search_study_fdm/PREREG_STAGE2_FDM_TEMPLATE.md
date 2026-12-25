# Stage 2（FDM 冻结候选臂）验证集一次性确认预注册

> 本文件由受控 `overnight_supervisor.py` 在 Stage 1b 正式跑完并确认存在 `pass_full=True` 变体后，于 dev 评测**开始之前**由冻结模板生成。
> 模板 sha256 前16：在生成时会一并写入 `stage2_frozen_config.json` 旁记录（模板本身生成后不再改）。
> 本文件落盘时，`dev_stage2_fdm.jsonl` 与 `stage2_frozen_config.json` 尚不存在（supervisor 断言强制核验），保证预注册先于 dev 数据。

## 1. 冻结候选与分类器

- 所选变体 tag：**`{TAG}`**（来自 `fdm_summary.json` 的 `selected_for_stage2`，由 Stage 1b 冻结规则选出且经过 `pass_full=True` 复核）。
- 冻结 FDM 超参：`rho={RHO}`，`k_stale={K_STALE}`，`force_guard={FORCE_GUARD}`，`progress_eps=0.0002`。
- 早判门控：`K={K}`（20），固定主阈值 **`tau={TAU}`（0.30，与 Stage 1b 主检验阈值完全一致，不在 dev 上调）**。
- 复用分类器：`gate_search_v1/gate_clf.npz`（在训练集 500 局上以 `K=20, reg=0.01` 全量拟合的冻结文件，sha256 前16 **`{CLF_SHA}`**）；特征代码 `gate_features.py` sha256 前16 **`{FEAT_SHA}`**。评测脚本加载时强制断言这两个哈希，不符即拒绝运行。
- 门控与搜索执行规则与 Stage 1b 分支完全同构，唯一点是端到端在线闭环（无中途快照重置）：
  1. 前 `K` 个 chunk 走 Step 3 `baseline` 原路（`predict_diffused(deterministic=False)`、无导纳滤波）；
  2. 第 `K` 个 chunk 末未成功时计算 `P_fail`（纯 NumPy，不消耗 torch 全局 RNG）：
     - `P_fail < tau`（未标记）：后续永久走 baseline 原路；
     - `P_fail >= tau`（标记）：`flt.reset()` 后进入 FDM 搜索，`torch.Generator` 种子为 `derive_seed(ps, ep_seed, "v2_stage2_fdm:{tag}")`（与训练分支 salt 区分），用所选 FDM 参数驱动 OU/重采样 `w`，经 `base_policy(obs,w)` 与 `NormalAdmittance(f_th=15)` 执行，直到成功或 100 chunk 总上限。

## 2. 冻结评测范围、配对对照与门（不放宽）

- 评测范围：`79500–79599` 验证段 **恰好 100 局一次**（脚本硬守卫 `81000–81199` 禁触，且若 `dev_stage2_fdm.jsonl` 已存在则拒绝写入，保证一次性）。
- 对照：Step 3 冻结四臂文件（`baseline` 0.730、`adm15` 0.720、`rung1` 0.690、`spiral` 0.650），配对 bootstrap `B=10000, boot_seed=20261223`。
- 预演判读口径（与执行书 §2.4 对齐）：
  - **G1**：`succ(stage2_fdm) >= max(baseline+0.02, adm15+0.05)`（点估计），easy 保留率点估计 `>=0.92`（并报 Wilson CI 与 CI 下界门状态）；
  - **G2**：`hard` 恢复率点估计 `>=0.25`；
  - **G3**：`Δoe_fti` 相对冻结 baseline 配对 95% CI 上界 `<0`；`oe_ms_peak` 因 Step 3 冻结四臂历史未采集字段，dev 预演标注 unavailable，但 `stage2_fdm` 自身 `oe_ms_peak` median/p90 如实报告；若日后获批封箱，全臂统一现采 `oe_ms_peak` 做正式裁决。
  - 机制一致性自检：报告 `nonflagged_outcome_diff_vs_frozen_baseline`（未标记局结局与冻结 baseline 的差异数，期望 0）。
- 结果处置：无论验证结果 PASS 或 FAIL 都如实归档生成摘要；**封箱段 `81000–81199` 在 dev 未达标或用户未当场批准前绝不触碰**。若 dev 达标，待用户关机后开机回来单独报批一次性封箱。

## 3. 冻结代码与文件指纹（sha256 前16）

- `eval_stage2_fdm.py` = `{EVAL_SHA}`（已在训练 seed `760920/760921` 冒烟通过）
- `analyze_stage2_fdm.py` = `{ANALYZE_SHA}`
- `fdm_core.py` = `{FDM_CORE_SHA}`
- `gate_clf.npz` = `{CLF_SHA}`；`gate_features.py` = `{FEAT_SHA}`
