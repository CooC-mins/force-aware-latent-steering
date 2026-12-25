# GateSearch v1（监督早判门控 + 随机潜搜索）预注册

> 冻结时间：2026-12-24 20:03（UTC+8）。**本文件落盘时，目录内尚无任何 `train_episodes.jsonl` 或验证集新数据。**
> 裁决与预算授权：用户 2026-12-24 转达导师决定「导师说自主权在我们，她只要结果，同意加预算」。

---

## 1. 方法定位与诚实披露

- **路线性质**：正方法 v2 pilot 在 Step 4 Rung-2（学习点均值 `mu`）首轮正式预注册负结果（`../step4_rung2_fix1/STEP4_REPORT.md`，H3 诚实负结果预案）之后的**新一代方法迭代（fix2 方向之一）**。
- **与 Rung-2 PPO 的关系**：放弃“学习点均值方向 `mu(s)`”，改为“**监督早判是否会失败 + 被标记难题执行随机潜搜索**”。动机来自：
  1. M3 W2b 负结果与 W2a cos≈−0.045：潜方向本身跨状态弱可分，点均值学习受噪声与 selection gap 双重压制；
  2. M1c `full_gaussian` 协议真相：其 ~29.8% 困难恢复是“从 chunk 0 起每 chunk 换新鲜 `N(0,I)`”的随机搜索过程，不是一次固定提示；
  3. 开发验证段上的**探索性诊断（如实披露，非预注册验证）**：
     - `fix1 --sampled`（锁存后 `N(mu,σ≈1²)`）：succ 0.690，hard 0.037（采样退化为先验盲抽，仍无增益）；
     - `fresh_from0`（全程每 chunk 新鲜 `N(0,I)`）：hard 恢复 **8/27 = 29.6%**（重现 M1c ~30% 困难恢复力），但 easy 保留 **29/73 = 39.7%**、总体 0.37（盲加毁 easy）；
     - Step3 冻结 `baseline` 的 easy 成功时间分布：前 40 chunk 已成功 68/73（93.2%），且第 54–92 chunk 是随机搜索主要成功窗口（探针中 8 个 hard 成功全部在此区间）。
- **验证段与封箱段纪律**：`79500–79599` 是预注册授权的开发验证段（用于方法开发与门预演）；上述探索性诊断已说明本设计受 dev 观察启发，因此**最终科学裁决仍以从未触碰的封箱段 `81000–81199` 一次性 G1–G4 为准**。本预注册承诺：**冻结分类器后，dev 上只跑本预注册的 1 个主候选臂一次（100 局），不根据 dev 结果微调 τ/K/reg 后原地重测同一公式**；若需迭代，必须另立新预注册并如实披露迭代历史。封箱段在任何 dev 验证达标且另行报批前严禁触碰（代码已内置硬守卫）。

---

## 2. 冻结假设与门（沿用执行书 §2.4，门限不放宽）

- **H1（早判可分性）**：仅用前 K 个 chunk 的几何/接触受力特征即可在跨 policy seed 泛化的条件下区分“后续 baseline 会失败（hard）”与“会继续成功（easy 剩余部分）”。
- **H2（G1 总体与基本盘预演）**：在 `79500–79599`（`hard` = 同批冻结 `baseline` 失败的种子子集，`easy` = `baseline` 成功子集）：
  - `succ(GateSearch) >= max(succ(baseline)+0.02, succ(adm15)+0.05)`（点估计，执行书 G1 口径）；
  - easy 保留率点估计 `>= 0.92`（同时报告 Wilson 95% CI 与 CI 下界门状态，沿用既有透明披露惯例）。
- **H3（G2 困难恢复预演）**：`hard` 恢复率点估计 `>= 0.25`（同样报告配对 Δ 与 bootstrap CI 供功效参考）。
- **H4（G3 力安全预演）**：`oe_fti` 相对 `baseline` 的配对 95% CI 上限 `< 0`；`oe_ms_peak` 一并报告（已知 Step3 冻结 `baseline` 未记 `oe_ms_peak`，若 frozen baseline 无该字段则如实标注 unavailable，封箱评测必须全臂补采）。
- 统计口径：`ep_seed` 配对 bootstrap `B=10000, boot_seed=20261223`（与 Step3/Step4 完全一致），对照臂为冻结的 `step3_{baseline,adm15,rung1,spiral}.jsonl` 原文件。

---

## 3. 冻结数据段、训练采集与特征定义

### 3.1 训练采集（只使用授权训练段）

- 脚本 `collect_gate_data.py`：`--seed0 760000 --n 500`，即训练种子 **`760000–760499`**（位于 AGENTS 授权训练段 `760000–760999` 内，与 dev `79500–79599`、封箱 `81000–81199` 零交叠；代码内置区间硬断言）。
- 协议与 Step3 `baseline` 臂逐行一致：`SALT="v2_dev_eval_v1"`，`ps=POLICY_SEEDS[(ep_seed-760000)%5]`，`+10mm`（`qpos[9]+=0.01`）偏移协议，`predict_diffused(deterministic=False)`、**不加导纳滤波器**、成功即终止、上限 100 chunks。
- 记录：全程 `base_success`、`n_chunks`、`oe_fti`、`oe_ms_peak`，以及前 35 个 chunk（或成功即提前终止）的每-chunk 特征 `[obs23(23D 末帧), eef_z, f_mean, f_max, disp_mm]`。
- 输出 `train_episodes.jsonl`（append-only），同代码哈希才允许断点续跑。

### 3.2 决策人口与特征提取（`gate_features.py`）

- **决策人口**：`n_chunks > K` 的回合（前 K 个 chunk 跑完仍未成功），与推理时门控触发点严格一致。
- 特征向量（固定 82 维 `FEATURE_DIM=82`，全部只用前 K 个已观测 chunk，零未来信息）：
  - 第 K 个 chunk 末 `obs23`（23 维）；
  - 最后 5 个 chunk `obs23` 均值（23）与标准差（23）；
  - `f_mean` 的 [K 全程均值, K 全程最大, 后 5 均值]（3）；
  - `f_max` 的 [K 全程均值, K 全程最大, 后 5 均值]（3）；
  - `disp_mm` 的 [K 全程均值, K 全程最大, 后 5 均值]（3）；
  - `eef_z` 的 [首 chunk 末高度, 第 K 末高度, 首−末下沉, 第 K−4 chunk 高度−第 K 末高度]（4）。

### 3.3 分类器、交叉验证与机械选参公式（`train_gate_clf.py`）

- 模型：纯 NumPy 实现的标准化 L2 逻辑回归，`loss = mean(BCE) + reg*sum(w^2)`（仅对 w 正则），Adam 固定 **600 步、lr=0.05**、全零初始化（凸优化，结果确定）；只读 `train_episodes.jsonl`。
- 交叉验证：按 `policy_seed ∈ {1,2,3,4,5}` **leave-one-policy-seed-out 5 折**，为决策人口产出纯 OOF `P(fail)`。
- 冻结网格：`K ∈ {20,25,30}`，`reg ∈ {0.0005,0.002,0.01}`，`τ ∈ {0.05,0.10,...,0.95}`（19 个值）。
- 预注册先验常数（选参代理假设，不用于任何训练标签生成）：未标记回合继续 baseline → 结局精确按 baseline（easy 得 1、hard 得 0）；标记回合假设 `p_keep_easy = 0.5`、`p_rec_hard = 0.25`。
- 对每个网格点计算 OOF 代理指标：
  - `easy_ret_est` = 全部训练 easy 的代理保留均值（K 前已成功记 1；K 后未标记记 1；K 后标记记 0.5）；
  - `hard_rec_est` = `0.25 × (K 后被标记 hard 数 / 全部训练 hard 数)`；
  - `proxy = w_easy*easy_ret_est + (1−w_easy)*hard_rec_est`，其中 `w_easy` = 训练集自身 easy 占比（不引用 dev 比例）。
- 机械选择规则（按序回退）：
  - **Tier 1**：在 `easy_ret_est >= 0.95` 中选 `proxy` 最大（平局依次比 `hard_rec_est` 大、`K` 大、`reg` 大）；
  - **Tier 2**（若 Tier 1 为空）：在 `easy_ret_est >= 0.93` 中同规则选；
  - **Tier 3**（若仍为空）：在全部网格中同规则选并如实记录 fallback。
- 选定 `(K, reg, τ)` 后在全部训练决策人口上重训最终模型，保存 `gate_clf.npz` 与 `clf_config.json`（含模型 sha256、特征代码 sha256、配置与 OOF 指标，记录 `dev_evaluation_status="NOT RUN YET"`），随后才允许运行验证集评测。

---

## 4. 冻结推理臂规则与验证评测（`eval_gate_search.py`）

对验证段 `79500–79599`（100 局，固定 `seed0=79500, n=100`，禁止 partial 跑）逐局执行：

1. 环境/seed/偏移与 Step4 验证相同（`EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, SALT)`，`ps=POLICY_SEEDS[(ep_seed-79500)%5]`，`+10mm`）。
2. **前 K 个 chunk（`ci=0..K−1`）**：走 baseline 路径（`predict_diffused`、不加导纳滤波）。若期间成功则立即终止（`flagged=False`，结局与 baseline 相同）。
3. **完成第 K 个 chunk（`ci=K−1`）且未成功时**：用冻结 NumPy 模型计算 `P_fail`（纯 NumPy 前向，不消耗 torch 全局 RNG）：
   - `P_fail < τ`（不标记）：后续所有剩余 chunk **永久走 baseline 路径**（不加导纳，不调用 `base_policy`）→ 理论上结局与 baseline 100% 一致（分析脚本会核查未标记局与冻结 baseline 成败差异数，期望为 0，作为一致性自检）。
   - `P_fail >= τ`（标记）：先 `flt.reset()`（adm15 滤波器清零），从下一 chunk（`ci=K`）起后续所有剩余 chunk **永久切到随机潜搜索**：每 chunk 用独立 `torch.Generator`（seed = `derive_seed(ps, ep_seed, "v2_gate_search_v1_w")`）重新采 `w ~ N(0,I_28)`，`base_policy(obs, w)` 生成动作并施加 `NormalAdmittance(f_th=15.0)` 导纳滤波，直到成功或 100 chunk 上限。
4. 检测器 `StuckDetector` 仅作旁观记录（不影响任何分支切换）。全程记录 `p_fail, flagged, K, tau, oe_fti, oe_ms_peak, w_norm_mean, n_w_inject` 及每行 `clf_sha256_16` 和模型文件 sha256 断言。

---

## 5. 验证结果处置承诺

- 若 4 门点估计预演通过（G1 succ 与 easy 点估计、G2 点估计、G3 CI 上界）：写正式报告与哈希清单，向 DeepSeek 和用户汇报，**封箱段 `81000–81199` 的一次性 G1–G4 仍需用户/导师另行明确批准后执行**，且封箱前须补齐 baseline 的 `oe_ms_peak` 同口径记录。
- 若未全过：如实写负结果/部分达标分析并保留全部产物（append-only），不以本冻结公式反复改参刷 dev；下一轮迭代须新立预注册并保留全部历史报告。
- 测试与冒烟记录：单测 4/4 PASS（特征维度/确定性、逻辑回归拟合、手算代理公式、人口边界），训练段冒烟 `760900/760901` 双分支通过（强制标记分支第 40 步搜索成功，未标记分支第 25 步 baseline 成功）；冒烟未写任何训练集或验证集文件。

---

## 6. 冻结代码指纹（sha256 前 16，先于数据产生）

| 文件 | sha256 前16 |
|---|---|
| `gate_features.py` | `904b17d1d4596a40` |
| `collect_gate_data.py` | `e8381b8a44e228ad` |
| `train_gate_clf.py` | `35a878737f69322b` |
| `eval_gate_search.py` | `beb489d13298704f` |
| `analyze_gate_search.py` | `4ee3cbdb08d0bfd7` |
| `run_pipeline.sh` | `812900573d2daea7` |
| `test_gate_search_unit.py` | `7204a1d6a73413a4` |
