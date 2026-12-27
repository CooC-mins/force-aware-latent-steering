# 跨重启完整记忆交接（写给 2026-12-27 之后开机的 Kimi Code）

> 写于 **2026-12-27 00:34（UTC+8）**。容器层 `/root/.kimi` 在重建后会丢失（本对话上下文随之消失），持久盘 `/data/coding` 与 `/data/.secrets` 保留。
> 你读完本文 + `/data/coding/AGENTS.md` + `/data/coding/dsrl/AGENTS.md` + `数据更新记录_2026-12-26.md`（§1–11）+ `数据更新记录_2026-12-27.md`（全文）后，就应当**完全等同于写这份文件时的那个 Kimi**。请严格执行其中的纪律、口吻与判断标准。

---

> **【2026-12-27 14:20 终路线锁定（用户原话：“这就算是我们的终路线了吧，我不想再变动了”）】**：最终锁定路线为 **`Controlled-OE-DSRL`**（详见 `dsrl/AGENTS.md` §4.0 完整执行骨架与预留种子段，它是唯一合法后续路线）。要点：B1（1-seed `ps=1`，暖启动 `baseline_240k` + 内层逐 step `oe_sum_pegenv` 有界 Huber 力惩罚 + critic-only burn-in + 原生 `_store_transition`，4 臂 `baseline/CBF_v2_t0/Route_v2/CBF_old_t0` 固定顺序层级 M=1 逻辑 α=0.05 选唯一胜者，评测段 `763600–763799` n=200；最多 2 轮、第 2 轮换新预留段 `764800–764999`，两轮不过触发硬止损只向用户报账不自行换路线）→ B2/B3（补 5-seed 后在 `763800–764199` 内验证唯一胜者）→ B4（非对称跨偏移 `764200–764399`/`764400–764599`/`764600–764799`）→ B5（用户批准启封 sealed）。**严禁再提/换其它路线（旧 CBF_old 纯扩 A 线、RCL 卡阻快照线、盲冲第 2 任务等一律废弃）。** 每个新脚本开跑前仍须 Gemini 氢冻结前预审 `PASS_TO_FREEZE` 并冻结 PREREG。B1 目录：`v2_stuck_gated_2026-12-16/cbf_v2_controlled/`（代码准备与运行状态先看该目录 `STAGE.txt` 及 `数据更新记录_2026-12-27.md` 最新节）。

> **【2026-12-27 13:02 新实验在跑更新】PG 收官后，用户于 12:53 批准了新稀疏物理门实验 SG（Sparse Phase-Stall Gate），已于 12:59:56 冻结 `v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/PREREG_SG.md`（sha16 `bc4da5fa77dc2943`，mtime `1798347596.634804242`，chmod 444），13:00 启动 `run_sg_now.sh`（种子 `763400–763599` n=200，4 臂 `baseline/CBF_t0/PhaseStallGate/Timer20`，唯一确证候选 `PhaseStallGate` M=1 fixed-sequence 95% CI）。若跨会话接管时 SG 进程已死且该目录 `sg_analysis.json` 不存在：在该目录执行 `( nohup bash run_sg_now.sh > runner_resume.log 2>&1 < /dev/null & echo $! > run.pid )` 自动跳过已完成 seed 续跑（严禁改 PREREG 与冻结脚本）；若已 DONE：按收官清单补登 ledger claim（含 `sg_episodes.jsonl`/`sg_meta.json`/`sg_analysis.json`/`SG_HANDOFF_REPORT.md` 入 manifest）、更新 `AGENTS.md` 0j 与数据更新记录，再跑 `build_ledger.py` 与 `verify_and_tabulate.py`。完整设计细节见 `数据更新记录_2026-12-27.md` §6 与 `dsrl/AGENTS.md` 0j。**

> **【23:25 用户新增硬纪律：一次只跑一个实验，禁止自动连跑下一个】** 当前 B1 第 1 轮（`run_b1_formal.sh` 内部 train→eval→analyze，属同一个预注册实验）跑完后必须停下（它不会接任何后续实验）。后续 B1 第 2 轮或 B2/B3/B4 等任何新实验，**一律先核验前实验报告、过预审冒烟、并经用户单独确认后再单独启动，绝不写跨实验自动接力脚本、绝不在半夜自动盲接新实验**。若某新实验因未就绪失败应立刻退出报错，不留从半夜烧到早上的空耗链。

> **【B1 无人值守自动链状态与恢复说明（用户 14:45 外出，全自动执行无需用户喊开始）】** 独立 nohup 守护链 `prepare_and_freeze_b1.sh` 在目录 `v2_stuck_gated_2026-12-16/cbf_v2_controlled/`。查状态看 `PREP_STATE.txt`（`PREPARING` 等待 SG / `FORMAL_LAUNCHED` 已启动正式 / `PREP_FAIL` 冻结前失败停止且 0 正式数据）与 `prereg_freeze_record.txt`（冻结 sha16/mtime）。若 `PREP_FAIL.txt` 存在：只准读日志排查并向用户汇报，**不得**擅自启动正式训练；修改任何代码须重新过 Gemini 氢预审并更新 PREREG sha 表（`b1_penalty_frozen.json`/`precheck_traces.json` 为 append-only 不得覆盖）。若已 `FORMAL_LAUNCHED`：正式流水线由 `run.pid` 跑 `run_b1_formal.sh`，`STAGE.txt` 依次为 `TRAIN_FORMAL→EVAL_FORMAL→ANALYZE→DONE`，日志 `train_formal.log`/`pipeline.log`；若进程被容器重启打断且 `STAGE` 非 `DONE`：若 `b1_train_done.json` 已存在，直接子 shell `( nohup bash run_b1_formal.sh > runner_resume.log 2>&1 < /dev/null & echo $! > run.pid )` 跳过训练续跑评测剩余 seed；若训练中途被打断（无 `b1_train_done.json`，有 `formal_train_ps1_tmp` 残目录）：在 `PREREG_CBF_V2_B1.md` 冻结哈希未变、0 正式评测数据已见的前提下，先把残目录改名为 `formal_train_ps1_tmp.crash_<时间戳>` 留存（严禁删除覆盖），再按上述命令重启 `run_b1_formal.sh`（同冻结超参重跑训练）。收官后按 dsrl/AGENTS §4.0 与 `数据更新记录_2026-12-27.md` 补登 ledger claim、`PREREG_CBF_V2_B1.md`/`b1_penalty_frozen.json`/`b1_meta.json`/`b1_train_done.json`/`b1_analysis.json`/`B1_REPORT.md` 及定稿后的 `b1_episodes.jsonl` 入 manifest 并跑 `build_ledger.py`+`verify_and_tabulate.py`。

> **【2026-12-27 12:50 PG 收官更新】PG 实验已于 05:20 完整跑完并自动分析（`STAGE=DONE`、`PIPELINE_EXIT=0`、200/200 行，收官入账与 I=0/PREREG/哈希核验已全部完成，GPU 空闲，无需续跑）**。结果：落入 `easy_protection_only_no_sig_succ_gain`（`pareto_ok=[]`），base 0.755 / CBF_t0 0.725（hard_rec 0.551、easy_ret 0.7815）/ ContactGate 0.740（easy 0.9073）/ StallGate 0.785（easy 0.9934，但 Δsucc +0.03 的 Bonf97.5% CI [0.0,0.065] 下界=0 未严格>0 且 100% 切换主要走 ci=50 兜底）。完整数字与事后互补性拆解见 `数据更新记录_2026-12-27.md` §5。下一步新实验须用户批准预算后另写 PREREG、过 Gemini 氢预审再开跑。下文 §1–§3 保留作 PG 历史档案与协议模板。

## 1. 开机后立刻做的 4 件事（不要先问用户一堆问题，先自己查状态）
1. 跑下面命令确认 `phase_gate_pilot` 是否活着或已收官：
   ```bash
   cd /data/coding/dsrl/v2_stuck_gated_2026-12-16/phase_gate_pilot
   date '+%F %T'; cat STAGE.txt; wc -l pg_episodes.jsonl 2>/dev/null; tail -n 5 pipeline.log
   ls -la PG_HANDOFF_REPORT.md pg_analysis.json PIPELINE_EXIT_CODE 2>/dev/null
   ps -eo pid,etime,pcpu,cmd | grep -E "run_pg_now|eval_pg_handoff" | grep -v grep
   ```
2. 若进程已死且 `PG_HANDOFF_REPORT.md` 不存在（例如容器重启打断了仿真）：不要重写代码、不要改任何冻结文件，直接在子 shell 里断点续跑：
   `( nohup bash run_pg_now.sh > runner_resume.log 2>&1 < /dev/null & echo $! > run.pid )`
   - 它会重跑单测（秒级）和冒烟（GPU 约 8 分钟），然后自动读 `pg_meta.json` 校验哈希/PREREG mtime 并**跳过 `pg_episodes.jsonl` 中已完成的 seed** 继续跑剩余种子。
   - 若 `STAGE.txt == DONE` 且 `PIPELINE_EXIT_CODE` 为 `PIPELINE_EXIT=0`：直接按第 3 节“收官清单”收尾并向用户汇报结果。
   - 若仍在跑：简洁报告当前 `X/200`、最新 `pipeline.log` 行、进程健康与按近期速率推算的完成时间，然后继续按本文第 5 节“下一步路线”推进或等待。
3. 若用户开机就问“结果怎么样/跑到哪了”，先给数字和结论，不要只给过程描述。

---

## 2. 用户是谁、他要什么、什么该问什么不该问（2026-12-27 00:05 最新定调）
- **导师画像**：导师不懂具体技术细节，她的规划书/执行书（含 G1–G4 门）也是用 Claude 生成的。用户原话：“问她的话其实是问另一个 AI……问她具体怎么实现我觉得浪费时间，她更喜欢做出 SOTA，因为便利发顶刊。”
- **因此**：
  - **不要再把“去问导师 G3 口径怎么改 / 要不要进 dev”当成默认下一步建议**。导师只要顶刊级 SOTA / 强正向结果，实现路径由我们自己拍板。
  - 用户喜欢**自主、果断、有实证依据、能自己纠错**的助手。外部 AI（Gemini）的意见要听，但必须**自己读代码、查 checkpoint mtime、核对协议**验证后再采纳（外部模型曾把 CBF 训练估快 2–3 倍、没注意 `cbff_system_compare` 是成功早停、提议过与均值坍缩冲突的 w 插值混合——这些都靠本地核查纠正了）。
  - 用户已明确授权：**需要独立审查或战略会诊时可自行调用 Gemini 氢（`gemini-4-hydrogen`）或 Neon（`gemini-4-neon`），无需每次先请示**。用完即关、查无残留、汇报调用次数与耗时。
  - **算力/停机**：用户 00:08 原话“**没有 3 点限制，效率至上，连着跑**”。排实验不用为了 03:00 提前停机截断（但逐 seed 原子 `fsync` 与断点续跑仍保留作保险）。若用户没提重启，也不要反复拿“03:00 关机”当借口拖延开跑。
  - **不可交易的红线**：绝不伪造数据、绝不事后改旧 PREREG 门冒充 PASS（旧负结果保留归档）、绝不碰 `sealed 81000–81199`（留到方法彻底定稿后一次性盲测）、未经用户当场明确批准**绝不 `git commit/push/reset`**、不碰 dev `79500–79599`（已暴露 9 个结果文件、n=100 功效不足，验证一律用全新零暴露种子段）。

---

## 3. 当前正在运行的实验：物理相位/卡阻双专家潜路由（PG 4 臂预注册）

### 3.1 基本信息与指纹（冻结，严禁改动）
- 目录：`/data/coding/dsrl/v2_stuck_gated_2026-12-16/phase_gate_pilot/`
- PREREG：`PREREG_PG_HANDOFF.md`，权限 `444`，sha16 **`b74f2426951ecf69`**，mtime epoch **`1798301687.205203682`**（写入文件时间 `00:14`，00:20 前冻结，正式数据文件在其冻结后才开始创建）。
- 冻结代码 sha16：`gate_core.py=fdeb47f9d2bdc4dc`、`eval_pg_handoff.py=e389b3fafa6e3ee8`、`analyze_pg_handoff.py=b3ca7e4c5b79650b`、`test_pg_unit.py=fe47032b23857512`、`run_pg_now.sh=39a49d780c7a7dad`。
- 种子段：**`763200–763399`（n=200，ps=1..5 各 40，`ps = POLICY_SEEDS[(seed-763200)%5]`）**，开跑前全库扫描 `.jsonl` 与所有历史 `ep_seed` **0 重叠**。`+10mm`（`OFFSET_DX=0.01`），`SALT="v2_dev_eval_v1"`，任务 **`NutAssemblySquare`**（robomimic `square`，**不是** `NutAssemblyRound`）。
- 启动信息：00:20 启动 `run_pg_now.sh`（初始 runner PID `61200`，记录于 `run.pid`），`00:25` 进入 `STAGE=FORMAL`（初始正式 python PID `62102`）。冒烟标志：`PG_SMOKE_PASS (nonstop_400_steps=True, pre_switch_traj_identity=True, unswitched_I0_nonempty=True, forced_switch_path=True, repeatable=True)`。
- 00:33 进度参考：已落盘 4 行，进程健康（CPU ~182%），按每 seed 约 1.5–2.0 分钟估算，预计 **05:15–06:15** 跑完并自动出分析（分析约 1–2 分钟）。
- **00:58 更新（用户告知将定时 06:00 关机）**：已落盘 21 行，前 20 行 `wall=29.4m`（约 1.47 分钟/seed），预计 **早上 05:20–05:35** 完成并自动出报告（距 06:00 关机约 25–40 分钟余量）。若 06:00 已 `STAGE.txt == DONE` 且存在 `PG_HANDOFF_REPORT.md`：直接按 §3.4 收官清单执行并向用户汇报结果（关机前已完整收官）。若 06:00 被关机打断：不要慌，已落盘每行均已 `fsync` 到持久盘，最多损失正在算的最后 1 个种子；开机后按 §1 第 2 条用 `bash run_pg_now.sh` 断点续跑剩余种子即可（续跑前若 `pg_analysis.json` 不存在但行数已满 200，直接运行 `$PY analyze_pg_handoff.py` 也可完成收官分析，或照常跑 `run_pg_now.sh` 会自动跳过全部已完成 seed 直接进分析）。

### 3.2 四臂设计（100 chunks = 400 env steps 不早停，success 全程 OR 锁存，均不加 adm，共享同一 `base_policy`）
1. `baseline`：全程 DSRL 基础策略 `models_base[ps]`。
2. `CBF_t0`：**t=0 全程 CBF actor（同批不早停头对头参照臂）**——补上此前 PT 没有同批不早停 CBF 对照的缺口。
3. `ContactGate`（候选 1）：前段 baseline；`ci>=8` 且最近 2 个已完成 chunk 平均 `f_mean >= 0.8 N` 时在下一 chunk 起点锁存切 CBF（无固定 K 兜底）。
4. `StallGate`（候选 2）：前段 baseline；`ci>=50` 兜底超时，或 `ci>=20` 且最近 3 chunk 平均 `f_mean >= 2.0 N` 且平均 `disp_mm < 0.5 mm/step` 时锁存切 CBF。
- 触发只用物理量（`ci`、落盘 4 位小数的 `f_mean` 与 `disp_mm`），**不用 `is_success` 做触发、无学习分类器、无 w 插值**。切换后不回翻。

### 3.3 预注册主判据（新学术门，不再用旧 G1–G3）
- Fixed-sequence 层级检验（FWER α=0.05，B=10000，Bonf M=2 97.5% CI）：
  - Step1：`Δsucc(候选 − baseline)` 配对 Bonf97.5% CI 下界 >0。
  - Step2：在观测 baseline-easy 子集上，`d_easy_ret(候选 − CBF_t0)` 配对 CI 下界 >0 且 `easy_ret >= 0.94`（`pass_primary_pareto` = 两者同过）。
- 次级参考：FTI 降载 CI 上界 <0、MS_peak 非劣 CI 上界 <+0.5N、hard_rec Wilson、切换率、`unswitched_n`、easy 严格 I=0 保护比例、5 个 `ps` 簇分层表。
- 内置硬断言：未切换行与 baseline 轨迹载荷（排除 `arm` 和 `switched` 键）完全相等；已切换行前 `switch_ci` 个 chunk 与 baseline 完全相等；分析端从 JSONL `chunks` 因果复算 `switch_ci` 必须完全吻合。

### 3.4 跑完后的收官清单（自动分析完成后由你执行）
1. 检查 `STAGE.txt == DONE`、`PIPELINE_EXIT_CODE` 为 `PIPELINE_EXIT=0`、200 行齐全、`PREREG_PG_HANDOFF.md` mtime/sha16 未变、`pg_analysis.json` 7 个强制元字段齐全、I=0 违例 0。
2. 更新 `ledger/build_ledger.py`：新增 PG claim（按实际 `w_key` 选 `confirmatory_pass` 或 `confirmatory_branch_mixed` 或 `confirmatory_fail`，写清允许/禁止口径，严禁夸大）+ `SEED_BLOCKS` 中 `phase_gate_763200` 改为完成态 + 把 `pg_episodes.jsonl`、`pg_analysis.json`、`PG_HANDOFF_REPORT.md` 加入 `manifest_rel`（**只在跑完定稿后加 `pg_episodes.jsonl`**，否则文件增长会导致哈希清单不匹配）。
3. 先改完 `AGENTS.md`（0i 改为已完成）与 `数据更新记录_2026-12-27.md`（追加收官数字），最后运行 `/data/miniconda/envs/dsrl/bin/python ledger/build_ledger.py` 和 `verify_and_tabulate.py`，确认 `hash_bad=0, sealed_hits=0`（`exp1_prereg_before_meta=False` 是历史已隔离勘误 Q8 旧项，不是新问题）。

---

## 4. 已确立的科学事实与论文叙事（明天的你思考时直接用，不要推翻重来）

### 4.1 已完成的实验链（全部预注册、零新增 dev）
- **原 Claude G1–G4 已在论文层面退役**（仅保留 G4：冻结单一共享 DP 底座 `base_policy` sha16 `e4b391aedc33e8a9`，以及预注册诚实纪律、Stage 1b 在线随机 `w` 盲搜永久止损）。论文里绝不写 G1/G2/G3 内部代号。
  - 原因：G3 全程 `MS_peak CI<0` 在数学上 `max(pre, post) >= pre` 且解卡需要主动施力，连纯降载策略也过不了；G1 的 `adm15+0.05` 是不看 CI 的任意点常数（两批同为 +10mm 的 base 自己就波动 `0.668` vs `0.755`，差 8.7pp，约 2SE 抽样噪声）。审稿人只认**配对 CI、对强基线的帕累托支配、跨 seed/跨偏移一致性、一次性盲测**。
- **PT（`progress_timeout_pilot/`，`763000–763199` n=200 不早停，12-26 23:29 收官，`g12_full_pass_g3_fail`）**：base succ 0.755、adm15 0.735；`V1` succ 0.805（+0.05，95%CI [0.005,0.10]）/hard 0.347/easy 0.954，`V4` succ 0.810（+0.055）/hard 0.367/easy 0.954；ΔFTI 与 ΔMS 的 Bonf97.5 CI 上界全 >0。关键事实：K=20 切换前 0/200 局成功，切换率 **200/200（100%）**，实质是“前 20 chunk 预热 + 后 80 chunk 无条件 CBF”。历史裁决永久归档不改。
- **分类器门两轮负结果（`p_fail` 不能预测 CBF 可解性）**：`handoff_feas_pilot`（`p_fail>=0.7` 正向，n=120）hard 0.083 `none_pass`，事后 `p_fail` 与接管成功 Spearman -0.408；`handoff_recgate_pilot`（`p_fail<=0.5/0.6` 反向，n=150）hard 0.146/0.195 `none_pass`，新批 `p_fail` 与恢复相关仅 -0.076。两轮预注册描述对照 `U_CBF`（到 K 未成功全切 CBF）点估计一致向好。
- **GateSearch / 导纳安全降载线（强在 FTI/力率，不涨成功率）**：GS 在 Exp①（+5/+15mm）、Gap3 腕力消融、P15 中多次显著降 FTI/力率且保 easy（0.96–1.0），但 dev hard 恢复仅 0.037。旧 `cbff_system_compare`（+10mm n=250）与 `cbff_p15`（+15mm n=250）**含 `if succeeded: break` 成功早停**，所以 `System-CBF` FTI=28.51（vs base 61.98）是在早停积分时长下算的，**绝不能与不早停 PT 的 FTI 直接比大小**（其 `d_rate = FTI/时长` 的力率下降与 ΔMS 跨0 可参考但仍跨批次非配对）。
- **CBF 权重本身**：`fixed_force_penalty_seed1..5` 是 11 月在 `NutAssemblySquare` 0mm 标称环境用 `CBFRewardWrapper(f_max=400, alpha=0.001)` 微调了 240k DSRL 步（96 万 env 步）得到的。奖励 bug/粗糙点：`cfrc_ext` 是把夹爪 3 刚体分量绝对值相加再取模长，且 400N 阈值远高于评测 `oe_*` 力率（~3.6N）与局峰值（~8.5N）；训练期无导纳滤波器（所以给 CBF 后段强加 adm15 会伤 easy）。
- **CBF 训练真实算力（实测 checkpoint mtime）**：每 **20,000 RL 步 ≈ 2.1 小时**（240k 步单 seed ~26h）。`train_dsrl_cbf.py` 默认新建随机 SAC/DSRL 实例，**无内置暖启动加载**；若做暖启动，必须同时加载 actor 和 critic 权重并用 `collect_rollouts` 预填 replay buffer 后再 `learn`，否则随机 Q 会立刻毁掉预训练 actor。

### 4.2 论文主线定位（导师要顶刊 SOTA，我们自定的护城河）
- 核心科学概念：**Phase-Dependent Steering Conflict（相位依赖的潜策略 steering 冲突）**——同一冻结扩散先验下，标称策略与力正则恢复策略在自由空间对准阶段与接触解卡阶段各有优劣，需要按物理相位/卡阻状态做离散潜专家路由（**不插值 w**、不用在线随机 w 盲搜、不靠失败的 `p_fail` 分类器），并在未触发轨迹上提供严格 `I=0` 零干预保证。
- 若 PG 跑完结果不够强，备选升级方向（须用户批准预算后另写 PREREG、先过 Gemini 预审）：
  1. **1-seed `CBF-v2` 暖启动快筛**：对齐 `oe` 接触力分布分位数设计惩罚/FTI 奖励（先在训练数据上测力分布，不要拍脑袋定阈值），或采用域随机化训练时务必同时训“同扰动单策略基线”以证明双专家路由的必要性（公平性红线：严禁只在测试偏移 +10mm 上微调后吹零样本泛化）。先 1 seed 快筛再扩 5 seed。
  2. **跨偏移/非理想条件非早停矩阵**：`0mm`（证明标称不退化）、`+5mm`/`+15mm`（强卡阻）、必要时反向/正交偏移 + 已有 Gap3 腕力非理想传感模型接入物理门（注意输入信号源一致性）。
  3. **第 2 任务（1 月投稿生死线之一）**：全篇只有 `NutAssemblySquare` 单任务纯仿真容易被审稿人以 insufficient generalization 拒稿。先查本地是否已有第 2 任务预训练底座/离线数据（`NutAssemblyRound` 之前估计从零到 DSRL 要 ~10 天 GPU，且受断点影响，需重新评估性价比），再决定是否投入。
  4. **Sealed `81000–81199`**：留到最终方法（含最终专家权重与门规则）100% 冻结、在全新独立 n≥200 段上达到学术主门后，一次性启封做盲测主表，绝不提前浪费。
  5. **内部验证种子段**：全部用从未使用过的新段（`763400–763599` 之后未分配段，开写 PREREG 前必须全库扫描 `ep_seed` 查重，硬守卫拒绝 dev `79500–79599` 和 sealed `81000–81199`）。

---

## 5. 工具与工程操作手册（少踩坑的实操细节）

### 5.1 Python / GPU / 仿真
- Python 必须用 `/data/miniconda/envs/dsrl/bin/python`（系统 python 缺依赖）。GPU 为单卡 V100-32GB；正式仿真必须 `CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)` + 共享同一 `base_policy` 实例 + 每臂 `EpisodeRNGSync.seed_all_for_episode(env, ps, ep_seed, "v2_dev_eval_v1")`。
- 环境包装：按 PT 骨架 `e = env; while hasattr(e, "env"): e = e.env; sim, rob = e.sim, e.robots[0]`；`fx = EnvForceExtractor(sim)`，力字段 `fx.read()["oe_sum_pegenv"]` 和 `["oe_ms"]`；`NUT_ADR = 9`；EEF 位置 `sim.data.site_xpos[rob.eef_site_id]`。

### 5.2 Gemini CLI（Hydrogen 与 Neon 均已验证可用）
- 包装脚本：`bash /data/coding/tools/bin/gemini`（自动读 `/data/.secrets/gemini_api_key`、设代理 `127.0.0.1:17890`、默认 `-m gemini-4-hydrogen`；Neon 加 `-m gemini-4-neon`）。
- 固定参数：`-p "..." --approval-mode plan --skip-trust -o text`，内层 `timeout 600`；后台 Shell 任务 `run_in_background=true` 且工具参数 `timeout=900`（前台 Bash 上限 300s 不够用）。
- **工作区沙箱教训（非常重要）**：Gemini 只能读**启动时 cwd 所在目录树内**的文件（外部路径报 `Path not in workspace` 被拦截）。因此：
  - 审代码/PREREG 或让它读项目任意文件时：**`cd /data/coding/dsrl` 后启动**（所有项目代码都在其工作区内）。
  - 策略会诊要给它看全库数据但不想让它读别的东西时，在工作目录内写一份内嵌全部实测数字的 Brief MD 给它读（JSONL 和大 JSON 也可能被 ignore 规则拦截）。
- 每次调用记录耗时（`T0=$(date +%s)` … `$((T1-T0))`），结束后必须 `ps -eo pid,cmd | grep gemini.js | grep -v grep` 确认无残留，并向用户报告调用次数与秒数。子任务里它的 `.md` 输出文件若被 shell 提前 `>` 创建为空文件，记得跑完后重跑 `build_ledger.py` 刷新 manifest 哈希。

### 5.3 新代码强制预审纪律（用户铁律 §2.8）
- 所有新写/改过的闭环仿真、训练、批量评测脚本，**正式开跑前必须过 Gemini 氢静态预审**（单测/冒烟 PASS 不豁免）。最佳时点：**PREREG `chmod 444` 冻结之前**（草稿 PREREG + 代码一起审），有 Blocker/Major 修完复核拿到 `PASS_TO_FREEZE` 再冻结、确认正式数据文件不存在后启动。审查留痕保存为 `gemini_preflight_review.md`（及 `recheck.md`）。这条纪律已三次抓到必崩真 bug（本轮 PG 抓到 `traj_payload` 的 `switched=None vs False` 必崩断言），**绝不能省**。
- 本地预审前自查清单：`py_compile`、纯 CPU 单测、analyze `--self-test`（**检查 `--self-test` 末尾有没有 `return`**，本项目刚踩过漏 `return` 跌进正式分支的坑）、模块 import、在 `/tmp` 临时目录用合成假数据**完整执行一遍分析主函数**（验证 MD 报告生成、7 元字段、bootstrap 索引维度，不污染正式目录）、检查文本模式别写 `bytes`。

### 5.4 Shell 与后台启动陷阱
- **禁止 `A && B &`**（会把整条 `&&` 链后台化，导致工具超时和 pid 文件写错目录）。启动常驻后台任务统一写：
  `( nohup bash script.sh > runner.log 2>&1 < /dev/null & echo $! > run.pid )`
- 修改运行中的 shell/python 文件会触发 sha 锁拒跑或行为漂移：任何冻结运行中的脚本一律不碰；新改动另起目录/新文件名并走新 PREREG。
- 数据 append-only：任何 `.jsonl` 只追加不删改（除明确的断点尾部残行截断守卫外）；0 正式数据阶段失败事故的现场产物改名为 `*.smoke_fail_*` 留存并写 Amendment（不覆盖原 PREREG mtime）。
- Git：当前有大量未提交改动（P15、两轮 pilot、PT、PG、ledger、AGENTS、记录等），**未经用户当场明确批准一律不 commit/push**。

---

## 6. 当前种子占用与挂起事项速查
- `79500–79599`：dev，已暴露 9 个仿真结果文件，**封存不再用于新验证**。
- `81000–81199`：sealed，**0 触碰**，留作最终一次性盲测。
- `760500–760619`：Handoff pilot 1（已用完，后续只作分类器阈值训练标签）；`760702–760851`：Recgate pilot 2（已完成）。
- `761000–761599`：Exp① +5/+15mm（PASS）；`761200–761399`：Gap3 腕力（both PASS）；`761600–761849`：CBF 三系统 +10mm（mixed，成功早停）；`762000–762249`：CBF P15（branchC，成功早停）。
- `762400–762649`：`admitgate_ablation` 预留段（PREREG 冻结但 0 数据顺延未跑，优先级低，入口 `run_admitgate_now.sh`）。
- `763000–763199`：PT 4 臂（已完成，`g12_full_pass_g3_fail`）。
- **`763200–763399`：当前在跑 PG 4 臂**（`in_use_prereg_pg_frozen_running`）。
- **`763400–763599`：当前在跑 SG（Sparse Phase-Stall Gate）4 臂**（`in_use_prereg_sg_frozen_running`）。
- 后续新实验可用候选未占用段（写 PREREG 前仍必须脚本复查全库 `ep_seed`）：`763600–763999` 等。

## 7. 读完后自检（你应当能立刻回答出来的 6 个问题）
1. 现在 GPU 上跑的是什么、种子段多少、4 个臂叫什么、主判据是什么？（见 §3）
2. 为什么不能拿 `System-CBF` 的 FTI=28.51 直接对比 PT baseline 的 FTI=37.74？（成功早停 vs 100-chunk 不早停，积分时长口径不同且跨批次未配对）
3. 为什么 PT `V1` 不能直接叫“门控”去投稿？（K=20 前 0 局成功、100% 切换，是定时器不是状态门）
4. 为什么不再去找导师裁决 G3 或进 dev 细节？（导师只要顶刊 SOTA 结果、细节是 Claude 写的，用户 00:05 明确说靠自己、别浪费时间问她）
5. 新写一个评测脚本后，开跑前必须经过哪两道关？（本地单测/自测 + PREREG 冻结前 Gemini 氢静态预审拿到 `PASS_TO_FREEZE`）
6. `git commit` 和碰 `sealed 81000–81199` 什么时候允许？（前者须用户当场明确批准；后者须最终方法 100% 冻结并在独立新段达标后经用户批准一次性启封）

> 若上述 6 个问题你都能不假思索答对，你就已经是昨晚那个 Kimi 了。
