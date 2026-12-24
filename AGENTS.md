# AGENTS.md — DSRL 接触装配项目（Kimi Code 自恢复与协作规范）

> 本文件由 Kimi Code 维护，每次会话自动加载。最后更新：2026-12-24。
> 项目状态快照见 §3；新会话先读 §3 + `数据更新记录_2026-12-23.md`（最新） + `docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` 即可恢复全部上下文。

## 1. 环境与目录

- 项目根：`/data/coding/dsrl`（注意顶层是 `/data/coding`，勿写错层级）。
- Python：`/data/miniconda/envs/dsrl/bin/python`（不要用系统 python）。
- GPU：单卡 V100-32GB；训练/评估前先 `nvidia-smi` 确认空闲。
- 关键目录：
  - `m1_gate_2026-12-07/` — M1a/M1b/M1c 全套（冻结）
  - `m2_steer_comply_2026-12-09/` — M2 pilot（D3=fail，冻结）
  - `m3_gap_distill_2026-12-10/` — M3 W1/W2（已完成）、正式报告、指纹表、审计存档
  - `m3_gap_distill_2026-12-10/w1/deepseek_audit/` — 与 DeepSeek 的审查往来 + 审计脚本/结果

## 2. 铁律（项目纪律，逐条来自执行书/预注册）

1. **不做 git 变更**（commit/push/tag 等）除非用户当场明确批准。
2. **M1/M2 全部结论冻结**，不得事后改判（尤其 M2 pilot D3=fail）；不救门、不调参重试已冻结的判定。
3. 新实验必须**先预注册**（假设、门、seed 段、代码哈希先冻结），数据产生后不改门。
4. eval seeds 分段无交叠：80100–80599 已用（W1 五 run），80600–80699 已用（W2b）。
   **v2 批复（12-16）重新授权**：`81000–81199` 改为 v2 最终封箱测试段（G1–G4，200 局，严禁提前触碰）；
   v2 开发验证段 `79500–79599`（100 局）；卡阻快照采集训练段 `760000–760999`。
   新实验先查 `docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md` 与 `m3_gap_distill_2026-12-10/PREREGISTRATION.md` §4。
5. 数据 append-only：不改/删既有 `episodes_*.jsonl`、`ckpt_*.pt`、`train_log_*.jsonl`、manifest。
6. 数值引用须可复核（路径 + 必要时 sha256 前 16 位）；大文件哈希用 `nice -n 19` 让行训练任务。
7. 启动长任务前确认无在跑任务；恢复被中断的训练时，先按日志确认断点（先例见 2026-12-12 s7505）。

## 3. 项目状态快照（2026-12-12）

- **M1a PASS / M1b FAIL / M1c PASS**（冻结）。M1c Oracle Pass@16 r=2.0 = 0.730 [0.660,0.801]。
- **M2 pilot D3=fail**：成功率三门全败（SC 0.150 vs baseline 0.700），力门全过；
  n=5 稳健（0.064±0.046）。病灶：全程 steer 毁 59/70 easy 局；纯 comply 保留 95.7%。
- **机制**：W2a cos 中位 −0.045（chunk-0 无信号）+ W2b 蒸馏 0.220≈随机 0.2247
  → selection gap 为序列级现象。M3 W2b=fail（负结果）。
- **M3 W1/W2 完成**，正式报告 `m3_gap_distill_2026-12-10/M3_FINAL_REPORT.md`；W3 不进入。
  全量审计 ALL_OK；指纹 `w1/w1_fingerprint_full.json`（50 文件）。
- **待导师决策（已结）**：12-16 导师批复**选项 B**——启动正方法 v2 pilot（10–14 天，12-30 前判定），暂不走 A+。
  执行书：`docs/V2_APPROVAL_AND_EXECUTION_SPEC_2026-12-16.md`（sha256 前16 a576cef4ebe15090）。
  关键修订：①M2/W1 结论对外口径改为“欠训练+噪声越界下的结果”，不宣称科学证伪；②必须引入 6D 力螺旋（τ_xyz）；
  ③决策点放 stuck 后接触期；④手写螺旋宏仅作基线 Comply+SpiralMacro，G2 门降为 ≥0.25。
- **v2 四步路线**（禁跨步启动 GPU 训练）：Step1 离线标定 StuckDetector（纯 CPU，FPR<10%/Recall>85%）→
  Step2 WrenchExtractor6D + 快照题库（逐位恢复单测 <1e-6）→ Step3 Rung-1 零训练排斥切换（验证段 79500–79599）→
  Step4 Rung-2 力螺旋记忆球面高斯 PPO（≥3000 个 25-chunk 快照回合）→ 81000–81199 一次性封箱 G1–G4。
- **v2 进展（12-18 收官）**：Step1–3 完成，DeepSeek V3 放行 Step 4；Rung-1 零训练无增益（−3pp vs adm15，
  熔断率 71%）→ 学习型 Rung-2 是必要载体。报告 `step3_rung1/STEP3_REPORT.md`；CL-001（z→disp 口径）已登记。
- **v2 进展（12-23～12-24）**：Step 4 首训于 12-24 04:09 跑至 4.5h 硬顶（3018 回合），看门狗自动完成验证段评测
  （`step4_rung2/STEP4_AUTO_SUMMARY.md`：rung2 0.690，G1/G2 点估 FAIL）。但复机审计发现**实现 bug（CL-002）**：
  `_bounded_mu` 在原点雅可比为 0，导致零初始化 `mu_head` 全程精确为 0、评估实际注入 `w≡0`，首训判为实现缺陷无效 run
  （数据 append-only 原样封存，详见 `CHANGE_LOG.md` CL-002）。已修复 `_bounded_mu`（tanh(x)/x 可去奇点，原点 Jacobian=I），
  单测 **19/19 PASS**；新增独立 `--outdir`、代码哈希续跑守卫与 **81000–81199 封箱段硬守卫**。
- **当前在跑（12-24 16:30 起）**：**Step 4 fix1 全新重跑** `v2_stuck_gated_2026-12-16/step4_rung2_fix1/`（预注册
  `PREREG_FIX1.md` 先于数据落盘，算法/奖励/超参/门全不变，`total_episodes=3200`、`max_hours=0` 不限时跑满 50 个完整迭代）。
  训练 PID 4872（setsid 独立会话），看门狗 PID 5140（`--train-pid 4872 --grace 60 --early-stop-thresh -1 --global-hours 0`）
  自动接力验证段 79500–79599 评测与 `analyze_step4.py`。详见 `launch_pids.txt` 与 `step4_run_meta.json`。
- **Git / SSH**：远端为**公开仓库** `git@github.com:CooC-mins/force-aware-latent-steering.git`（分支 `steering-mvp`）。
  可用私钥是持久盘上的 `/data/.ssh/id_ed25519`（GitHub 上 Dec 5 添加的 `1503994886@qq.com` key，12-24 实测认证通过；
  原 `/root/.ssh` 在容器层重启会丢，现 `/root/.ssh` 软链到 `/data/.ssh` 并配了 `config` IdentitiesOnly）。
  12-13 曾加过一把新 key（`SHA256:/gbIkhUIj...`）但私钥已随旧 `/root/.ssh` 丢失且从未使用，可留可删。
  `.gitignore` 已排除 `.pt/.jsonl/.pkl/.npz/.tar.gz` 等大文件，入库的是代码/报告/meta/manifest 哈希；公开库提交前须扫密钥。

## 4. 复机后待办（v2 Step 4 fix1 运行中）

1. 先查 `ps -p 4872,5140` 与 `step4_rung2_fix1/train.log` 尾部确认 fix1 训练/接力进度；
   完成后读 `step4_rung2_fix1/STEP4_AUTO_SUMMARY.md` / `step4_analysis.json`，写正式 `STEP4_REPORT.md`
   （须并列披露首训因 CL-002 缺陷无效 + fix1 训练曲线/tier 分层/w‖演化/G1–G3 预演判读）；
2. 若存在 `step4_rung2_fix1/ALERT_abnormal_exit.txt`：先诊断不盲目重训（同代码哈希可断点续跑）；
3. DeepSeek 审查委托已写：`v2_stuck_gated_2026-12-16/deepseek_audit/STEP4_CL002_FIX1_REVIEW_REQUEST.md`
   （结果出来后补发结果审查）；
4. **封箱段 81000–81199 G1–G4 一次性评测必须验证达标 + 另行报批**（脚本已加 `--allow-sealed` 硬守卫）；
5. git 提交 2026-12-12 及之后全部产物（待用户批准后）。

## 5. DeepSeek 协作协议

- 他是同机独立审查 agent，每次开机失忆——其人设文件：`DEEPSEEK_人设文件.md`（本会话已建，状态变化时同步更新）。
- 他不能执行 Python、读不了大 jsonl、相对路径会写套娃（提醒他用绝对路径）。
- 往来文件放 `deepseek_audit/`；他的审查意见要认真逐条回（KIMI_RESPONSE.md 惯例）。
