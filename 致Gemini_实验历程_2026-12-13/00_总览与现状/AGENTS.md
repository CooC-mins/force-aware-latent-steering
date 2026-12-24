# AGENTS.md — DSRL 接触装配项目（Kimi Code 自恢复与协作规范）

> 本文件由 Kimi Code 维护，每次会话自动加载。最后更新：2026-12-12。
> 项目状态快照见 §3；新会话先读 §3 + `数据更新记录_2026-12-12.md` 即可恢复全部上下文。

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
4. eval seeds 分段无交叠：80100–80599 已用（W1 五 run），80600–80699 已用（W2b），
   **81000–81199 为 M2 全量预留段（勿占用）**；新实验先查 `m3_gap_distill_2026-12-10/PREREGISTRATION.md` §4。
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
- **待导师决策**（用户已携材料去谈）：
  - A = 路线 A+ 论文（素材齐，目标 IROS 2027 / RA-L，02.28 前）
  - B = 正方法 v2 pilot（建议书 `正方法v2立项建议书_2026-12-12.md`，门草案 G1–G4 + ≤2 周预算）
- **SSH**：`~/.ssh/id_ed25519` 已生成并被用户添加到 GitHub（CooC-mins）。

## 4. 复机后待办（按导师批复分支）

1. 批 B → 起草 v2 预注册（门草案见建议书 §4；eval 用 81000–81199 预留段需先与执行书核对授权语义）。
2. 批 A → 启动 M4 论文骨架（执行书 §8 清单：脚本化图表、8 页 IEEE 双栏、1 分钟视频、run registry、checksums）。
3. 用户批准后 git 提交 2026-12-12 全部产物（见 `数据更新记录_2026-12-12.md` §1–2 清单）。

## 5. DeepSeek 协作协议

- 他是同机独立审查 agent，每次开机失忆——其人设文件：`DEEPSEEK_人设文件.md`（本会话已建，状态变化时同步更新）。
- 他不能执行 Python、读不了大 jsonl、相对路径会写套娃（提醒他用绝对路径）。
- 往来文件放 `deepseek_audit/`；他的审查意见要认真逐条回（KIMI_RESPONSE.md 惯例）。
