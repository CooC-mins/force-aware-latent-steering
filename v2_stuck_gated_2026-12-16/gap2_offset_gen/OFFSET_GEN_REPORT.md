# Gap 2 偏移泛化正式报告（冻结 GateSearch 安全分流 + FTI 降载模块在 +5mm / +15mm 下 IUT 主门通过）

> 报告生成：2026-12-25 18:31:10（脚本从 `offset_gen_analysis.json` 直接读数生成，不手工抄数）。

## 0. 七个强制元字段与审计核验
- `study_type`：`pre-registered B-plan safety triage + FTI reduction cross-offset generalization (NOT a G1/G2 recovery prototype gate)`（预注册安全门控模块泛化确证实验，非 G1/G2 冲线门）
- `seed_segment`：OFF_P5 `761000–761199`（+5mm，`offset_dx=0.005`）、OFF_P15 `761400–761599`（+15mm，`offset_dx=0.015`），各 200 局、`ps=1..5` 各 40 局；启动前全库 `ep_seed` 查重 0 占用；硬守卫通过。
- `dev_exposure_count`：**0 次新 dev 仿真**（`79500–79599` 完全未触碰）；sealed `81000–81199` 未触碰（`81000-81199 UNTOUCHED`）。
- `determinism_mode`：`same_proc_cublas_locked`（同进程逐对先 baseline 后 GS，`CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)`）。
- `code_and_ckpt_sha256_16`：`run=f77b8f7db3aee59a`，`core=ab0ce24b43c15566`，`analyze=6f3903859274714e`，`clf=01adb296e47f5134`，`feat=904b17d1d4596a40`；底座为 5 个冻结 `ft_policy_240000_steps.zip`（ps=1..5，路径见 `eval_offset_gen.py` CKPTS）。
- `metric_scope`：主门为两档各自 `easy_ret>=0.92` & 配对 `d_fti` Bonferroni 97.5% CI 上界<0 & 配对单位时间力率 `d_rate`（`oe_fti/duration`）Bonferroni 97.5% CI 上界<0；两档 IUT 全过才判 `iut_pass_triage_safety`。附 post-K 公共窗 FTI 与 post-K/全程 `oe_ms` 峰值 CI；`B=10000, boot_seed=20261223`。
- `falsification_rule`（预注册第 4 节原文）：若任一档主门不过则 `iut_pass_triage_safety=False`，如实报告失败档与失败门并分析 `p_fail` 分布漂移，不在同段改参重测。**本次实测 `iut_pass_triage_safety=True`（未触发证伪分支）**。
- **协议自检（全部满分通过）**：
  - 两档 `max_preK_z_diff` 均严格 = **0.0** / **0.0**；
  - 未标记局逐位恒等违例数：两档均 = **0 / 0**，未标记 `max|ΔFTI|` = **0.0 / 0.0**（真正做到了未标记 `I=0` 逐位零差异！）。
- **预注册时间戳诚实披露（见 ledger Q8）**：原始 PREREG 冻结 mtime `2026-12-25 17:08:03.957404792 +0800`，正式 meta 时间 `2026-12-25 17:08:12`（原始冻结确实先于正式数据）；开跑后因纯文本时钟字符串更正刷新了 PREREG 文件 mtime（参数/门/四个代码 sha256 均未改动，`verify_and_tabulate.py` 复核一致）。

## 1. 正式主结果（两档各 n=200，配对 Bonferroni 97.5% CI，α=0.05/2）

| 偏移档 | baseline succ | GS succ（描述） | easy 保留（门≥0.92） | 标记 hard 召回 | 误伤 easy FPR | 配对 ΔFTI [Bonf97.5 CI] | 力率差 N [Bonf97.5 CI] | 主门 `pass_triage_safety` |
|---|---|---|---|---|---|---|---|---|
| `OFF_P5` (+5mm) | 0.775 | 0.785 | **1.0000** | 0.5333 (24/45) | 0.0258 (4/155) | -7.975 [-15.310, -1.689] | -0.380 [-0.747, -0.064] | **True** |
| `OFF_P15` (+15mm) | 0.695 | 0.685 | **0.9640** | 0.5410 (33/61) | 0.0432 (6/139) | -10.595 [-21.670, -1.432] | -0.547 [-1.073, -0.105] | **True** |

- **总判据 `iut_pass_triage_safety` = `True`**（预注册通过线：两档同时过 easy、FTI、力率三项门）。
- **附加峰值门 `iut_secondary_pass_with_postK_ms` = `False`**（如实披露）：post-K `oe_ms` 峰值差未显著为负——OFF_P5 点差 `0.0352`，Bonf97.5 CI `[-0.3317, 0.4161]`；OFF_P15 点差 `0.0042`，CI `[-0.7540, 0.6357]`（均跨 0）。这说明**模块的明确增益在“力积分/单位时间力负荷降载 + easy 保护”，而不是降低瞬时最大接触力峰值**；论文中不得把力安全表述为“峰值力下降”，应表述为“力负荷/力时间积分下降，瞬时峰值力无显著变化”。
- post-K 公共观察窗口 `ΔFTI` 同样显著为负（OFF_P5 `-7.87` `[-15.21, -1.58]`，OFF_P15 `-9.93` `[-19.65, -1.65]`），与单位力率结果互证“非早成功减时”的稳健降载。
- 总体成功率描述（不作主门）：OFF_P5 `0.775 → 0.785`（+1pp）、OFF_P15 `0.695 → 0.685`（-1pp）——再次印证**该门控模块定位是“力负荷降载哨兵”而非涨成功率神器**，与 Stage 1b 止损后收窄的 B 计划叙事完全一致。
- 数据文件：`offset_gen_episodes.jsonl`（400 行，每行含两臂完整 chunk 与未舍入 preK `z` 轨迹），完整 sha256 已登记 `ledger/SHA256_MANIFEST.json` 与下表。

`offset_gen_episodes.jsonl` sha256（64位完整）：`9db623ca41bc53f1f23d6999e86ef99313f1cea4aa3a6482f50f8cbd21daabd4`
