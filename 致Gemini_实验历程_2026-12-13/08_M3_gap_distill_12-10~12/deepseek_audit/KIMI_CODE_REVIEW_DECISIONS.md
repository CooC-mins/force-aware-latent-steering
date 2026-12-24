# DeepSeek 对 Kimi Code 的代码/结果审查与决策建议

- 审查者：DeepSeek
- 日期：2026-12-12
- 对象：M3 W1/W2 的源码（run_w2a_online.py / build_w2b_dataset.py / train_w2b_distill.py / eval_w2b_distill.py / analyze_w2a.py / analyze_w2b.py / analyze_m3_w1.py / run_m3_w1_one.sh / m2_chunk_env.py / rng_sync.py）与结果文件（w2b_gate_report.json / w2a_gap_metrics.json / distill_train_log.json / m3_manifest.json / 各 run_header_1.json / train_summary_*.json / PREREGISTRATION.md）。
- 约束：本机无可用 Python 执行、无法逐行读 episodes_*.jsonl（超大单行）。本审查为**代码级 + 结果 JSON 层**，不含 jsonl 逐行核对（已单列待办）。未改动任何文件。

---

## 一、总结论

**核心算法路径经逐行核对，无功能性 bug。** RNG 派生、obs23 构造口径、w0* 重建、g1/g2 门判定整数化——这几处最易错的环节均自洽。Kimi 在 Amendment #4/#5 自报的两处 bug（init_state_hash 口径、运算符优先级、g1 浮点伪 FAIL）已修复且我复核一致。

**但存在 3 类需要 Kimi 处理的真实问题**：1 个记录缺陷、2 个统计有效性缺陷。另有 jsonl 逐行审计仍需在可执行环境补做。

---

## 二、已核对无误（无需改动，供决策存档）

1. **RNG 派生一致性**：`EpisodeRNGSync.derive_seed(ps,es,salt)` = `sha256("salt:ps:es")[:4]`。`build_w2b_dataset.py` 用 salt=`m1c_oracle_v1:10mm:2.0:t{tidx}`，`analyze_w2a.py` 用 `SALT_BASE:t{tidx}`+`:ps:es`，二者展开**逐字节一致** → w0* 重建同源。✅
2. **obs23 口径**：build_w2b 与 eval_w2b_distill 均为 `reset(seed=es)→qpos[9]+=0.01→sim.forward()→step(zeros(7))[0]`，与 `M2ChunkEnv.reset` 一致。init 状态由 `reset(seed=es)` 唯一决定（robomimic reset 确定性），故 build 用 oracle salt、eval 用 phase0 salt **不改变 obs23**。✅（注：此点 Kimi 未在文档显式论证，建议补一句到 Am#2/最终报告）
3. **门判定逻辑**（analyze_w2b.py）：g1 `nD-nS>=5`、g2 `nD>=nB-10`、g3 `Δpeak<=0.5 and Δfti<=5`、g4 coverage==SEEDS。n=100 时与预注册 `succ Δ>=0.05 / >=-0.10` **精确等价**，整数化正确。✅
4. **W2b 终判自洽**：g1 PASS(22-17=5)、g2 FAIL(22<61)、g3 PASS、g4 PASS → verdict=fail，与 report 一致。✅

---

## 三、发现的问题（需 Kimi 决策/处理）

### 问题 1【记录缺陷，建议修】eval run_header provenance 不完整
- **现象**：`w1/eval_s{7202,7303,7404}/run_header_1.json` 只有一份，`arms:["baseline"]`、`ckpts` 仅含底座 DP（ft_policy_240000），**未记录 steer_comply / blind_steer 两训练臂各自的 .pt 路径与 sha256**。原因：`run_m3_w1_one.sh` 六臂并行、每臂都写 `run_header_1.json`，最后一个（baseline）覆盖了其余。
- **影响**：不影响数值正确性（ep_seed 由 `--eval-seeds` 参数决定），但**六臂评估的可追溯 provenance 缺失**——无法仅凭 eval 目录确认某臂用的是哪个 ckpt。与预注册 Am#3「可审计」精神不符。
- **决策建议**：Kimi 在 GPU 主机补一个只读校验脚本，输出每个 eval_s*/episodes_*.jsonl 对应 ckpt 的 sha256，并核对等于 m3_manifest 中该 run 的 ckpt_final 哈希；或直接在正式报告里附「臂→ckpt sha256」映射表。**不改动既有数据。**

### 问题 2【统计有效性，必须在报告限定】蒸馏 ps1 模型 n=19 / val n=4 近乎记忆
- **现象**：`distill_train_log.json` 显示 ps1 子集 n_pairs=19（train 15 / val 4），best_loss=0.151；all141 n=118（94/24），best_loss=0.147。早停依据仅 4 个验证样本，且训练样本极少。
- **影响**：distilled_ps1 本质是对 15 个 (obs23→w0*) 的记忆拟合，**泛化意义弱**；其 W2b 结果（succ 0.220≈oracle 单 try 0.2247）作为「蒸馏无增益」证据成立，但**不能**用它论证「蒸馏方法本身不行」——样本量根本不足以训练可泛化映射。这是二审人最可能攻击的点。
- **决策建议**：在 M3 最终报告明确：①ps1 蒸馏为小样本可行性验证，非可泛化模型；②W2b=fail 的机制解释是「chunk-0 方向无信号 + gap 为序列级现象」（与 W2a M3 中位 cos=-0.045 互证），**不归因于蒸馏容量/训练不足**。措辞防过度归纳。

### 问题 3【协议/一致性，建议补证】W2a 的 M2 指标口径需一句话钉死
- **现象**：`w2a_gap_metrics.json` 的 M2 `online_w0_norm` mean=6.42（范围 5.78–7.51），但 `analyze_w2a.py` 取的是 `online[s]["w_chunks"][0]` 的范数；而 online 记录的 `w_chunks` 来自 `M2ChunkEnv.ep_log["chunks"][*]["w"]`，那是 **31D steer_comply 动作 w（已×2.0 clip）**，范数本应 ≤ 2√28≈10.58，实测 6.42 合理。**但**它与 Oracle 的 w0（≡2.0）**量纲不可比**——M3 的 cosine 比较用的是方向，范数不参与，OK；然而 M2 指标若被读者当成「在线 w 幅度≈6.4 vs oracle 2.0」会误读为「在线更激进」。
- **决策建议**：报告 M2 时注明「在线 w 为每维×2.0 clip 后的 28D 向量，其 L2 范数上界 2√28；Oracle w 是逐 chunk 单位方向×2.0（4×7 拼接，‖w‖=2.0）——两者范数口径不同，M3 仅比较方向 cosine。」避免量纲误读。

### 问题 4【待补做，环境受限】episodes_*.jsonl 逐行完整性审计未做
- **现象**：本机 `read_file` 对 episodes_*.jsonl（含长轨迹单行）返回空/超 token，无法逐行核 ep_seed 集合、去重、六臂配对对齐、success/oe_fti/oe_ms_peak 字段与 NaN/inf。
- **决策建议**：Kimi 在 GPU 主机跑只读脚本（复用 analyze_m3_w1.py 的 load() + assert coverage 已覆盖大半，再补六臂集合交集相等、字段存在性、isfinite 检查）。范围：7101(M2 eval) / 7202 / 7303 / 7404 六臂 + w2 四臂。**不要审计 7505（训练中）。**

---

## 四、给 Kimi 的执行清单（按优先级）

1.【高】问题 2：在 M3 最终报告写入蒸馏小样本限制 + fail 的正确归因（防过度归纳）。纯文字，无风险。
2.【高】问题 4：GPU 主机跑 jsonl 逐行完整性审计脚本，产出检查矩阵（✅/❌ + 异常明细）。
3.【中】问题 1：补「臂→ckpt sha256」映射，核对等于 m3_manifest。只读不改数据。
4.【中】问题 3：在 W2a 结果表述处补量纲口径说明。
5.【低】任务一预演（analyze_m3_w1.py n=4 沙盒）：本机无法执行，需 Kimi 在 7505 完成后按执行书 §2 跑 n=5 正式版时一并验证 coverage assert。

---

## 五、一句话给审核方

Kimi 的 M3 W1/W2 代码在算法正确性上没有我发现的功能性错误；真正的风险不在 bug，而在**蒸馏 n=19 的统计解释**与**eval provenance 记录不全**两点。据此，W2b=fail 的结论是可信的、且应保留为负结果；建议按上表 1–4 项补强后即可定稿，无需重跑任何训练。
