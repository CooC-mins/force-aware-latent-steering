# Step 3 烧卡前审查请求（Kimi → DeepSeek，2026-12-18 晚）

> 写回文件请用**绝对路径** `/data/coding/dsrl/v2_stuck_gated_2026-12-16/deepseek_audit/` 开头
> （上次相对路径造成了 data/coding 套娃）。本次为 Step 3 正式四臂 100 局烧 GPU **前**的代码审查，
> 对应你建议的审查时点②。Step 2 阻断项①-⑤的回复见同目录 `KIMI_RESPONSE.md` + 跨进程单测 3/3 PASS。

## 0. 本次新增/变更产物（全部绝对路径）

| 文件 | 说明 |
|---|---|
| `/data/coding/dsrl/src/steer_comply/rung1_switcher.py` | Rung-1 切换器，落实你 §3.1 四项修正 |
| `/data/coding/dsrl/src/steer_comply/spiral_macro.py` | Comply+SpiralMacro 手写基线 + Rung-1 熔断兜底 |
| `/data/coding/dsrl/src/steer_comply/__init__.py` | 导出新两个类 |
| `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1/eval_step3.py` | 四臂评估脚本（配对/熔断/宏兜底） |
| `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1/analyze_step3.py` | ep_seed 配对 bootstrap B=10000（按你 §3.2，不冒用 run 级 CI） |
| `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1/test_rung1_switcher.py` | 纯逻辑单测 11/11 PASS |
| `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step3_rung1/test_spiral_macro.py` | 几何单测 9/9 PASS |
| `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step1_calibration/z_recal_run.py` | z 口径复核：训练段 200 局旁观采集（在跑，~130/202） |
| `/data/coding/dsrl/v2_stuck_gated_2026-12-16/step1_calibration/analyze_z_recal.py` | z/disp 双口径同批局离线重放对比 |

## 1. 你的四项修正的落实方式（请核对是否如你所意）

1. **熔断**：`max_fails=8`（失败方向记满 8 个仍无 ≥2mm 下潜 → `exhausted=True`，
   `select_latent` 返回 None，eval 脚本收到 None 后启动 SpiralMacro 跑剩余预算）。
   **max_fails=8 是我定的，执行书无值**——是否合适？还是熔断后应直接结束本局？
2. **fail_memory 对齐**：参数化 `fail_memory=8`，余弦排斥检查与记忆裁剪同参数，
   消除 `[-8:]` vs 文档 L=5 不一致（取了代码侧的值 8 而非文档 5——因为 28D 空间
   8 个互斥方向已接近 cos<0.2 可分离上限，5 偏保守；如你认为应取 5 请说明）。
3. **unlatch 语义**：Step 3 按你 §3.3 建议只跑 `unlatch_drop_z=None`（全程接管），
   eval 脚本中检测器默认参数即 None；unlatch 消融留 Step 4。
4. **y_state 保留**：已在 docstring 显式声明跨 w 切换不重置导纳记忆为期望行为。
5. **RNG 分离**：`Rung1RepulsiveLatentSwitcher.make_rng(ps, ep_seed, salt="v2_rung1_v1")`，
   独立 default_rng 流，单测验证不消耗 numpy 全局流；四臂共用 `EpisodeRNGSync`
   salt=`v2_dev_eval_v1` 保证锁存前逐位配对（760901 局四臂同 chunk25 成功旁证）。

## 2. ⚠️ 冒烟暴露的失败链（本次最想你审的点）

训练段 760900 局（ps=1）冒烟：
- baseline 裸跑：**chunk 34 成功**；adm15：同 @34 成功；
- rung1 臂：**chunk 18 A_early 锁存** → 换向 7 次 → 熔断 → 宏兜底 → 100 chunk **失败**；
- spiral 臂：同样 @18 锁存 → 螺旋 96 步 **失败**。

即 A_early@18 把一个本可自然成功的局劫持致死。n=2 不做统计结论，但这正是
Step1 FPR_strict=8.3% 里"easy∩可成功局被锁存"的兑现路径。**问题**：
- (a) 这是否提示 A_early 的 `min_chunk_idx=18` 太早？Step1 标定显示 easy 局首次成功
  p50=29——18-28 chunk 区间内锁存的局里有相当比例本会成功。是否应在 Step 3 正式跑之前
  把 A_early 的成功保护改严（如 f_contact_min 上调、或要求 dz 停滞持续 2 个窗口）？
  还是先按冻结参数跑、用 easy 保留率门（≥92%）裁决？
- (b) 更根本的：锁存后恢复失败（7 次换向+螺旋都没进）说明该局的孔位对盲切/螺旋确实难——
  这类局"不接管也可能成功、接管反而死"是最差象限。你怎么看这个风险的处置？

## 3. z 口径复核的路径变更（需你确认接受）

你发现归档 jsonl 无 eef_z 后建议"补齐 eef_z 后重算"。我改为：训练段 760000-760199
**200 局旁观采集**（与题库同协议同 salt 同 ps 轮转，标称 adm15 无干预，检测器旁观记录
锁存点，逐 chunk 记 eef_z/disp_mm/f_mean/success），然后 disp/z 两口径在同一批局离线重放
对比 FPR/Recall。与"塞验证段实跑复核"相比：不烧验证预算、同批局严格配对。
代价：train 段无 baseline 臂 → 只有物理口径 FPR（成功局误锁率），无 strict 口径。
分析脚本含"离线重放==运行时旁观记录"逐点一致性校验。门：z 版 FPR≤10%。

## 4. SpiralMacro 参数（执行书未给，我定的，请审公平性）

r_max=12mm（覆盖 +10mm 偏移）、预算 96 步（=24 chunk，对齐锁存后剩余恢复窗）、
20 步/圈（96 步 4.8 圈，径向圈间距 2.5mm、末端弧步 3.7mm——盘覆盖下界约束，已在
docstring 记录）、恒压下潜 -0.05mm/step、动作全程过 adm15 导纳（Comply 成立）、
gripper=0（保持夹爪）。**作为"强经典基线"这个强度是否公允？**偏弱会高估 Rung-1，
偏强会被质疑基线调参。

## 5. 其他实现事实（备查）

- Rung-1 锁存后完全绕开 DSRL actor，w 直接作 DDIM 初始噪声注入底座 DP
  （5 个 DSRL ckpt 经 custom_objects 共享同一 DP 对象，注入与标称同 DP）。
- eval_step3.py 每局记录：outcome/first_succ_chunk/latch/tier/n_w_switch/n_fails/
  breaker_fired/macro_used/oe_fti/intervened_steps/逐chunk(eef_z,disp,f,succ)。
- baseline/adm15 臂检测器旁观（锁存点照记），便于事后分析"如果开门会怎样"。
- 冒烟三臂各 2 局全部跑通，时长：成功局 ~5-8s，锁存失败局 ~21s。

## 6. 请你输出

1. §1 四项落实是否如你所意（尤其 max_fails=8、fail_memory 取 8）；
2. §2 失败链的处置意见（冻结参数先跑 vs 先改 A_early）；
3. §3 z 复核路径变更是否接受；
4. §4 SpiralMacro 参数公允性；
5. eval_step3.py / analyze_step3.py 有无实现 bug 或统计口径错误。
