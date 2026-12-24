# checkpoint_recheck.md — Gate 0 checkpoint 文件复核

日期：2026-12-02 ｜ 性质：只读复核（exists / size / ZIP 完整性 / SHA-256 / 可加载性冒烟）

## 1. 复核范围与方法

- 对象：`audit_export_2026-12-02/checkpoint_manifest.csv` 全部 21 条（10 个正式 run 的 96 万共同节点 ft_policy_240000、seed2~5 的 final.zip、seed1 baseline 的 ft_policy_340000、以及 final_policy.zip）。
- 方法：python `os.stat` + `zipfile.testzip()`（不解压大文件）；seed2~5 的 `retained_sha256.txt` 用 `sha256sum -c` 复核；代表性 checkpoint 做 `DSRL.load` 冒烟（仅加载不评估）。
- 结果文件：`gate0_2026-12-02/checkpoint_recheck.csv`、`sha256_recheck.csv`、`final_policy_zip_inspection.json`、`load_smoke.json`。

## 2. 结论

| 项 | 结果 |
|---|---|
| 21 条 manifest 条目 | **全部存在**，ZIP `testzip` 全部 OK，每包 9 个条目（data / policy.pth / 优化器等） |
| seed2~5 的 8 份 retained_sha256.txt | **全部 OK**（`sha256sum -c` 通过） |
| 可加载性冒烟（4 个代表 ckpt） | **全部 OK**：baseline_s1 ft_240000、baseline_s1 ft_340000、ffp_s1 ft_240000、baseline_s5 final.zip，均 ~4s 完成加载（`gate0_2026-12-02/load_smoke.json`） |

**共同 96 万 checkpoint（10 个）齐全且可用，Gate 0 的 pilot/正式重评具备输入条件。**

## 3. final_policy.zip 定性（更正审计结论）

审计执行单（12-02 上午）曾以 `stat` 报告 final_policy.zip 为 123 字节、判定"疑似保存不完整、0.865 不可复现"。Gate 0 复核**更正**：

- `stat` 的 st_size=123 是**存储层元数据怪癖**（/data 为 PVC 上的 xfs；同一时刻 `wc -c` 实测 455,785,483 字节）；
- 实测内容与 hash：
  - `wc -c` = 455,785,483 字节；
  - `md5sum` / `sha256sum` 与 `logs/robomimic-dsrl/.../2026-11-17_21-11-19_1/checkpoint/ft_policy_340000_steps.zip` **逐字节一致**（sha256 = `6fe658ed...`）；
  - zipfile 列出完整 9 个条目（policy.pth 170MB 等），`testzip` OK。

**结论：final_policy.zip 是 seed1 baseline 末端 checkpoint（num_timesteps=340000，即 136 万底层步）的完整字节副本，可正常使用；safety_compare_200ep.json 中 baseline 0.865 的 checkpoint 来源可复现。** 审计报告中"123B 异常/不可复现"的表述作废，其余审计结论不受影响。

附带说明：该副本步数为 340000（136万），与训练日志终点 350000（140万）相差最后 10000 num_timesteps（终点段无 checkpoint 保存）。safety_compare 的 baseline 侧实际是 136万点模型，cbf 侧是 96万点模型，**两臂预算不一致**——此点在原审计 §7.3 已标注，Gate 0 正式重评应使用共同 96 万节点的 ft_policy_240000 系列统一口径。

## 4. 对 Gate 0 后续的建议输入

| 用途 | checkpoint |
|---|---|
| 共同 96 万配对重评（10 个） | 各 run `checkpoint/ft_policy_240000_steps.zip`（baseline s1 在同 run 目录；ffp s1 在 2026-11-20_14-02-47_1） |
| （可选）末端模型参考 | seed2~5 final.zip ×8；seed1 baseline ft_policy_340000（= final_policy.zip 同源） |
