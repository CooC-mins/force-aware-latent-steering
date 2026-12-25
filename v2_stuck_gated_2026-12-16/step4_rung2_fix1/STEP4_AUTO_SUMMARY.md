# Step 4 自动摘要（看门狗生成，2026-12-24 19:25）

```
per-arm n: {baseline:100, adm15:100, rung1:100, spiral:100, rung2:100}; paired common: 100

== 成功率 ==
  baseline : 73/100 = 0.730
  adm15    : 72/100 = 0.720
  rung1    : 69/100 = 0.690
  spiral   : 65/100 = 0.650
  rung2    : 69/100 = 0.690

== 配对 Δsucc（rung2 减各臂） ==
  rung2 - adm15    : -0.030  [-0.070, +0.000]
  rung2 - baseline : -0.040  [-0.090, +0.000]
  rung2 - rung1    : +0.000  [+0.000, +0.000]
  rung2 - spiral   : +0.040  [+0.010, +0.080]

== easy(73) / hard(27) ==
  easy 保留率 adm15    : 0.959 [0.886,0.986]  门(CI下界>=0.92): INDETERMINATE
  easy 保留率 rung1    : 0.932 [0.849,0.970]  门(CI下界>=0.92): INDETERMINATE
  easy 保留率 spiral   : 0.890 [0.798,0.943]  门(CI下界>=0.92): INDETERMINATE
  easy 保留率 rung2    : 0.932 [0.849,0.970]  门(CI下界>=0.92): INDETERMINATE
  hard 恢复率 baseline : 0.000
  hard 恢复率 adm15    : 0.074
  hard 恢复率 rung1    : 0.037
  hard 恢复率 spiral   : 0.000
  hard 恢复率 rung2    : 0.037
  hard: rung2 - adm15 = -0.037 [-0.111, +0.000]

== 门预演（正式裁决留封箱段） ==
  G1: succ(rung2)=0.690 vs max(base+0.02, adm+0.05)=0.770 -> FAIL (点估计)
  G2: hard 恢复 0.037 >= 0.25 -> FAIL (点估计)

== 安全（G3 预演，rung2 vs baseline 配对 CI） ==
  Δoe_fti(rung2-baseline) = -3.124 [-19.840, +12.479]  (G3 要求 CI 上限<0)
  baseline 臂缺 oe_ms_peak 字段（step3 未记录）——封箱评估需补采集

== rung2 机制 ==
  锁存 36 tiers={'B_timeout_contact': 20, 'C_catchall': 7, 'A_early': 9} 锁存后成功 5
  恢复速度中位 13 chunks；w‖均值 0.999
  最差象限(easy∩锁存∩fail): 5

-> /data/coding/dsrl/v2_stuck_gated_2026-12-16/step4_rung2_fix1/step4_analysis.json

```
