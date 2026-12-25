# GateSearch v1 验证段自动摘要（2026-12-24 20:59）

```
n_paired=100
  baseline        : 73/100 = 0.730
  adm15           : 72/100 = 0.720
  rung1           : 69/100 = 0.690
  spiral          : 65/100 = 0.650
  gate_search_v1  : 73/100 = 0.730
配对 Δ（gate_search − 对照）:
  vs adm15   : +0.010 [-0.040, +0.060]
  vs baseline: +0.000 [-0.030, +0.030]
  vs rung1   : +0.040 [+0.000, +0.090]
  vs spiral  : +0.080 [+0.030, +0.140]
easy: gate=0.986 [np.float64(0.9264), np.float64(0.9976)] CI状态=PASS 点估计>=0.92=True
hard: gate=0.037 (1/27) vs adm15=0.0741 rung1=0.037
门预演: {"G1_succ": {"value": 0.73, "thresh": 0.77, "pass_point_est": false}, "G1_easy_point_ge_092": true, "G1_easy_ci_status": "PASS", "G2_hard_ge_025": {"value": 0.037, "pass_point_est": false}}
G3 Δoe_fti: [-8.266, -16.3724, -1.3154] (要求CI上界<0)
机制: {"n_flagged": 19, "easy_flagged_of_73": 1, "hard_flagged_of_27": 18, "hard_recall_flagged": 0.6667, "easy_fpr_flagged": 0.0137, "nonflagged_count": 81, "nonflagged_outcome_diff_vs_frozen_baseline": 0, "successes_on_flagged": 1, "p_fail_mean": 0.2802}
```
