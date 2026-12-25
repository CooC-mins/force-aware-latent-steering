# B 计划自动出图索引（由 `make_bplan_figures.py` 直接读冻结 JSON 生成，300 DPI PNG + 矢量 PDF）

1. `fig1_triage_fti_easy_forest`：安全哨兵泛化森林图（实验①两偏移 + Gap3 三腕力臂的 ΔFTI 预注册 Bonferroni CI 与 easy 保留，对照冻结门线）。注意两族实验 Bonferroni 分母不同（实验① M=2 档、Gap3 M=2 臂），均为各自预注册校正后 CI。
2. `fig2_cbf_vs_gate_systems`：三系统机制边界图（`+10mm` n=250 预注册混合分支）——A 总成功率 vs baseline easy 保留、B FTI/力率降载、C 按门控标记×基线成败四格的成功率对比（小分母组完整披露）。
3. `fig3_time_budget_cutoff_curves`：限时解卡 vs 迟发恢复的时间截断敏感性曲线（**事后描述性审计分析**，非预注册确证门；左 dev 27 hard、右训练 133 hard 分支）。
