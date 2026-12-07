# ⚠️ 力测量有效性警示（2026-12-07，先于本目录一切文件阅读）

> 2026-12-07 发现 MuJoCo 2.3.5 contact 结构体逐项访问器（`d.contact[i].frame`）与批量数组访问器（`d.contact.frame`）结果不一致：struct 访问器字段偏移错位，plane 类接触 frame 全零、其余接触 frame 为垃圾矩阵（det=0、范数不守恒）。
> 旧生产管线（`formal_reeval.py` `step_records()`、`gate1_filters.py` `ForceReader`、Gate 1 pilot/grid 及 D2/D2+ 标签链）均使用 struct frame 路径，导致部分接触被错误归零、其余接触力方向和范数被非一致扭曲（实测逐接触扭曲比 0.09–2.78）。

**受影响范围**：

- 本目录及此前全部报告中依赖该路径的**力指标、阈值（21/39/50/98N）、触发、干预率、转移分解、remaining-FTI 标签、critic 可学性与失效解释**——均已**隔离**，仅保留用于缺陷审计，不再作为物理论文结论依据；
- 「obj×(peg∪env) ≡ obj×peg」的等价性结论为缺陷假象（obj×env 接触被错误归零）；
- Stop@10N 的探索性 FTI 信号、五臂 peak 降幅范围等不再可引用；
- success 字段未受损，但滤波臂 success 只能解释为「错误实现实际产生的行为」，不能解释为真实物理阈值滤波的任务代价；
- T03（success）、T04（校准）、T01（run 数/episode 数/预算）等不读力信号的内容继续有效。

**处置**（指挥部 2026-12-07 决策）：按重大测量有效性缺陷处理；旧力值不进入新论文证据链、不尝试修复旧日志；分阶段授权 corrected-force 重估（P1 小规模验证门 → P2 corrected+synchronized Phase-0 → P3 formal_reeval 力指标按需 → D2/D2+/R1 标签链冻结暂缓）。

**根因与证据**：`../m1_gate_2026-12-07/contact_frame_bug_audit.md`；处置细则：`../m1_gate_2026-12-07/PREREGISTRATION.md` 附录 B；勘误联动：`../m1_gate_2026-12-07/ERRATA_final_report_2026-12-07.md`。

本文件为新增警示，未修改本目录任何原有归档文件。
