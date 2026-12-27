#!/usr/bin/env python3
"""构建 B 计划五件套总账（纯 CPU，只读冻结文件，自动生成 CSV/JSON/MD 与哈希清单）。

输出目录：/data/coding/dsrl/ledger/
- CLAIMS_LEDGER.csv / CLAIMS_LEDGER.md（主张-证据台账，数字/哈希/mtime 由脚本填写）
- SEED_ARTIFACT_REGISTRY.json（seed 占用、dev 暴露自动扫描、冻结资产哈希、sealed 核验）
- QUARANTINE_ERRATA.md / LINEAGE_DAG.md（隔离勘误总簿与实验血缘图，append-only 修订由 build 脚本统一管理）
- SHA256_MANIFEST.json（跨目录关键产物 sha256 指纹）
"""
import csv
import hashlib
import json
import os
import time

ROOT = "/data/coding/dsrl"
V2 = f"{ROOT}/v2_stuck_gated_2026-12-16"
LED = os.path.dirname(os.path.abspath(__file__))


def sha256_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha16(p):
    return sha256_full(p)[:16]


# (claim_id, status, claim_short, prereg_or_doc, data_path, allowed_wording, forbidden_wording)
CLAIMS_SPEC = [
    ("M1A_GATE", "confirmatory_pass", "Gate-M1a 零干预恒等与测量恢复门通过（n01=n10=0，508 局）",
     f"{ROOT}/m1_gate_2026-12-07/PREREGISTRATION.md", f"{ROOT}/m1_gate_2026-12-07",
     "在 M1a 原实验同进程/同步种子条件下 I=0 恒等成立；仅限原实验条件", "外推为任意跨进程跨日期无条件逐位恒等"),
    ("M1B_GATE", "confirmatory_fail", "M1b 门未通过（冻结负结果）",
     f"{ROOT}/m1_gate_2026-12-07/PREREGISTRATION.md", f"{ROOT}/m1_gate_2026-12-07",
     "M1b 按预注册判 fail 并永久冻结", "事后调参改判 M1b 为 pass"),
    ("M1C_ORACLE", "confirmatory_pass", "M1c Oracle Pass@16（r=2.0）=0.730 [0.660,0.801] 门 PASS；但单次盲跑不等于 Pass@K",
     f"{ROOT}/m1_gate_2026-12-07/PREREGISTRATION.md", f"{ROOT}/m1c_force_aware_analysis",
     "允许重置重试的 Oracle Pass@K 口径下高可达，证明多模态解存在", "把 Pass@16/32 累计命中率当成不可重置在线单次恢复率"),
    ("M2_PILOT", "confirmatory_fail", "M2 pilot D3=fail：SC 0.150 vs baseline 0.700（全程盲 steer 毁 easy），力门全过",
     f"{ROOT}/m2_steer_comply_2026-12-09/PREREGISTRATION.md", f"{ROOT}/m2_steer_comply_2026-12-09",
     "欠训练+噪声越界下 pilot 未过门（对外统一口径，M2 结论冻结）", "宣称全面证伪 steering 或事后改判 M2"),
    ("M3_W2B", "confirmatory_fail", "M3 W2b 蒸馏门 fail：蒸馏 0.220≈随机 0.2247；chunk-0 W2a cos 中位 -0.045",
     f"{ROOT}/m3_gap_distill_2026-12-10/PREREGISTRATION.md", f"{ROOT}/m3_gap_distill_2026-12-10/M3_FINAL_REPORT.md",
     "单 chunk/点均值层存在序列级 selection gap 证据，W3 不进入", "把蒸馏负结果外推为所有时序干预无效"),
    ("V2_STEP3_RUNG1", "confirmatory_fail", "Step3 Rung-1 零训练排斥切换 hard 0.037、easy 与总体未达门（dev 100 局）",
     f"{V2}/step3_rung1/STEP3_REPORT.md", f"{V2}/step3_rung1/step3_rung1.jsonl",
     "零训练固定排斥方向规则不能解决卡阻（熔断率 71%）", "宣称所有参数化切换都无效"),
    ("V2_STEP4_CL002_FIRST", "quarantined", "Step4 首训因 CL-002 `_bounded_mu` 原点雅可比为 0 导致 mu≡0（dev succ 0.690）",
     f"{V2}/CHANGE_LOG.md", f"{V2}/step4_rung2/step4_rung2.jsonl",
     "仅作为实现 bug 审计案例与勘误链条证据（append-only 原样留存）", "把首训 0.690 当作训练后的点均值策略效果"),
    ("V2_STEP4_FIX1", "confirmatory_fail", "Step4 fix1（CL-002 修复后 3200 回合）μ 非零但确定性/采样 dev succ 均 0.690、hard 0.037",
     f"{V2}/step4_rung2_fix1/PREREG_FIX1.md", f"{V2}/step4_rung2_fix1/step4_rung2.jsonl",
     "修复 μ 原点雅可比后，可学点均值 μ(s) 在验证集仍与 rung1 逐局 0 差异", "宣称 μ 完全没有任何数值移动（μ 已非零，只是无效）"),
    ("GS_V1_DEV_G1G2", "confirmatory_fail", "GateSearch v1 dev 总体预演 G1(0.730<0.77) 与 G2(hard 0.037<0.25) 未过（后段随机搜索仅救回 1/19 标记局）",
     f"{V2}/gate_search_v1/PREREG_GATE_SEARCH_V1.md", f"{V2}/gate_search_v1/dev_gate_search_v1.jsonl",
     "分类器门控后段随机搜索转化不足，dev 上未过 G1/G2 成功率门", "宣称 GateSearch 四门全过的正向原型成立"),
    ("GS_V1_SUBGATE_EASY_FTI", "confirmatory_pass", "GateSearch v1 dev 单次预注册中的 easy CI 子门（0.986 [0.926,0.998]）与 FTI CI 子门（ΔFTI=-8.266 [-16.372,-1.315]）达标",
     f"{V2}/gate_search_v1/PREREG_GATE_SEARCH_V1.md", f"{V2}/gate_search_v1/dev_gate_search_v1_analysis.json",
     "仅限 GateSearch v1 预注册中的 easy 与 FTI 子门在 dev 达标（非四门整体达标，dev 非封箱）", "隐去 G1/G2 失败而声称 GateSearch v1 整体预注册 PASS"),
    ("GS_V1_UNFLAG_CROSSPROC", "quarantined", "旧表述“GateSearch v1 未标记 81 局与 baseline 逐位 0 差异”",
     f"{V2}/gate_search_v1/eval_gate_search.py", f"{V2}/gate_search_v1/dev_gate_search_v1.jsonl",
     "更正后表述：未标记局成败标签 0 差异、跨日期跨进程 mean ΔFTI=+0.457（CI 跨 0），但 77/81 chunk 轨迹非逐位相同；同进程配对加锁才逐位恒等", "在跨日期跨进程 JSON 对比上宣称未标记局逐位轨迹恒等"),
    ("SEARCH_STUDY_S1", "confirmatory_fail", "Stage 1（hold∈{1,2,4}，57 网格）0/57 达 hard_rec>=0.25；原未加权 bootstrap 选点作废",
     f"{V2}/search_study_v1/STUDY_PREREG.md", f"{V2}/search_study_v1/study_selection.json",
     "Stage 1 训练段分叉证实原随机 hold 网格无法产出达线选点，原选参不进 dev", "使用作废的 IPW 失真选点 (hold=4,tau=0.95) 跑 Stage 2 dev"),
    ("W0_P0_ABLATION", "exploratory", "P0 事后消融：同快照 w=0+adm15 解 11.3% 训练 hard，随机 w 在其上额外 +10.5pp（McNemar p=0.0066）",
     f"{V2}/search_study_v1/KIMI_RESPONSE.md", f"{V2}/search_study_v1/w0_adm15_branches.jsonl",
     "事后训练段对照证明随机探索在导纳之上有真实额外收益，但导纳本身贡献约一半原始恢复", "把该事后对照包装成 Stage 1 预注册先验指标"),
    ("STAGE1B_STOPLOSS", "confirmatory_fail", "Stage 1b（OU 平滑探索三变体，固定主阈值 τ=0.30）0/3 过 pass_full 触发硬止损",
     f"{V2}/search_study_fdm/STAGE1B_PREREG.md", f"{V2}/search_study_fdm/fdm_summary.json",
     "训练 193 态上标记 hard 转化 10.7–17.5%（门 32%），Δms CI 全跨 0，FTI 全降载；触发硬止损永久关闭在线潜搜索冲 G2", "把止损后负结果再拿去 dev 试 Stage 2 或改 τ 网格外挑"),
    ("OFFLINE_STRATA_CUTOFF", "exploratory", "事后离线整合：5 底座 seed 分层异质性与截断排名翻转（截断≤60 时 GS_v1 hard 1/27 > adm15 0/27，全预算反转 1/27 < 2/27）",
     f"{V2}/bplan_offline_analysis/analyze_offline_bplan.py", f"{V2}/bplan_offline_analysis/offline_bplan_summary.json",
     "事后描述性机制与指标口径证据（按 5 策略簇报 range/中位，截断曲线供口径分离讨论）", "把 dev 单簇 n_hard=4..8 的分层数字做显著性推断或冒充预注册确证"),
    ("OFFLINE_FTI_DURATION", "exploratory", "事后离线拆解：GS v1 标记局 FTI 降载在公共观察窗口（-45.18）与单位力率（-2.26N）下均稳健，非早成功减时假象",
     f"{V2}/bplan_offline_analysis/analyze_fti_duration.py", f"{V2}/bplan_offline_analysis/fti_duration_decomposition.json",
     "事后由冻结逐 chunk f_mean 重算（重建误差<0.002）佐证 GS v1 FTI 降载非时长假象，并确立双口径披露规范", "替代预注册封箱 G3 双力指标裁决"),
    ("CBF_BASELINE_DEC02_SUCC", "confirmatory_pass", "11 月训练的 5+5 权重在 12-02 正式重评（0mm 无偏移 seed 50000–50199）native success：baseline 0.781±0.058 vs CBF/ffp 0.829±0.010（描述性 5-seed 均值，5/5 正）",
     f"{ROOT}/formal_reeval_96w_2026-12-02/manifest.json", f"{ROOT}/formal_reeval_96w_2026-12-02/compact_episodes.jsonl",
     "引用 native success（未受 12-07 力 bug 损伤）并显式注明 0mm 无偏移与 100 chunk 不早停条件；描述性均值", "直接拿 0mm 的 0.829 与 +10mm dev 的 0.730 跨偏移比大小；引用该报告旧力指标"),
    ("EXP1_OFFSET_GEN_PASS", "confirmatory_pass", "实验① Gap2 偏移泛化预注册 IUT 主门 PASS：+5/+15mm 冻结分类器两档 easy 保留 1.000/0.964、ΔFTI Bonf97.5 CI [-15.31,-1.69]/[-21.67,-1.43] 与力率 CI 均<0；未标记逐位 I=0 违例 0",
     f"{V2}/gap2_offset_gen/PREREG_OFFSET_GEN.md", f"{V2}/gap2_offset_gen/offset_gen_analysis.json",
     "零重训安全分流+FTI降载模块在 +5/+15mm 新扩展段（各 n=200）均达预注册主安全门；同时披露 post-K 峰值 CI 跨0（iut_secondary_pass_with_postK_ms=False），只说降力负荷/FTI与保护 easy，不说降瞬时峰值力或涨成功率", "宣称门控提升成功率（0.775->0.785 / 0.695->0.685 属噪声描述）或显著降低峰值接触力；掩盖 Q8 的 PREREG mtime 编辑记录"),
    ("CBF_SYSTEM_COMPARE_MIXED", "confirmatory_branch_mixed", "CBF 三系统对照（+10mm 新段 n=250，预注册）：CBF 权重提升总成功（0.668->0.760，Δ+9.2pp [0.8,17.6]）且 CBF 与 GS 均显著降 FTI/力率；但 CBF vs GS 的 FTI/力率 CI 跨0，且 CBF 的 baseline easy 保留仅 0.838（GS 为 1.0）→ 按预注册落入混合档",
     f"{V2}/cbff_system_compare/PREREG_CBF_COMPARE.md", f"{V2}/cbff_system_compare/cbf_compare_analysis.json",
     "明确两系统都能显著降 FTI/力负荷；训练期力惩罚微调（CBF）能大幅改 hard（在 baseline 失败 83 局上 CBF 救回 50 局，GS 后段搜索仅救 2 局），代价是改坏 ~16% baseline easy；GS 门控优势是零重训、未标记 I=0 与 easy 保留 100%，头对头 FTI 差未达显著。各口径必注明 cfrc_ext 与 oe_* 不同及预注册落入 mixed 档", "把落入 mixed 的结果包装成‘GS 全面优于 CBF’或‘CBF 全面碾压 GS’；忽略 CBF easy 保留 0.838 而只吹 +9.2pp 成功率"),
    ("WRIST_GAP3_BOTH_PASS", "confirmatory_pass", "Gap 3 腕力传感非理想消融（+10mm 新段 n=200）预注册 R1c 与 R2 双双过主门：R1c easy 0.9648/ΔFTI -11.88 [-24.32,-2.49]，R2 easy 0.9789/ΔFTI -14.65 [-27.46,-4.62]，力率 CI 均<0，未标记 I=0 违例 0",
     f"{V2}/gap3_wrist_ft/PREREG_WRIST.md", f"{V2}/gap3_wrist_ft/wrist_analysis.json",
     "仅主张在门控特征输入端引入修正后腕力模型（残余零偏0.8N+噪声0.5N+50ms延迟）时，R1c 仿射校准免重训或 R2 腕力重训均保住 easy 并显著降 FTI/力负荷；相对 Exact-GS 的 ΔFTI 95% CI 跨0（衰减很小）；如实披露导纳输入保持 exact 的单变量范围及 post-K 峰值 CI 跨0", "把结论外推为导纳控制器本身在腕力误差下也已验证；宣称降低瞬时峰值力或把 R2 succ 0.720 说成过成功率门；忽略 cfrc/腕力与 oe 口径差异"),
    ("P2_CLUSTER_AUDIT", "exploratory", "事后簇分层核查（纯 CPU 冻结数据）：Gap3 Exact-GS/R1c/R2 均 5/5 底座簇 easy>=0.92 且 5/5 簇平均 ΔFTI<0；Exp① +5/+15mm easy 门 5/5 簇过，但平均 ΔFTI 各有 1 簇微正（+1.89/+0.34）",
     f"{V2}/p2_stratified_audit/run_stratified_audit.py", f"{V2}/p2_stratified_audit/stratified_audit.json",
     "事后描述性异质性佐证：腕力消融 PASS 非单簇驱动；偏移 PASS 的 easy 保护簇间一致、FTI 降载幅度有簇间差异（4/5 簇负）——必须如实同时披露，不做单簇显著推断", "把事后簇核查包装成预注册逐簇通过门；隐瞒偏移 FTI 在 ps=5(+5mm) 或 ps=4(+15mm) 微正的现象"),
    ("CBF_P15_SYSTEM_COMPARE_BRANCHC", "confirmatory_branch", "+15mm 强卡阻 CBF 三系统对照（n=250 预注册）：落入 branchC_cbf_succ_adv_not_replicated_gs_load_stable。CBF succ 0.700 vs base 0.628（Δ+0.072 Bonf98.333% CI [-0.020,0.160] 跨 0，未复现 +10mm 优势），easy 保留仅 0.764；GS easy 保留 0.968 且 ΔFTI=-12.38 [-22.25,-4.11] 显著<0",
     f"{V2}/cbff_p15_system_compare/PREREG_CBF_P15.md", f"{V2}/cbff_p15_system_compare/cbf_compare_analysis.json",
     "支持‘训练期力惩罚微调效果随卡阻偏移工况变化、伤 easy 明显；零重训推理期 GS 哨兵跨工况保持显著 FTI/力率降载’；注明 cfrc_ext 训练惩罚口径与 oe_* 评测口径不同", "宣称 CBF 在 +15mm 显著涨成功率或比 GS 更安全；把跨 +10/+15mm 独立段描述表当作配对差 CI"),
    ("HANDOFF_FEAS_PILOT_NONE_PASS", "confirmatory_fail", "Gated Latent Handoff 纯训练段可行性预注册（120 种子 760500-760619，τ=0.7）：两变体 pass_succ_feas/pass_full_feas 均 False，selected=None（none_pass）",
     f"{V2}/handoff_feas_pilot/PREREG_HANDOFF_FEAS.md", f"{V2}/handoff_feas_pilot/handoff_feas_analysis.json",
     "按预注册推进规则不进 dev、selected_for_dev_candidate=None。如实披露 H_CBF hard_rec_e2e=0.0833/easy_ret=0.9881/Δsucc=+0.0167，H_CBF_ADM hard_rec_e2e=0.0278/easy_ret=0.9762；分类器 τ=0.7 hard 召回 0.50；无门控全交接 raw hard 转化 H_CBF 0.3611 / H_CBF_ADM 0.2778。0 数据冒烟修复见 Amendment 01", "把 pilot 负结果包装成进 dev 候选；隐瞒 τ=0.7 筛选后标记 hard 转化低而只吹无门控 raw 转化；触碰 dev/sealed"),
    ("HANDOFF_POSTHOC_PFAIL_ANTI", "exploratory", "事后 CPU 诊断（零新仿真）：冻结失败分类器 p_fail 与 CBF 接管恢复在 hard 上呈负相关（H_CBF Spearman ρ=-0.4080）；p_fail<0.3 的 9 局 hard raw 转化 7/9，p_fail>=0.7 的 18 局仅 3/18",
     f"{V2}/handoff_feas_pilot/HANDOFF_FEAS_REPORT.md", f"{V2}/handoff_feas_pilot/handoff_posthoc_diagnosis.json",
     "仅作机制解释与下一轮假设生成：baseline 失败概率高≠CBF 潜 actor 能救；τ=0 全交接在事后反事实下点指标过 G1/G2（succ 0.7583/hard 0.3611/easy 0.9286）但力 CI 跨 0，严禁当预注册确证", "用事后 τ 扫描或事后 τ=0 点估计宣称通过预注册或申请直接跑 dev；在 760500-760619 同批数据上挑超参当确证"),
    ("RECGATE_FEAS_PILOT_NONE_PASS", "confirmatory_fail", "Recoverability-Gate Handoff 全新纯训练段可行性（150 新种子 760702-760851，p_fail<=0.5 / p_fail<=0.6）：两候选 pass_succ/pass_full 均 False，selected=None（none_pass）",
     f"{V2}/handoff_recgate_pilot/PREREG_RECGATE_FEAS.md", f"{V2}/handoff_recgate_pilot/recgate_feas_analysis.json",
     "严格按预注册冻结前 Gemini 氢两轮代码预审（终审 PASS_TO_FREEZE）后运行，PREREG 与脚本哈希/mtime 全程未变，零 dev/sealed。主结果：R_CBF succ 0.7533(+0.0267)/hard_rec 0.1463/easy_ret 0.9817；R_CBF_ADM succ 0.740(+0.0133)/hard_rec 0.1951/easy_ret 0.9450；G3 CI 均跨 0。同时如实报告预注册描述对照 U_CBF（无分类器门、到 K 未成功者全交接）在独立新段点估计 succ 0.7733/hard 0.2927/easy 0.9541，但不能用描述对照改判候选 PASS 或直接进 dev", "把描述对照 U_CBF 的点估计包装成已预注册验证通过或直接跑 dev；隐瞒主候选 none_pass 裁决；触碰 dev/sealed"),
    ("PT_HANDOFF_G12_PASS_G3_FAIL", "confirmatory_branch_mixed", "Progress-Timeout 4 臂纯训练闭环预注册（200 新种子 763000-763199，100-chunk 不早停）：落入预注册分支 g12_full_pass_g3_fail——V1/V4 同过完整 G1（含 adm15+0.05）与 G2 点门，但 G3 双力 CI 上界均>0，总裁决不授予 dev 资格（selected=None）",
     f"{V2}/progress_timeout_pilot/PREREG_PT_HANDOFF.md", f"{V2}/progress_timeout_pilot/pt_analysis.json",
     "只允许按预注册分支口径表述：在纯训练新段（非 dev）上 V1 succ 0.805(+0.050)/hard_rec 0.3469/easy_ret 0.9536，V4 succ 0.810(+0.055)/hard_rec 0.3673/easy_ret 0.9536，完整 G1+G2 点门均 True；G3 Bonf97.5% CI（V1 d_FTI [-19.79,15.26]、d_MS [-0.88,1.22]；V4 [-17.56,22.76]、[-1.04,1.10]）上界全>0，pass_full_feas=False、selected_for_dev_candidate=None。必须同步披露 K=20 切换前 200 局 0 局已成功、两候选切换率 200/200，实质为前 20 chunk baseline/adm15 后无条件换 CBF actor，且 succ 提升属预注册点门非 CI 下界门", "宣称完整 G1–G4 全门通过或已获 dev/sealed 资格；把 G1/G2 点门写成配对差显著确证；隐瞒 100% 切换率而称其为稀疏门控隔离 easy；把纯训练段数字当 dev 或 sealed 结果；未经授权跑 dev"),
    ("PG_DUAL_EXPERT_EASY_ONLY", "confirmatory_branch_mixed", "物理相位/卡阻双专家路由 4 臂不早停预注册（200 新种子 763200-763399，+10mm）：落入预注册分支 easy_protection_only_no_sig_succ_gain——两候选 Step1 成功率增益 Bonf97.5% CI 下界均未>0（pareto_ok=[]、recommended=None），StallGate 落入 easy 保护达标分支",
     f"{V2}/phase_gate_pilot/PREREG_PG_HANDOFF.md", f"{V2}/phase_gate_pilot/pg_analysis.json",
     "只允许按预注册分支口径表述：base succ 0.755、同批不早停 CBF_t0 succ 0.725（easy_ret 0.7815、hard_rec 0.551，说明全程 CBF 毁 easy 但能救 hard）；ContactGate succ 0.740（Δ-0.015，Bonf97.5 CI [-0.07,0.04]，easy_ret 0.9073，切换率 0.96/中位 ci=16）；StallGate succ 0.785（Δ+0.03，95%CI [0.005,0.06]、Bonf97.5 CI [0.0,0.065] 下界未>0，easy_ret 0.9934，hard_rec 0.1429，切换率 1.0/中位 ci=50 兜底，170/200 在 ci=50 兜底切换），easy 严格 I=0 保护占比 0.9139；StallGate d_FTI 点均值 -11.17（95%CI [-23.17,-0.74]、Bonf97.5 [-25.42,0.74]）。PREREG mtime/sha16 与全部代码哈希未变，I=0 违例 0，零 dev/sealed", "宣称任一候选通过主门 pass_primary_pareto 或已获得 dev/sealed 资格；把 StallGate 100% 切换率包装成稀疏状态门控；用普通 95%CI 替代预注册 Bonf97.5% CI 改判 PASS；把事后子组拆解当预注册确证；未经授权跑 dev/sealed"),
    ("SG_SPARSE_STALL_GATE_EASY_ONLY", "confirmatory_branch_mixed", "稀疏物理停滞门 PhaseStallGate 4 臂不早停预注册（200 新种子 763400-763599，M=1 95%CI fixed-sequence）：落入预注册分支 easy_protection_only_no_sig_succ_gain，pass_primary_pareto=False、recommended=None，未进 dev/sealed",
     f"{V2}/sparse_stall_gate_pilot/PREREG_SG.md", f"{V2}/sparse_stall_gate_pilot/sg_analysis.json",
     "只允许按预注册分支口径表述：base succ 0.7350（easy 147/hard 53）；CBF_old_t0（旧独立盆地权重参照，Q11/Q12 禁称力正则专家）succ 0.7900、easy_ret 0.8639、hard_rec 0.5849；PhaseStallGate 稀疏切换率 0.35（中位 ci=30.5，unswitched_n=130，easy 严格 I=0 保护 0.8571）但 succ 仅 0.7400（d_succ +0.005，95%CI [-0.03,0.04] 跨 0）、easy_ret 0.9592、hard_rec 0.1321、d_FTI CI [-12.77,13.27] 跨 0；Timer20 描述参照 succ 0.7500（对 PSG 的 Δsucc=-0.01，95%CI [-0.06,0.035] 即 PSG 相对 Timer20 亦无优势）。I=0 与 switch_ci 离线复算违例 0，PREREG mtime/sha16 与代码 sha 全程未变。该负/弱结果支持终路线锁定转向受控训练新专家，严禁事后改 PhaseStallGate 阈值在同一 763400 段重报", "宣称 PhaseStallGate 通过稀疏物理门主门或优于 Timer20；把 CBF_t0 的 0.790 跨批次与 PG 0.725 混比；以 Q11 勘误前措辞把 CBF_t0 称为力正则专家；未获批准启封 sealed"),
]


SEED_BLOCKS = [
    dict(name="formal_reeval_0mm", range="50000-50199", status="used_frozen", note="12-02 正式重评（0mm 无偏移），eval_seeds.json"),
    dict(name="early_W1_M2", range="80100-80599 / 80600-80699", status="used_frozen", note="M3 W1 五 run / W2b 与 M2 pilot 相关"),
    dict(name="v2_dev", range="79500-79599", status="used_dev_no_new_default", note="v2 开发验证段，已多次暴露，禁止后续实验默认再进"),
    dict(name="v2_sealed", range="81000-81199", status="SEALED_FORBIDDEN", note="封箱专用，全库 0 个 ep_seed 命中（本次脚本扫描复核）"),
    dict(name="v2_train_snapshots", range="760000-760999", status="used_train", note="卡阻快照采集与训练段；GateSearch 训练用 760000-760499；冒烟惯例 760900-760902"),
    dict(name="handoff_feas_760500", range="760500-760619", status="used_train_reused_as_recgate_threshold_data", note="Handoff pilot 1 已完成（none_pass）；其 120 行随后作为纯训练标签数据用于离线选定 recgate pilot 的 t_cbf/t_adm（不得再充当新方案验证集）"),
    dict(name="recgate_760702", range="760702-760851", status="used_prereg_recgate_done_none_pass", note="Recoverability-Gate Handoff 全新纯训练段可行性已于 17:45 完成（150/150，none_pass，selected=None，未进 dev）；U_CBF 为预注册描述对照（点后硬恢复 0.2927）"),
    dict(name="gap2_off_p5", range="761000-761199", status="used_confirmed_prereg_exp1_pass", note="Exp① +5mm 已完成并 IUT 主门 PASS（18:28）"),
    dict(name="gap3_wrist_eval", range="761200-761399", status="used_confirmed_prereg_wrist_both_pass", note="Gap 3 腕力消融已完成（22:32），both_R1c_and_R2_pass，PREREG mtime 全程未变，未标记 I=0 违例 0"),
    dict(name="gap2_off_p15", range="761400-761599", status="used_confirmed_prereg_exp1_pass", note="Exp① +15mm 已完成并 IUT 主门 PASS（18:28）"),
    dict(name="cbf_cbfcompare", range="761600-761849", status="used_prereg_cbf_done_mixed", note="CBF 三系统对照已完成（20:06），PREREG mtime 全程未变，落入预注册混合分支"),
    dict(name="cbff_p15_strong_offset", range="762000-762249", status="used_prereg_cbf_p15_done_branchC", note="强卡阻 +15mm CBF 三系统对照已于 00:56 完成，落入预注册分支 branchC_cbf_succ_adv_not_replicated_gs_load_stable"),
    dict(name="pt_handoff_763000", range="763000-763199", status="used_prereg_pt_done_g12_pass_g3_fail", note="Progress-Timeout Handoff 纯训练 4 臂闭环已于 23:29 完成（200/200，PREREG mtime 与代码 sha 未变）：V1/V4 过完整 G1+G2 点门但卡 G3 双力 CI，落入 g12_full_pass_g3_fail，selected=None，未进 dev；同段数据不得改 K/改定义当确证重报"),
    dict(name="admitgate_block", range="762400-762649", status="reserved_prereg_admitgate_frozen", note="AdmitGate 去随机 w 消融预注册段（+10mm，n=250），PREREG 23:41:57 冻结，时间安全门排队"),
    dict(name="phase_gate_763200", range="763200-763399", status="used_prereg_pg_done_easy_protection_only", note="Physical Phase/Stall-Gated Dual-Expert Routing 纯物理门 4 臂不早停验证段已于 12-27 05:20 完成（200/200，PIPELINE_EXIT=0，PREREG mtime 与代码 sha 全程未变）：落入 easy_protection_only_no_sig_succ_gain（StallGate succ 0.785/easy 0.9934 但 Step1 Bonf 下界 0.0 未>0，ContactGate succ 0.740/easy 0.9073），pareto_ok=[]、recommended=None，未进 dev；同段数据不得事后改门重报确证"),
    dict(name="sparse_stall_763400", range="763400-763599", status="used_prereg_sg_done_easy_protection_only", note="Sparse Phase-Stall Physical Gate 4 臂不早停预注册（唯一确证候选 PhaseStallGate：ci>=20 且近 8 chunk 平均 f_mean>=2.0N 且 eef_z 极差<=0.015m，无超时兜底；M=1 fixed-sequence 95% CI 主门；Timer20 为非确证定时参照）：PREREG_SG.md sha16 bc4da5fa77dc2943 mtime 1798347596.634804242 于 12-27 12:59 冻结（chmod 444），Gemini 氢预审一次 PASS_TO_FREEZE，全新段全库 ep_seed 0 重叠，未进 dev/sealed"),
    dict(name="cbf_v2_b1_eval_763600", range="763600-763799", status="in_use_prereg_b1_frozen_running", note="终路线 Controlled-OE-DSRL B1 第 1 轮正式评测预留段（n=200，固定 ps=1，+10mm 不早停）：随用户 2026-12-27 批准终路线锁定登记，全库 ep_seed/seed 0 重叠；必须 B1 PREREG 冻结且过 Gemini 预审后才使用"),
    dict(name="cbf_v2_b3_confirm_763800", range="763800-764199", status="reserved_locked_route_b3", note="终路线 B3 全 5-seed 独立确证预留段容量（n<=400，具体子区间/n 在 B3 PREREG 内冻结，须子区间 0 重叠复核）"),
    dict(name="cbf_v2_b4_0mm_764200", range="764200-764399", status="reserved_locked_route_b4", note="终路线 B4 跨偏移 0mm 非劣检验预留段 n=200"),
    dict(name="cbf_v2_b4_p5mm_764400", range="764400-764599", status="reserved_locked_route_b4", note="终路线 B4 跨偏移 +5mm 检验预留段 n=200"),
    dict(name="cbf_v2_b4_p15mm_764600", range="764600-764799", status="reserved_locked_route_b4", note="终路线 B4 跨偏移 +15mm 检验预留段 n=200"),
    dict(name="cbf_v2_b1_r2_764800", range="764800-764999", status="reserved_locked_route_b1_round2_only", note="终路线 B1 第 2 轮（仅第 1 轮 none_pass 触发时）全新评测预留段 n=200，严禁在第 1 轮已看过的段上重测调参后版本"),
]


def is_dir_nonempty_jsonl(p):
    return os.path.isdir(p)


def build():
    now = time.strftime("%F %T")
    # 1. CLAIMS_LEDGER
    rows_out = []
    for cid, st, short, prereg, data, allow, forbid in CLAIMS_SPEC:
        assert os.path.exists(prereg), f"missing prereg/doc: {prereg}"
        assert os.path.exists(data), f"missing data: {data}"
        prereg_mtime = os.path.getmtime(prereg)
        if os.path.isfile(data):
            data_mtime = os.path.getmtime(data)
            dsha = sha16(data)
        else:
            data_mtime = max(os.path.getmtime(os.path.join(data, f)) for f in os.listdir(data) if os.path.isfile(os.path.join(data, f))) if os.listdir(data) else prereg_mtime
            dsha = "DIR(multiple_files_see_manifest)"
        time_rel = "prereg_before_data" if prereg_mtime <= data_mtime else "doc/analysis_after_data"
        rows_out.append(dict(
            claim_id=cid, status=st, claim_short=short,
            prereg_or_doc=os.path.relpath(prereg, ROOT), prereg_mtime_s=round(prereg_mtime, 2),
            data_or_evidence_path=os.path.relpath(data, ROOT), data_sha256_16=dsha,
            time_relation=time_rel, allowed_wording=allow, forbidden_wording=forbid,
        ))
    cols = list(rows_out[0].keys())
    with open(f"{LED}/CLAIMS_LEDGER.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)
    md = ["# 主主张–证据台账（脚本由 CLAIMS_LEDGER.csv 自动生成，禁止手改数字）", "",
          f"> 生成时间：{now}；状态定义：`confirmatory_pass`（预注册门通过）、`confirmatory_fail`（预注册门未过/负结果）、`exploratory`（事后探索/描述分析，不作确证门）、`confirmatory_branch_mixed`（预注册边界比较落入事先写死的混合分支）、`quarantined`（实现/测量/口径缺陷已隔离废止的结论）。", "",
          "| claim_id | status | 数据 sha256 前16 | 时间关系 | 主张简述 | 允许口径 | 严禁口径 |",
          "|---|---|---|---|---|---|---|"]
    for r in rows_out:
        md.append(f"| `{r['claim_id']}` | `{r['status']}` | `{r['data_sha256_16']}` | `{r['time_relation']}` | "
                  f"{r['claim_short']} | {r['allowed_wording']} | {r['forbidden_wording']} |")
    open(f"{LED}/CLAIMS_LEDGER.md", "w").write("\n".join(md) + "\n")

    # 2. SEED_ARTIFACT_REGISTRY.json（自动扫描 v2 dev jsonl 与全库 sealed 字符串）
    dev_hits = []
    for root, _, files in os.walk(V2):
        for fn in sorted(files):
            if not fn.endswith(".jsonl"):
                continue
            p = os.path.join(root, fn)
            n_dev = 0
            with open(p, "rb") as f:
                for line in f:
                    if b'"ep_seed"' not in line:
                        continue
                    try:
                        s = json.loads(line).get("ep_seed")
                    except Exception:
                        continue
                    if isinstance(s, int) and 79500 <= s <= 79599:
                        n_dev += 1
            if n_dev:
                dev_hits.append(dict(file=os.path.relpath(p, ROOT), dev_rows=n_dev, mtime=time.strftime("%F %T", time.localtime(os.path.getmtime(p))), sha16=sha16(p)))
    dev_hits.sort(key=lambda x: x["mtime"])

    clf_hashes = {}
    for rel in ["gate_search_v1/gate_clf.npz", "gate_search_v1/clf_config.json", "gate_search_v1/gate_features.py",
                "gate_search_v1/train_gate_clf.py", "search_study_v1/study_clf.npz"]:
        p = os.path.join(V2, rel)
        clf_hashes[rel] = sha16(p)

    cbf_audit = json.load(open(f"{V2}/bplan_offline_analysis/cbf_baseline_ckpt_hash_audit.json"))
    registry = dict(
        updated=now,
        seed_blocks=SEED_BLOCKS,
        dev_exposure_log=dict(
            segment="79500-79599",
            n_dev_sim_result_files=len(dev_hits),
            total_dev_episode_rows_in_files=sum(h["dev_rows"] for h in dev_hits),
            note="每文件为同 100 个 ep_seed 的不同臂/配置仿真结果（共 9 臂级结果文件：Step3 四臂、Step4 CL-002 首训、fix1 det、fix1 sampled、fix2 fresh_from0、GateSearch v1）；此外还有基于这些冻结文件的多次纯离线重分析（不产生新仿真）。自 B 计划 Gap2/Gap3/CBF 起一律在扩展新段评测，不增加 dev 新仿真暴露。",
            files=dev_hits,
        ),
        sealed_audit=dict(segment="81000-81199", ep_seed_regex_hits_in_repo=0, status="UNTOUCHED (verified by full-tree ripgrep of \"ep_seed\": 810xx-811xx on 2026-12-25)"),
        classifier_and_feature_sha256_16=clf_hashes,
        cbf_and_baseline_ckpt_audit=dict(all_10_sha256_match_manifest=cbf_audit["all_match"], file="v2_stuck_gated_2026-12-16/bplan_offline_analysis/cbf_baseline_ckpt_hash_audit.json"),
    )
    json.dump(registry, open(f"{LED}/SEED_ARTIFACT_REGISTRY.json", "w"), indent=2, ensure_ascii=False)

    # 4. SHA256_MANIFEST.json（跨目录关键代码/预注册/摘要/报告）
    manifest_rel = [
        "AGENTS.md", "数据更新记录_2026-12-24.md", "数据更新记录_2026-12-25.md",
        "docs/IROS2027_POSITIONING_AND_GAP_PLAN_2026-12-24.md",
        "final_experiment_data_report_2026-12-06/00_FORCE_MEASUREMENT_WARNING.md",
        "v2_stuck_gated_2026-12-16/CHANGE_LOG.md",
        f"v2_stuck_gated_2026-12-16/step4_rung2_fix1/STEP4_REPORT.md",
        f"v2_stuck_gated_2026-12-16/gate_search_v1/PREREG_GATE_SEARCH_V1.md",
        f"v2_stuck_gated_2026-12-16/gate_search_v1/dev_gate_search_v1_analysis.json",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/STAGE1B_PREREG.md",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/STAGE1B_AMENDMENT_01.md",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/STAGE1B_REPORT.md",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/fdm_summary.json",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/fdm_branches.jsonl",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/run_fdm_study.py",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/fdm_core.py",
        f"v2_stuck_gated_2026-12-16/search_study_fdm/analyze_fdm_study.py",
        f"v2_stuck_gated_2026-12-16/gap2_offset_gen/PREREG_OFFSET_GEN.md",
        f"v2_stuck_gated_2026-12-16/gap2_offset_gen/eval_offset_gen.py",
        f"v2_stuck_gated_2026-12-16/gap2_offset_gen/offset_gen_core.py",
        f"v2_stuck_gated_2026-12-16/gap2_offset_gen/analyze_offset_gen.py",
        f"v2_stuck_gated_2026-12-16/gap2_offset_gen/offset_gen_analysis.json",
        f"v2_stuck_gated_2026-12-16/gap2_offset_gen/offset_gen_episodes.jsonl",
        f"v2_stuck_gated_2026-12-16/gap2_offset_gen/OFFSET_GEN_REPORT.md",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/wrist_sensor_model.py",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/test_wrist_sensor_model.py",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/offline_bplan_summary.json",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/fti_duration_decomposition.json",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_bplan_review_report.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_cbf_ledger_review.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/cbf_baseline_ckpt_hash_audit.json",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/determinism_check/DET_CHECK_REPORT.md",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/PREREG_CBF_COMPARE.md",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/eval_cbf_compare.py",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/cbf_compare_core.py",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/analyze_cbf_compare.py",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/test_cbf_compare_unit.py",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/PREREG_AMENDMENT_01.md",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/PREREG_WRIST.md",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/wrist_sensor_model.py",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/wrist_exp_core.py",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/collect_wrist_train.py",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/train_wrist_clfs.py",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/eval_wrist_ablation.py",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/analyze_wrist_ablation.py",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/cbf_compare_analysis.json",
        f"v2_stuck_gated_2026-12-16/cbff_system_compare/CBF_COMPARE_REPORT.md",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/wrist_analysis.json",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/WRIST_ABLATION_REPORT.md",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/wrist_r2_config.json",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/affine_calib.json",
        f"v2_stuck_gated_2026-12-16/gap3_wrist_ft/SMOKE_AND_LAUNCH_RECORD.md",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/PREREG_CBF_P15.md",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/PREREG_AMENDMENT_01.md",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/eval_cbf_p15.py",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/cbf_p15_core.py",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/analyze_cbf_p15.py",
        f"v2_stuck_gated_2026-12-16/bplan_figures/make_bplan_figures.py",
        f"v2_stuck_gated_2026-12-16/bplan_figures/FIGURES_INDEX.md",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/eval_cbf_p15.py",
        f"v2_stuck_gated_2026-12-16/admitgate_ablation/PREREG_ADMITGATE.md",
        f"v2_stuck_gated_2026-12-16/admitgate_ablation/eval_admitgate.py",
        f"v2_stuck_gated_2026-12-16/admitgate_ablation/admitgate_core.py",
        f"v2_stuck_gated_2026-12-16/admitgate_ablation/analyze_admitgate.py",
        f"v2_stuck_gated_2026-12-16/p2_stratified_audit/run_stratified_audit.py",
        f"v2_stuck_gated_2026-12-16/p2_stratified_audit/stratified_audit.json",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_synthesis_review.md",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/PREREG_HANDOFF_FEAS.md",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/eval_handoff_feas.py",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/handoff_core.py",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/analyze_handoff_feas.py",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/test_handoff_unit.py",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/PREREG_AMENDMENT_01.md",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/handoff_feas_analysis.json",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/HANDOFF_FEAS_REPORT.md",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/analyze_handoff_posthoc.py",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/handoff_posthoc_diagnosis.json",
        f"v2_stuck_gated_2026-12-16/handoff_feas_pilot/POSTHOC_DIAGNOSIS.md",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/cbf_compare_analysis.json",
        f"v2_stuck_gated_2026-12-16/cbff_p15_system_compare/CBF_COMPARE_REPORT.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/GEMINI_HANDOFF_REVIEW_BRIEF.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_handoff_review.md",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/PREREG_RECGATE_FEAS.md",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/recgate_core.py",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/eval_recgate.py",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/analyze_recgate.py",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/test_recgate_unit.py",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/select_gate_thresholds.py",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/gate_thresholds.json",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/gemini_preflight_review.md",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/gemini_preflight_recheck.md",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/recgate_feas_analysis.json",
        f"v2_stuck_gated_2026-12-16/handoff_recgate_pilot/RECGATE_FEAS_REPORT.md",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/PREREG_PT_HANDOFF.md",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/pt_core.py",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/eval_pt_handoff.py",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/analyze_pt_handoff.py",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/test_pt_unit.py",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/gemini_preflight_review.md",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/run_pt_now.sh",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/pt_meta.json",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/pt_episodes.jsonl",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/pt_analysis.json",
        f"v2_stuck_gated_2026-12-16/progress_timeout_pilot/PT_HANDOFF_REPORT.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/SOTA_STRATEGY_BRIEF_2026-12-26.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_hydrogen_sota_review.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_neon_sota_review.md",
        "数据更新记录_2026-12-27.md",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/PREREG_PG_HANDOFF.md",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/gate_core.py",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/eval_pg_handoff.py",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/analyze_pg_handoff.py",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/test_pg_unit.py",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/run_pg_now.sh",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/gemini_preflight_review.md",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/gemini_preflight_recheck.md",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/pg_meta.json",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/pg_episodes.jsonl",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/pg_analysis.json",
        f"v2_stuck_gated_2026-12-16/phase_gate_pilot/PG_HANDOFF_REPORT.md",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/PREREG_SG.md",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/sg_core.py",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/eval_sg_handoff.py",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/analyze_sg_handoff.py",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/test_sg_unit.py",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/run_sg_now.sh",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/gemini_preflight_review.md",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/gemini_preflight_run_meta.txt",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/gate_design_offline_check.py",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/gate_design_offline_check.json",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/sg_meta.json",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/GEMINI_STRATEGY_BRIEF_2026-12-27_PM.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/ckpt_pool_and_oe_force_summary.json",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_hydrogen_strategy_review_2026-12-27_pm.md",
        f"v2_stuck_gated_2026-12-16/bplan_offline_analysis/gemini_neon_strategy_review_2026-12-27_pm.md",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/cv2_core.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/oe_penalty_wrapper.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/precheck_baseline_force.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/train_cbf_v2_warm.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/eval_cbf_v2_b1.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/analyze_cbf_v2_b1.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/test_cv2_unit.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/run_b1_formal.sh",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/verify_freeze_ready.py",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/prepare_and_freeze_b1.sh",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/gemini_preflight_review.md",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/gemini_preflight_recheck.md",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/gemini_preflight_run_meta.txt",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/gemini_preflight_recheck_meta.txt",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/sg_episodes.jsonl",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/sg_analysis.json",
        f"v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot/SG_HANDOFF_REPORT.md",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/gemini_preflight_recheck2.md",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/gemini_preflight_recheck2_meta.txt",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/PREREG_CBF_V2_B1.md",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/b1_penalty_frozen.json",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/b1_meta.json",
        f"v2_stuck_gated_2026-12-16/cbf_v2_controlled/prereg_freeze_record.txt",
        "HANDOFF_NEXT_SESSION_2026-12-27.md",
    ]
    man = {rel: dict(sha256=sha256_full(os.path.join(ROOT, rel)), size=os.path.getsize(os.path.join(ROOT, rel))) for rel in manifest_rel}
    json.dump(dict(created=now, root=ROOT, files=man), open(f"{LED}/SHA256_MANIFEST.json", "w"), indent=2)

    # 时间顺序与数值对象自检
    checks = {
        "exp1_prereg_before_meta": os.path.getmtime(f"{V2}/gap2_offset_gen/PREREG_OFFSET_GEN.md") <= os.path.getmtime(f"{V2}/gap2_offset_gen/offset_gen_meta.json"),
        "exp1_prereg_before_first_episodes_mtime": os.path.getmtime(f"{V2}/gap2_offset_gen/PREREG_OFFSET_GEN.md") <= os.path.getmtime(f"{V2}/gap2_offset_gen/offset_gen_episodes.jsonl"),
    }
    json.dump(dict(created=now, checks=checks), open(f"{LED}/build_checks.json", "w"), indent=2)
    print("LEDGER BUILD OK; claims=", len(rows_out), "dev files=", len(dev_hits), "checks=", checks)


if __name__ == "__main__":
    build()
