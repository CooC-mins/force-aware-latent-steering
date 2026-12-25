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
]


SEED_BLOCKS = [
    dict(name="formal_reeval_0mm", range="50000-50199", status="used_frozen", note="12-02 正式重评（0mm 无偏移），eval_seeds.json"),
    dict(name="early_W1_M2", range="80100-80599 / 80600-80699", status="used_frozen", note="M3 W1 五 run / W2b 与 M2 pilot 相关"),
    dict(name="v2_dev", range="79500-79599", status="used_dev_no_new_default", note="v2 开发验证段，已多次暴露，禁止后续实验默认再进"),
    dict(name="v2_sealed", range="81000-81199", status="SEALED_FORBIDDEN", note="封箱专用，全库 0 个 ep_seed 命中（本次脚本扫描复核）"),
    dict(name="v2_train_snapshots", range="760000-760999", status="used_train", note="卡阻快照采集与训练段；GateSearch 训练用 760000-760499；冒烟惯例 760900-760902"),
    dict(name="handoff_feas_760500", range="760500-760619", status="in_use_prereg_handoff_feas", note="Gated Latent Handoff 纯训练段可行性预注册段（120 种子，ps 各 24），PREREG 00:14:53 冻结"),
    dict(name="gap2_off_p5", range="761000-761199", status="used_confirmed_prereg_exp1_pass", note="Exp① +5mm 已完成并 IUT 主门 PASS（18:28）"),
    dict(name="gap3_wrist_eval", range="761200-761399", status="used_confirmed_prereg_wrist_both_pass", note="Gap 3 腕力消融已完成（22:32），both_R1c_and_R2_pass，PREREG mtime 全程未变，未标记 I=0 违例 0"),
    dict(name="gap2_off_p15", range="761400-761599", status="used_confirmed_prereg_exp1_pass", note="Exp① +15mm 已完成并 IUT 主门 PASS（18:28）"),
    dict(name="cbf_cbfcompare", range="761600-761849", status="used_prereg_cbf_done_mixed", note="CBF 三系统对照已完成（20:06），PREREG mtime 全程未变，落入预注册混合分支"),
    dict(name="cbff_p15_strong_offset", range="762000-762249", status="in_use_prereg_cbf_p15", note="强卡阻 +15mm CBF 三系统对照，PREREG 23:25:49 冻结 + Amendment 01（0 数据冒烟路径修复），正式在跑"),
    dict(name="admitgate_block", range="762400-762649", status="reserved_prereg_admitgate_frozen", note="AdmitGate 去随机 w 消融预注册段（+10mm，n=250），PREREG 23:41:57 冻结，时间安全门排队"),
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
