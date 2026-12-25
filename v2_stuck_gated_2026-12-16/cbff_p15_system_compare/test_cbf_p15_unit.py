#!/usr/bin/env python3
"""纯 CPU 单测：seed 守卫、50/ps 平衡、截止定义与四分支互斥完备性。"""
from cbf_p15_core import (SEED0, N_EPISODES, ARMS, assert_legal_seed, expected_ps,
                              succ_at, force_rate, classify_branch)


def main():
    for bad in [81000, 81150, 79500, 79550, 760000, 761000, 761199, 761200, 761399, 761400, 761599, 761600, 761849, 761999, 762250]:
        try:
            assert_legal_seed(bad)
            raise AssertionError(f"should reject {bad}")
        except ValueError:
            pass
    ps_cnt = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for s in range(SEED0, SEED0 + N_EPISODES):
        assert_legal_seed(s)
        ps_cnt[expected_ps(s)] += 1
    assert ps_cnt == {1: 50, 2: 50, 3: 50, 4: 50, 5: 50}, ps_cnt
    assert ARMS == ["System-Baseline", "System-GS", "System-CBF"]

    # succ@60 与 force_rate 手算：first_succ_chunk=60 计入 succ@60，61 不计
    e60 = dict(success=True, first_succ_chunk=60, n_chunks=61, oe_fti=30.5)
    e61 = dict(success=True, first_succ_chunk=61, n_chunks=62, oe_fti=31.0)
    assert succ_at(e60, 60) and not succ_at(e61, 60) and succ_at(e61, 100)
    assert abs(force_rate(e60) - 30.5 / (61 * 0.2)) < 1e-12

    # 四分支覆盖 16 种布尔组合：互斥（每组合只命中 1 个标签）且全覆盖（非 None）
    labels = set()
    for a in [False, True]:
        for b in [False, True]:
            for c in [False, True]:
                for d in [False, True]:
                    lab = classify_branch(a, b, c, d)
                    labels.add(lab)
                    # 互斥复核（优先级与条件定义直接对齐）
                    cond_b = a and b and d
                    cond_a = a and (not b) and c
                    cond_c = (not a) and c
                    expected = ("branchB_cbf_comprehensive_advantage" if cond_b else
                                "branchA_success_vs_load_complementarity" if cond_a else
                                "branchC_cbf_succ_adv_not_replicated_gs_load_stable" if cond_c else
                                "mixed_or_indeterminate_report_all_ci")
                    assert lab == expected, (a, b, c, d, lab, expected)
    assert len(labels) == 4
    print("ALL CBF P15 UNIT TESTS PASS (4/4 groups)")


if __name__ == "__main__":
    main()
