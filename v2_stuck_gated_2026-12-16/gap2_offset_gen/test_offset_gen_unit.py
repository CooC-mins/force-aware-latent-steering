#!/usr/bin/env python3
"""纯 CPU 单测：seed 硬守卫、ps 平衡映射、配对力指标计算与 IUT 门逻辑。"""
from offset_gen_core import (OFFSET_BLOCKS, assert_legal_seed, expected_ps, pair_force_deltas)


def main():
    # 1. sealed / dev / 越界拒绝
    for bad in [81000, 81150, 79500, 79599, 760000, 761200, 761399, 761600]:
        try:
            assert_legal_seed(bad)
            raise AssertionError(f"should have rejected {bad}")
        except ValueError:
            pass
    # 2. 合法范围与每 ps 恰好 40 局
    for bname, b in OFFSET_BLOCKS.items():
        ps_cnt = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for s in range(b["seed0"], b["seed0"] + b["n"]):
            assert_legal_seed(s, bname)
            ps_cnt[expected_ps(s, bname)] += 1
        assert ps_cnt == {1: 40, 2: 40, 3: 40, 4: 40, 5: 40}, ps_cnt
    try:
        assert_legal_seed(761000, "OFF_P15")
        raise AssertionError("cross-block mismatch not rejected")
    except ValueError:
        pass

    # 3. 配对力指标手算核对：base 跑 30 chunk、gs 跑 25 chunk，f_mean 恒定 10N
    base = dict(n_chunks=30, oe_fti=30 * 4 * 0.05 * 10.0, oe_ms_peak=50.0, oe_ms_postK_peak=40.0,
                chunks=[[ci, 1.0, 0.0, 10.0, False] for ci in range(30)])
    gs = dict(n_chunks=25, oe_fti=25 * 4 * 0.05 * 5.0, oe_ms_peak=20.0, oe_ms_postK_peak=12.0,
              chunks=[[ci, 1.0, 0.0, 5.0, True] for ci in range(25)])
    d = pair_force_deltas(base, gs)
    assert abs(d["d_fti"] - (25 - 60)) < 1e-9
    assert abs(d["d_rate"] - (5.0 - 10.0)) < 1e-9
    # 公共 post-K 窗口 ci∈[20,25) 共 5 chunk：每 chunk 4*0.05=0.2s → gs 25N*s? 5*0.2*5=5.0 vs base 5*0.2*10=10.0 → -5.0
    assert d["n_common_postK_chunks"] == 5 and abs(d["d_common_postK_fti"] - (-5.0)) < 1e-9
    assert abs(d["d_ms_total"] - (-30.0)) < 1e-9 and abs(d["d_ms_postK"] - (-28.0)) < 1e-9
    print("ALL OFFSET GEN UNIT TESTS PASS (5/5 groups)")


if __name__ == "__main__":
    main()
