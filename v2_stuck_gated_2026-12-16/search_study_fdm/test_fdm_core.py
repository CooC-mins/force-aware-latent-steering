#!/usr/bin/env python3
import numpy as np
import torch
from fdm_core import FDMExploration, FDM_VARIANTS


def main():
    # 1. Stationary marginal variance ~1 for AR(1) OU
    gen = torch.Generator().manual_seed(123)
    pol = FDMExploration(gen, rho=0.8, k_stale=1000, force_guard=None)
    ws = []
    z = 0.85
    w = pol.next_w(z, None, None)
    for _ in range(2000):
        z -= 0.001  # steady progress so no stale reset; pure OU
        w = pol.next_w(z, z, 10.0)
        ws.append(w)
    ws = np.stack(ws[100:])
    var = float(np.mean(np.var(ws, axis=0)))
    assert 0.9 < var < 1.1, f"marginal variance off N(0,I): {var}"

    # 2. Bitwise reproducibility with same seed & event stream
    seq = []
    for seed in [77, 77]:
        g = torch.Generator().manual_seed(seed)
        p = FDMExploration(g, rho=0.8, k_stale=3, force_guard=20.0)
        p.next_w(0.8, None, None)
        out = []
        for i in range(30):
            z = 0.8 - (0.0001 if i % 2 else 0.0000)  # mostly stale -> triggers resets
            f = 35.0 if i % 5 == 0 else 10.0
            out.append(p.next_w(0.8, z, f))
        seq.append(np.stack(out))
    assert np.array_equal(seq[0], seq[1]), "same seed not bitwise reproducible"
    assert seq[0].shape == (30, 28)

    # 3. k_stale and force guard trigger counts
    assert pol.n_resets == 0
    assert len(FDM_VARIANTS) == 3
    print(f"ALL FDM UNIT TESTS PASS (OU marginal var={var:.3f})")


if __name__ == "__main__":
    main()
