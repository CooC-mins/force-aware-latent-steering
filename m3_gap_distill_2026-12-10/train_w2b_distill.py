#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_w2b_distill.py — M3 W2b：监督蒸馏 MLP（obs23 → 28D w）。

主模型 distilled_ps1：仅 ps=1 子集；次模型 distilled_all141：全 141 pairs（探索性）。
架构 23→512→512→28（≤2048×3 约束内），MSE，Adam 1e-3，val 早停（patience 200），
训练/验证 8:2 按 pair 切分（sha256 派生切分种子固定），torch 种子 20261210。
"""
import os, json, hashlib, time
import numpy as np
import torch
import torch.nn as nn

M3 = "m3_gap_distill_2026-12-10"
DS = os.path.join(M3, "w2", "distill_dataset.jsonl")
SEED = 20261210
EPOCHS = 2000
PATIENCE = 200


def split_seed(tag):
    return int.from_bytes(hashlib.sha256(f"w2b_split:{tag}".encode()).digest()[:4], "little")


def load():
    recs = [json.loads(l) for l in open(DS)]
    return recs


def train_one(tag, recs):
    rng = np.random.default_rng(split_seed(tag))
    idx = rng.permutation(len(recs))
    n_tr = max(1, int(round(0.8 * len(recs))))
    tr, va = idx[:n_tr], idx[n_tr:]
    X = np.array([r["obs23"] for r in recs], dtype=np.float32)
    Y = np.array([r["w0"] for r in recs], dtype=np.float32)
    Xt, Yt = torch.as_tensor(X[tr]), torch.as_tensor(Y[tr])
    if len(va):
        Xv, Yv = torch.as_tensor(X[va]), torch.as_tensor(Y[va])
    else:
        Xv, Yv = None, None
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(23, 512), nn.ReLU(),
                          nn.Linear(512, 512), nn.ReLU(),
                          nn.Linear(512, 28))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    for ep in range(EPOCHS):
        model.train()
        l = lossf(model(Xt), Yt)
        opt.zero_grad(); l.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = lossf(model(Xv), Yv).item() if Xv is not None else l.item()
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    out = os.path.join(M3, "w2", f"distilled_{tag}.pt")
    torch.save(model.state_dict(), out)
    log = {"tag": tag, "n_pairs": len(recs), "n_train": len(tr), "n_val": len(va),
           "best_loss": round(best, 6), "epochs": ep + 1, "seed": SEED,
           "split_seed": split_seed(tag), "ckpt": out,
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps(log), flush=True)
    return log


def main():
    recs = load()
    ps1 = [r for r in recs if r["policy_seed"] == 1]
    logs = [train_one("ps1", ps1), train_one("all141", recs)]
    with open(os.path.join(M3, "w2", "distill_train_log.json"), "w") as f:
        json.dump(logs, f, indent=2)
    print("[DONE]")


if __name__ == "__main__":
    main()
