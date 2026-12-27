#!/usr/bin/env python3
"""B1 PREREG 冻结前机械核验（纯 CPU）：确认占位符已替换、哈希与惩罚参数精确匹配、正式产物 0 存在。

用法：
  python verify_freeze_ready.py --draft-check   # 预审前草稿模式：允许 __PEN_ 占位符，但核对代码 sha16 表
  python verify_freeze_ready.py                 # 正式冻结模式：严禁任何 __PEN_ 占位符，且核对全部惩罚参数与 sha
"""
import os
import sys
import json
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))

CODE_FILES = {
    "cv2_core.py": "cv2_core.py",
    "oe_penalty_wrapper.py": "oe_penalty_wrapper.py",
    "train_cbf_v2_warm.py": "train_cbf_v2_warm.py",
    "eval_cbf_v2_b1.py": "eval_cbf_v2_b1.py",
    "analyze_cbf_v2_b1.py": "analyze_cbf_v2_b1.py",
    "test_cv2_unit.py": "test_cv2_unit.py",
    "run_b1_formal.sh": "run_b1_formal.sh",
    "precheck_baseline_force.py": "precheck_baseline_force.py",
    "verify_freeze_ready.py": "verify_freeze_ready.py",
}


def sha256_full(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha16(p):
    return sha256_full(p)[:16]


def main():
    draft_check = "--draft-check" in sys.argv
    prereg_path = os.path.join(HERE, "PREREG_CBF_V2_B1.md")
    text = open(prereg_path, encoding="utf-8").read()
    for fn in CODE_FILES:
        p = os.path.join(HERE, fn)
        assert os.path.exists(p), f"missing {p}"
        h = sha16(p)
        assert f"| `{fn}` | `{h}` |" in text, f"PREREG sha16 table mismatch for {fn}: expected {h}"
    for formal_p in ["b1_meta.json", "b1_train_done.json", "b1_episodes.jsonl", "b1_analysis.json",
                     "formal_train_ps1", "formal_train_ps1_tmp"]:
        assert not os.path.exists(os.path.join(HERE, formal_p)), f"formal artifact already exists pre-freeze: {formal_p}"

    pen_path = os.path.join(HERE, "b1_penalty_frozen.json")
    if draft_check:
        if "__PEN_JSON_SHA16__" in text:
            assert "__PEN_PARAMS_LINE__" in text, "draft placeholders inconsistent"
        print("VERIFY DRAFT OK (code sha table verified)")
        return

    assert os.path.exists(pen_path), "b1_penalty_frozen.json missing at freeze"
    pen_json = json.load(open(pen_path, encoding="utf-8"))
    assert str(pen_json.get("status", "")).startswith("PRECHECK_PASS_SELECTED_") and pen_json.get("selected_penalty") is not None
    ph = sha16(pen_path)
    assert f"`{ph}`" in text and "__PEN_" not in text, "penalty json sha16 missing or placeholders remain"
    pen = pen_json["selected_penalty"]
    for k in ("F_TH", "DELTA", "BETA", "PEN_CAP"):
        assert f"{k}={pen[k]}" in text, f"penalty param string missing F_TH..: {k}={pen[k]}"
    # 与 train_cbf_v2_warm.py 内部断言完全一致的字符串检查
    from cv2_core import TRAIN_HYPER
    for k in ("n_prefill_sb3", "burnin_grad_steps", "n_additional_sb3", "actor_lr", "critic_lr", "batch_size", "n_envs"):
        val = TRAIN_HYPER[k]
        sval = str(int(val)) if isinstance(val, int) else str(val)
        assert f"{k}={sval}" in text, f"TRAIN_HYPER string missing: {k}={sval}"
    print(f"VERIFY FREEZE READY OK (pen sha16={ph}, selected={pen})")


if __name__ == "__main__":
    main()
