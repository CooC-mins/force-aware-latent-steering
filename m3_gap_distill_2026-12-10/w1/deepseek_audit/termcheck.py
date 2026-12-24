import json, os
d = "m3_gap_distill_2026-12-10/w1/eval_s7202"
res = {"cwd": os.getcwd(), "files": sorted(os.listdir(d))}
# count lines of one episodes file
p = os.path.join(d, "episodes_steer_comply.jsonl")
n = sum(1 for ln in open(p) if ln.strip())
res["episodes_steer_comply_lines"] = n
json.dump(res, open("m3_gap_distill_2026-12-10/w1/deepseek_audit/termcheck_out.json","w"), indent=2)
print("ok")
