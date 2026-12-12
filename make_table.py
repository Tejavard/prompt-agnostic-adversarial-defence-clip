"""Print a markdown table (clean/robust %) from one or more results JSON files."""
import json, sys, os
files = sys.argv[1:]
res = {os.path.basename(f): json.load(open(f)) for f in files}
ds = [k for k in next(iter(res.values())) if k != "_average"] + ["_average"]
print("| Dataset | " + " | ".join(f"{n} (clean/robust)" for n in res) + " |")
print("|---|" + "---|" * len(res))
for d in ds:
    print(f"| {d} | " + " | ".join(f"{r[d]['clean']:.1f} / {r[d]['robust']:.1f}" for r in res.values()) + " |")
