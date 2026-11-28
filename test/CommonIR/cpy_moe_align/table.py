import json, sys
for m in (1, 0):
    d = json.load(open(f"../final_m{m}.json"))
    print("mode", m, "floors", {k: round(v, 2) for k, v in d["floors"].items()})
    rows = d["rows"]
    print(" incorrect rows:", sum(not r["correct"] for r in rows))
    print(f" {'B':>3} {'T':>6} | {'hip':>6} {'triton':>7} {'tle':>6} {'cpy':>6} | hip/cpy | spread(cpy) | eager hip  cpy")
    key = lambda r: (r["block"], r["tokens"])
    for k in sorted(set(map(key, rows))):
        g = {r["impl"]: r for r in rows if key(r) == k}
        G = lambda n: g[n]["graph_us"]
        ga = g["cpy"]["graph_all"]
        print(f" {k[0]:3d} {k[1]:6d} | {G('hip'):6.2f} {G('triton'):7.2f} {G('tle'):6.2f} {G('cpy'):6.2f} | {G('hip')/G('cpy'):5.2f}x | {min(ga):5.2f}-{max(ga):5.2f} | {g['hip']['eager_us']:6.1f} {g['cpy']['eager_us']:6.1f}")
