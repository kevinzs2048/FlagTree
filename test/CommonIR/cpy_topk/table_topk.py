import json
for m in (1, 0):
    rows = json.load(open(f"../final_m{m}.json"))["rows"]
    print(f"mode {m}: incorrect rows = {sum(not r['correct'] for r in rows)}")
    print(f"{'dtype':9s} {'B':>3} | {'torch':>8} {'gems':>8} {'cpy':>8} | torch/cpy gems/cpy | cpy spread")
    key = lambda r: (r["dtype"], r["batch"])
    for k in sorted(set(map(key, rows)), key=lambda t: (t[0] != "float32", t[1])):
        g = {r["impl"]: r for r in rows if key(r) == k}
        G = lambda n: g[n]["graph_us"]
        a = g["cpy"]["graph_all"]
        print(f"{k[0]:9s} {k[1]:3d} | {G('torch'):8.2f} {G('gems'):8.2f} {G('cpy'):8.2f} | {G('torch')/G('cpy'):8.2f}x {G('gems')/G('cpy'):7.2f}x | {min(a):.1f}-{max(a):.1f}")
