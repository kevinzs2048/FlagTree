import json, sys, collections
rows = []
for f in sys.argv[1:]:
    rows += json.load(open(f))["rows"]
impls = list(dict.fromkeys(r["impl"] for r in rows))
by = collections.OrderedDict()
for r in rows:
    by.setdefault((r["dtype"], r["G"], r["ctx"], r["B"], r["vary"]), {})[r["impl"]] = r
print("dtype G ctx B vary | " + " | ".join(f"{i:>11s}" for i in impls) + "   (us / GB/s; * = incorrect)")
for k, d in by.items():
    cells = []
    for i in impls:
        r = d.get(i)
        cells.append("          -" if r is None else f"{r['us']:7.1f}/{r['gbs']:3.0f}{'*' if r['correct'] is False else ' '}")
    print(f"{k[0][:4]} {k[1]} {k[2]:5d} {k[3]:2d} {k[4]} | " + " | ".join(cells))
