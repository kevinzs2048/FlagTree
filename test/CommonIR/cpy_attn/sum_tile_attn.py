import json, collections, statistics, sys
for f in sys.argv[1:]:
    rows = json.load(open(f))["rows"]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault((r["G"], r["ctx"], r["B"]), {})[r["impl"]] = r
    rat = collections.defaultdict(list)
    for k, d in by.items():
        c = d["cpy"]["us"]
        parts = []
        for n in ("cpy_tile1", "cpy_tile2", "cpy_tile3"):
            if n in d:
                rat[n].append(c / d[n]["us"])
                parts.append(f"{n}={100 * c / d[n]['us']:5.1f}%")
        bad = [n for n in d if d[n].get("correct") is False]
        print(f.split("/")[-1], k, f"cpy={c:8.1f}us", " ".join(parts), "BAD" + str(bad) if bad else "")
    for n, v in rat.items():
        print(f.split("/")[-1], n, "tile/cpy speed min %.3f med %.3f max %.3f" % (min(v), statistics.median(v), max(v)))
