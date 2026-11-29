"""Merge the two passes of three_way.py: per (op, shape) the CPY time, each baseline's time, CPY speed vs the
fastest Triton and vs the fastest C baseline. A value counts only if both passes agree within 3%."""
import collections, json, sys

O = sys.argv[1]
A = json.load(open(f"{O}/pass_A.json"))
B = json.load(open(f"{O}/pass_B.json"))
key = lambda r: (r["op"], r["shape"], r["impl"])
bmap = {key(r): r for r in B}
groups = collections.OrderedDict()
for r in A:
    rb = bmap.get(key(r))
    ua, ub = r["us"], (rb or {}).get("us")
    if ua is None or ub is None:
        val, stable = None, False
        note = r.get("error") or (rb or {}).get("error") or "missing"
    else:
        val = (ua + ub) / 2
        stable = abs(ua - ub) / min(ua, ub) <= 0.03
        note = "" if stable else f"passes differ {100 * abs(ua - ub) / min(ua, ub):.1f}%"
    err = r.get("err")
    if err is not None and err == err and err > 5e-3 and r["family"] != "CPY" and "formats differ" not in r["shape"]:
        note = (note + "; " if note else "") + f"output differs (rel {err:.1e})"
        val = None
    groups.setdefault((r["op"], r["shape"]), []).append(dict(impl=r["impl"], fam=r["family"], us=val, ua=ua, ub=ub, stable=stable,
                                                             note=note))
lines = []
for (op, shape), rows in groups.items():
    cpy = [x for x in rows if x["fam"] == "CPY"][0]
    def best(fam):
        c = [x for x in rows if x["fam"] == fam and x["us"] is not None and x["stable"]]
        return min(c, key=lambda x: x["us"]) if c else None
    bt, bc = best("Triton"), best("C")
    rt = f"{100 * bt['us'] / cpy['us']:.0f}%" if bt and cpy["us"] and cpy["stable"] else "-"
    rc = f"{100 * bc['us'] / cpy['us']:.0f}%" if bc and cpy["us"] and cpy["stable"] else "-"
    lines.append(dict(op=op, shape=shape, cpy=cpy, rows=rows, best_triton=bt, best_c=bc, vs_triton=rt, vs_c=rc))
    print(f"{op:10s} {shape:38s} CPY {cpy['us'] or float('nan'):9.2f} us {'' if cpy['stable'] else '(unstable)'} | "
          f"best Triton {(bt['impl'] + ' ' + format(bt['us'], '.2f')) if bt else '-':40s} -> CPY speed {rt:>6s} | "
          f"best C {(bc['impl'] + ' ' + format(bc['us'], '.2f')) if bc else '-':34s} -> CPY speed {rc:>6s}")
    for x in rows:
        if x["note"]:
            print(f"    note: {x['impl']}: {x['note']}")
json.dump(lines, open(f"{O}/summary.json", "w"), indent=1, default=str)
