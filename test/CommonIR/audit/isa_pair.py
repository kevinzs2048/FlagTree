"""Pair kernels across two caches by (name, ttir-independent key = source hash + constants from the .json),
then print a short diff summary of stripped amdgcn."""
import glob, json, os, re, sys, difflib
def strip(f):
    return [l for l in open(f).read().split("\n") if l.strip() and not re.match(r"\s*(\.loc|;|\.file|//)", l)]
def load(c, name):
    out = {}
    for f in glob.glob(f"{c}/*/{name}.amdgcn"):
        d = os.path.dirname(f)
        m = json.load(open(f"{d}/{name}.json"))
        key = json.dumps([m.get("num_warps"), str(m.get("constants", "")), m.get("shared")], sort_keys=True)
        tg = open(f"{d}/{name}.ttgir").read()
        sig = re.search(r"tt\.func public @\S+\((.*?)\)", tg, re.S)
        consts = re.findall(r"arith\.constant[^\n]*", tg)
        out[(m.get("num_warps"), len(consts), sig.group(1)[:400] if sig else "")] = (f, m.get("shared"), d)
    return out
name = sys.argv[3]
a, b = load(sys.argv[1], name), load(sys.argv[2], name)
for k in a:
    if k in b:
        la, lb = strip(a[k][0]), strip(b[k][0])
        diff = [l for l in difflib.unified_diff(lb, la, lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        print(f"pair nw={k[0]} lines m1={len(la)} m0={len(lb)} shared m1={a[k][1]} m0={b[k][1]} difflines={len(diff)}")
        for l in diff[:int(sys.argv[4]) if len(sys.argv) > 4 else 12]:
            print("   ", l[:150])
        break
