"""Compare stripped amdgcn between two Triton caches, per kernel name (set of md5s must be equal)."""
import glob, hashlib, json, os, re, sys, collections
def load(c):
    out = collections.defaultdict(set)
    for f in glob.glob(c + "/*/*.amdgcn"):
        d = os.path.dirname(f)
        meta = [m for m in glob.glob(d + "/*.json") if not m.endswith("__grp__" + os.path.basename(d) + ".json")]
        name = os.path.basename(f)[:-7]
        txt = "\n".join(l for l in open(f).read().split("\n") if not re.match(r"\s*(\.loc|;|\.file|//)", l))
        txt = re.sub(r";.*", "", txt)
        out[name].add(hashlib.md5(txt.encode()).hexdigest())
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
for k in sorted(set(a) | set(b)):
    if "tile" in k or len(sys.argv) > 3:
        print(f"{k:40s} mode1 {len(a.get(k, ()))} variants, mode0 {len(b.get(k, ()))}, identical={a.get(k) == b.get(k)}")
