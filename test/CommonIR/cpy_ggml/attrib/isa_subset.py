"""For each kernel: is every (stripped) amdgcn of cache B also produced in cache A? (A = mode 1 with extra tuning variants)"""
import glob, hashlib, os, re, sys, collections
def load(c):
    out = collections.defaultdict(set)
    for f in glob.glob(c + "/*/*.amdgcn"):
        txt = "\n".join(l for l in open(f).read().split("\n") if not re.match(r"\s*(\.loc|;|\.file|//)", l))
        out[os.path.basename(f)[:-7]].add(hashlib.md5(re.sub(r";.*", "", txt).encode()).hexdigest())
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
bad = 0
for k in sorted(b):
    miss = b[k] - a.get(k, set())
    bad += len(miss)
    print(f"{k:28s} mode0 variants {len(b[k]):3d}  found in mode1: {len(b[k]) - len(miss):3d}  {'OK' if not miss else 'MISSING ' + str(len(miss))}")
print("all identical" if bad == 0 else f"{bad} mode0 variants have no identical mode1 counterpart")
