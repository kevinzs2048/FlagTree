import re, sys, collections, statistics
d = collections.OrderedDict()
for l in open(sys.argv[1]):
    m = re.match(r"(\w+) (.*?) ops/graph=(\d+)\s+([\d.]+) us/op\s+([\d.]+) GB/s.*\[(\S+)\]", l)
    if m:
        d.setdefault((m.group(1), m.group(2)), collections.defaultdict(list))[m.group(6)].append(float(m.group(4)))
for k, v in d.items():
    g = statistics.median(v["ggml"]) if "ggml" in v else float("nan")
    others = [x for x in v if x != "ggml"]
    for o in others:
        c = statistics.median(v[o])
        spread = (max(v[o]) - min(v[o])) / c * 100
        print(f"{k[0]:5s} {k[1]:34s} ggml {g:9.2f} us  {o:9s} {c:9.2f} us  CPY speed vs ggml {g / c * 100:6.1f}%  n={len(v[o])} spread {spread:.1f}%")
