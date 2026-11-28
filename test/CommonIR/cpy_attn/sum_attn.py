"""Summary: per shape, CPY speed relative to the fastest C (any HIP impl), to vLLM HIP, Triton, torch."""
import collections, glob, json, statistics, sys

rows = []
for f in sorted(glob.glob(sys.argv[1] + "/full_*.json")):
    rows += json.load(open(f))["rows"]
by = collections.OrderedDict()
for r in rows:
    by.setdefault((r["dtype"], r["G"], r["ctx"], r["B"], r["vary"]), {})[r["impl"]] = r
C_IMPLS = ["vllm_rocm", "vllm_v2", "vllm_v1", "strong", "strong2_w2", "coop_w1", "coop_w4"]
VLLM = ["vllm_rocm", "vllm_v2", "vllm_v1"]
bad = [(k, i) for k, d in by.items() for i, r in d.items() if r["correct"] is False]
print("incorrect:", bad if bad else "none")
hdr = ("dtype G ctx B vary | cpy us  GB/s  %ceil | bestC (who)            | cpy/bestC | cpy_m0/bestC | "
       "x vllmHIP(best) | x rocm | x triton | x sdpa")
print(hdr)
rat = collections.defaultdict(list)
for k, d in by.items():
    cp = d["cpy"]["us"]
    cs = {i: d[i]["us"] for i in C_IMPLS if i in d}
    bc = min(cs, key=cs.get)
    vh = min((cs[i] for i in VLLM if i in cs), default=None)
    m0 = d.get("cpy_m0", {}).get("us")
    ceil = d.get("ceiling", {}).get("gbs")
    r1 = cs[bc] / cp
    rat["bestC"].append(r1)
    rat["m0"].append(cs[bc] / m0 if m0 else None)
    rat["vllm"].append(vh / cp)
    rat["rocm"].append(cs["vllm_rocm"] / cp)
    rat["triton"].append(d["triton_vllm"]["us"] / cp)
    if "gems" in d:
        rat["gems"].append(d["gems"]["us"] / cp)
    if "torch_sdpa" in d:
        rat["sdpa"].append(d["torch_sdpa"]["us"] / cp)
    print(f"{k[0][:4]} {k[1]} {k[2]:5d} {k[3]:2d} {k[4]} | {cp:8.1f} {d['cpy']['gbs']:4.0f} {100 * d['cpy']['gbs'] / ceil if ceil else 0:4.0f}% "
          f"| {cs[bc]:8.1f} ({bc:10s}) | {100 * r1:5.0f}%   | {100 * cs[bc] / m0 if m0 else 0:5.0f}%      "
          f"| {vh / cp:5.2f}x | {cs['vllm_rocm'] / cp:5.2f}x | {d['triton_vllm']['us'] / cp:5.2f}x | "
          f"{d['torch_sdpa']['us'] / cp if 'torch_sdpa' in d else float('nan'):5.2f}x | gems {d['gems']['us'] / cp if 'gems' in d else float('nan'):5.2f}x")
for nm, v in rat.items():
    v = [x for x in v if x]
    print(f"{nm:7s} min {min(v):.2f} median {statistics.median(v):.2f} max {max(v):.2f}")
