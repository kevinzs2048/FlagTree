"""Per-kernel mean of each counter over dispatches (rocprofv3 counter_collection.csv), plus derived ratios."""
import csv, glob, sys, collections, statistics
for d in sys.argv[1:]:
    fs = glob.glob(f"{d}/**/*counter_collection.csv", recursive=True)
    if not fs:
        print(d, "no csv"); continue
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in (r for f in fs for r in csv.DictReader(open(f))):
        k = r["Kernel_Name"]
        k = ("ggml:" + k.split("<")[0].replace("void ", "") + ("<fused>" if ", true" in k else "")) if "<" in k else k
        vals[k][r["Counter_Name"]].append(float(r["Counter_Value"]))
    print(f"== {d}")
    for k, c in vals.items():
        m = {n: statistics.median(v) for n, v in c.items()}
        w = m.get("SQ_WAVES", 0) or 1
        line = f"  {k[:46]:46s} waves {w:8.0f} | per wave: VALU {m.get('SQ_INSTS_VALU', 0) / w:7.1f} SALU {m.get('SQ_INSTS_SALU', 0) / w:6.1f} VMEM(buf) {m.get('SQ_INSTS_TEX_LOAD', 0) / w:5.1f} FLAT {m.get('SQ_INSTS_FLAT', 0) / w:5.1f} LDS {m.get('SQ_INSTS_LDS', 0) / w:5.1f} cyc {m.get('SQ_WAVE_CYCLES', 0) / w:8.0f}"
        line += f" | FETCH {m.get('FETCH_SIZE', 0) / 1024:8.0f} KiB GUI {m.get('GRBM_GUI_ACTIVE', 0):8.0f} MemBusy {m.get('MemUnitBusy', 0):5.1f}% MemStall {m.get('MemUnitStalled', 0):5.1f}%"
        print(line)
