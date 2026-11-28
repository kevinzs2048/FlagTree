"""Group rocprofv3 kernel stats into op families; total device time per family (both modes)."""
import csv, sys, re, collections
def fam(n):
    n = n.lower()
    for k, f in (("glu", "gemv+glu (fused)"), ("mul_mat_vec_q", "mmvq (ggml)"), ("gemv_iq4", "gemv (CPY)"),
                 ("quantize_x_q8", "quantize x (CPY)"), ("quantize_q8_1", "quantize x (ggml)"),
                 ("rms_norm", "rms_norm"), ("gated_delta", "gated_delta_net"), ("flash_attn", "flash_attn"),
                 ("ssm_conv", "ssm_conv"), ("rope", "rope"), ("set_rows", "set_rows/cpy"), ("cpy", "set_rows/cpy"),
                 ("k_bin_bcast", "binary (add/mul)"), ("unary", "unary"), ("l2_norm", "l2_norm"), ("concat", "concat"),
                 ("get_rows", "get_rows"), ("soft_max", "softmax"), ("sigmoid", "unary"), ("silu", "unary"), ("argmax", "argmax")):
        if k in n:
            return f
    return "other: " + n[:50]
for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    agg = collections.defaultdict(lambda: [0, 0.0])
    for r in rows:
        f = fam(r["Name"])
        agg[f][0] += int(r["Calls"]); agg[f][1] += float(r["TotalDurationNs"]) / 1e3
    tot = sum(v[1] for v in agg.values())
    print(f"== {path}  total device time {tot / 1e3:.1f} ms")
    for f, (c, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:16]:
        print(f"   {f:28s} calls {c:7d}  {us / 1e3:9.2f} ms  {100 * us / tot:5.1f}%")
