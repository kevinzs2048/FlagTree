"""JIT-run the CPY paged decode on one case and dump inputs + output for the C harness."""
import os, sys, struct, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/commonir-amd/cpy-attn/src"))
import attn_common as A, cpy_attn as K
out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
c = A.make_case(4, 3000, Hq=32, Hkv=8, dtype=torch.bfloat16, vary=True, seed=7)
o = torch.empty_like(c.q)
K.paged_decode_cpy(c, o); torch.cuda.synchronize()
sp, ns = K.plan(c.B, c.Hkv, c.max_seq_len)
def w(name, t): t.contiguous().view(torch.uint8).cpu().numpy().tofile(f"{out_dir}/{name}.bin")
for n, t in (("q", c.q), ("k", c.k_cache), ("v", c.v_cache), ("bt", c.block_tables), ("sl", c.seq_lens), ("out", o)):
    w(n, t)
open(f"{out_dir}/meta.txt", "w").write(f"{c.B} {c.Hkv} {c.Hq // c.Hkv} {c.block_tables.stride(0)} {sp} {ns} {c.scale * 1.4426950408889634!r}\n")
print("dumped", c.B, c.Hkv, sp, ns, (A.reference(c) - o.float()).abs().max().item())
