"""AOT the CPY paged-decode kernel (bf16/fp16 x G4/G8), check code objects equal the JIT's."""
import glob, hashlib, os, sys
sys.path.insert(0, os.path.expanduser("~/commonir-amd/cpy-attn/src"))
import cpy_aot as A
import cpy_attn as K
st = "*" + K.PagedCfg._triton_struct_type.signature()
specs = []
for dt in ("bf16", "fp16"):
    for G, HKV in ((4, 8), (8, 4)):
        sig = {"cfg": st, "q": f"*{dt}", "kc": f"*{dt}", "vc": f"*{dt}", "bt": "*i32", "seq_lens": "*i32", "out": f"*{dt}"}
        specs.append(A.Spec(K.cpy_paged_decode, f"paged_decode_{dt}_g{G}", sig,
                            dict(HKV=HKV, G=G, GP=16, D=128, PAGES=1), num_warps=4))
comp = [A.compile_spec(s) for s in specs]
man = A.emit("cpyattn", sys.argv[1], comp, structs=[K.PagedCfg])
jit = {}
for f in glob.glob(sys.argv[2] + "/*/cpy_paged_decode.hsaco"):
    jit[hashlib.md5(open(f, "rb").read()).hexdigest()] = f
for m in man:
    print(m["name"], m["md5"], "== a JIT code object" if m["md5"] in jit else "NOT in JIT cache")
