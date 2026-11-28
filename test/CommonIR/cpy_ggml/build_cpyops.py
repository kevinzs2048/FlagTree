"""AOT-compile the CPY ggml-semantics kernels into cpyops.{h,cpp,json} (gfx1151)."""
import sys
import cpy_aot as A
import cpy_ggml_ops as K
out = sys.argv[1]
specs = []
G = {"w": "*u16", "x": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u16": "i32"}
for bn, bkb, nw in ((4, 4, 1), (2, 8, 1)):
    specs.append(A.Spec(K.gemv_q4_0, f"gemv_q4_0_b{bn}_k{bkb}_w{nw}", G, dict(BN=bn, BKB=bkb), num_warps=nw))
for bn, bkb, nw in ((4, 4, 2), (1, 8, 1)):
    specs.append(A.Spec(K.gemv_q8_0, f"gemv_q8_0_b{bn}_k{bkb}_w{nw}", G, dict(BN=bn, BKB=bkb), num_warps=nw))
GI = {"w": "*i32", "x": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u32": "i32"}
for bn, bkb, nw in ((4, 1, 1), (2, 2, 2), (2, 1, 1)):
    specs.append(A.Spec(K.gemv_iq4_xs, f"gemv_iq4_xs_b{bn}_k{bkb}_w{nw}", GI,
                        dict(BN=bn, BKB=bkb, KV_LO=K.KV_LO, KV_HI=K.KV_HI), num_warps=nw))
GG = {"wg": "*u16", "wu": "*u16", "x": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u16": "i32"}
specs.append(A.Spec(K.gemv_glu_q4_0, "gemv_glu_q4_0_b2_k8_w1", GG, dict(BN=2, BKB=8), num_warps=1))
specs.append(A.Spec(K.gemv_glu_q8_0, "gemv_glu_q8_0_b1_k8_w1", GG, dict(BN=1, BKB=8), num_warps=1))
GGI = {"wg": "*i32", "wu": "*i32", "x": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u32": "i32"}
specs.append(A.Spec(K.gemv_glu_iq4_xs, "gemv_glu_iq4_xs_b2_k1_w1", GGI, dict(BN=2, BKB=1, KV_LO=K.KV_LO, KV_HI=K.KV_HI),
                    num_warps=1))
QX = {"x": "*fp32", "xq": "*i8", "xd": "*fp32", "xs": "*fp32", "K": "i32"}
specs.append(A.Spec(K.quantize_x_q8, "quantize_x_q8", QX, dict(NB=32), num_warps=4))
TT = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
I8 = {"w": "*i32", "xq32": "*i32", "xd": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u32": "i32"}
I8G = {"wg": "*i32", "wu": "*i32", "xq32": "*i32", "xd": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u32": "i32"}
for bn, nw in ((4, 2), (8, 4)):
    specs.append(A.Spec(K.gemv_iq4_xs_i8, f"gemv_iq4_xs_i8_b{bn}_w{nw}", I8, dict(BN=bn, **TT), num_warps=nw))
I8B = {"w": "*i32", "xq32": "*i32", "xd": "*fp32", "b": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u32": "i32"}
for bn, nw in ((4, 2), (8, 4)):
    specs.append(A.Spec(K.gemv_add_iq4_xs_i8, f"gemv_add_iq4_xs_i8_b{bn}_w{nw}", I8B, dict(BN=bn, **TT), num_warps=nw))
specs.append(A.Spec(K.gemv_glu_iq4_xs_i8, "gemv_glu_iq4_xs_i8_b4_w2", I8G, dict(BN=4, **TT), num_warps=2))
R = {"x": "*fp32", "wt": "*fp32", "y": "*fp32", "ncols": "i32", "nrows": "i32", "sx_row": "i32", "sy_row": "i32",
     "sw_row": "i32", "w_rows": "i32", "eps": "fp32"}
for b in (128, 256, 512, 1024, 2048, 4096, 8192):
    nw = min(8, max(1, b // 512))
    for hw in (0, 1):
        specs.append(A.Spec(K.rms_norm_f32, f"rms_norm_b{b}{'_w' if hw else ''}", R, dict(BLOCK=b, HAS_W=bool(hw)),
                            num_warps=nw))
comp = [A.compile_spec(s) for s in specs]
for c in comp:
    print(f"{c['spec'].name:28s} shared={c['shared']:6d} warps={c['num_warps']} bytes={len(c['hsaco'])}")
A.emit("cpyops", out, comp)
