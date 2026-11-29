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
Q8I = {"w": "*u16", "xq32": "*i32", "xd": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u16": "i32"}
Q4I = {"w": "*u16", "xq32": "*i32", "xd": "*fp32", "xs": "*fp32", "y": "*fp32", "nblk": "i32", "N": "i32", "row_u16": "i32"}
specs.append(A.Spec(K.gemv_q8_0_i8, "gemv_q8_0_i8_b2_w1", Q8I, dict(BN=2), num_warps=1))
specs.append(A.Spec(K.gemv_q4_0_i8, "gemv_q4_0_i8_b4_w2", Q4I, dict(BN=4), num_warps=2))
specs.append(A.Spec(K.gemv_glu_iq4_xs_i8, "gemv_glu_iq4_xs_i8_b4_w2", I8G, dict(BN=4, **TT), num_warps=2))
FAS = {"q": "*fp32", "k": "*fp16", "v": "*fp16", "mask": "*fp16", "out": "*fp32", "part_o": "*fp32", "part_ml": "*fp32",
       "n_kv": "i32", "split_tok": "i32:16", "nsplit": "i32", "q_head_stride": "i32:16", "k_tok": "i32:16",
       "k_head": "i32:16", "v_tok": "i32:16", "v_head": "i32:16", "scale_log2": "fp32"}
FAC = {"part_o": "*fp32", "part_ml": "*fp32", "out": "*fp32", "nsplit": "i32"}
for G in (1, 2, 4, 6, 8):
    GM = 1 << (G - 1).bit_length()
    for Dh in (128, 256):
        for hm in (0, 1):
            specs.append(A.Spec(K.fa_decode_f16_split, f"fa_split_d{Dh}_g{G}{'_m' if hm else ''}", FAS,
                                dict(G=G, GP=16, D=Dh, T=16, HAS_MASK=bool(hm), GM=GM), num_warps=4))
        specs.append(A.Spec(K.fa_combine, f"fa_combine_d{Dh}_g{G}", FAC, dict(G=G, GM=GM, D=Dh, CH=16), num_warps=4))
GD = {"q": "*fp32", "k": "*fp32", "v": "*fp32", "gate": "*fp32", "beta": "*fp32", "s_in": "*fp32", "out": "*fp32",
      "s_out": "*fp32", "H": "i32", "neqk1": "i32", "rq3": "i32", "sq1": "i32", "sq3": "i32", "sv1": "i32", "sv3": "i32",
      "sb1": "i32", "sb3": "i32", "scale": "fp32"}
for Sd in (64, 128):
    specs.append(A.Spec(K.gdn_decode, f"gdn_decode_s{Sd}", GD, dict(S=Sd, BC=32), num_warps=4))
# prefill GEMM, two passes: x -> f16 (IQ4 nibble order), W IQ4_XS -> f16 (once), f16 GEMM
specs.append(A.Spec(K.x_to_f16_iq4order, "x_to_f16_iq4order", {"x": "*fp32", "xp": "*fp16", "K": "i32:16", "x_row": "i32"},
                    dict(BK=1024), num_warps=4))
specs.append(A.Spec(K.dequant_iq4_xs_f16_v2, "dequant_iq4_xs_f16",
                    {"w": "*i32", "out": "*fp16", "nblk": "i32", "N": "i32", "row_u32": "i32"},
                    dict(BN=8, NB=20, **TT), num_warps=8))
specs.append(A.Spec(K.gemm_f16_tn, "gemm_f16_tn_128x64",
                    {"w": "*fp16", "x": "*fp16", "y": "*fp32", "N": "i32", "M": "i32", "K": "i32:16", "y_row": "i32:16"},
                    dict(BN=128, BT=64, BK=64, GROUP=1), num_warps=8, num_stages=2, options=dict(waves_per_eu=1)))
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
