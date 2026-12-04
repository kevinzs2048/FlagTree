// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

// Phase 4-#1: CommonIR GQA FlashAttention Decode (M=1, KV-Cache Streaming)
module {
  tt.func public @gqa_decode_attn(
      %q_ptr: !tt.ptr<f32>,
      %kc_ptr: !tt.ptr<f16>,
      %vc_ptr: !tt.ptr<f16>,
      %o_ptr: !tt.ptr<f32>,
      %H_q: i32, %H_kv: i32, %kv_len: i32, %D: i32)
      attributes {hexagon.schedule = "gqa_decode_attn"} {
    %qb = tile.alloc {space = 10 : i64, shape = [4, 128], dtype = f32, policy = 0 : i64, comment = "q_gqa"} : <[4, 128], f32, sram>
    %kb = tile.alloc {space = 10 : i64, shape = [32, 128], dtype = f16, policy = 1 : i64, comment = "k_blk"} : <[32, 128], f16, sram>
    %vb = tile.alloc {space = 10 : i64, shape = [32, 128], dtype = f16, policy = 1 : i64, comment = "v_blk"} : <[32, 128], f16, sram>
    %ob = tile.alloc {space = 10 : i64, shape = [4, 128], dtype = f32, policy = 0 : i64, comment = "o_gqa"} : <[4, 128], f32, sram>
    tile.copy %q_ptr -> %qb {engine = 7 : i64} : !tt.ptr<f32>, !tile.buf<[4, 128], f32, sram>
    tile.copy %kc_ptr -> %kb {engine = 7 : i64} : !tt.ptr<f16>, !tile.buf<[32, 128], f16, sram>
    tile.copy %vc_ptr -> %vb {engine = 7 : i64} : !tt.ptr<f16>, !tile.buf<[32, 128], f16, sram>
    tile.copy %ob -> %o_ptr {engine = 8 : i64} : !tile.buf<[4, 128], f32, sram>, !tt.ptr<f32>
    tt.return
  }
}

// CHECK-DAG: gqa_decode_worker
// CHECK-DAG: v_signed_f32x2_to_f16
// CHECK-DAG: Q6_Wqf32_vmpy_VhfVhf
// CHECK-DAG: v_exp2_neg_sf_n<4>
// CHECK-DAG: Q6_W_vshuff_VVR
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
// CHECK-NOT: hexkl
