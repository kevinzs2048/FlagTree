// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee async-hmx=true" | %FileCheck %s

// Phase 3-#1: Standard @triton.jit FlashAttention Prefill (QK^T -> Online Softmax -> PV)
// Auto-lowered to multi-stage CommonIR VTCM handoff (ZERO intermediate S/P DDR!)
module {
  tt.func public @flash_attn_prefill(
      %q_ptr: !tt.ptr<f16>,
      %k_ptr: !tt.ptr<f16>,
      %v_ptr: !tt.ptr<f16>,
      %o_ptr: !tt.ptr<f32>,
      %H: i32, %S: i32, %D: i32) {
    %r32 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %qs = tt.splat %q_ptr : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %ks = tt.splat %k_ptr : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %vs = tt.splat %v_ptr : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %os = tt.splat %o_ptr : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %qp = tt.addptr %qs, %r32 : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %kp = tt.addptr %ks, %r32 : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %vp = tt.addptr %vs, %r32 : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %op = tt.addptr %os, %r32 : tensor<32x!tt.ptr<f32>>, tensor<32xi32>

    %q2 = tt.expand_dims %qp {axis = 1 : i32} : tensor<32x!tt.ptr<f16>> -> tensor<32x1x!tt.ptr<f16>>
    %q_ptrs = tt.broadcast %q2 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %k2 = tt.expand_dims %kp {axis = 0 : i32} : tensor<32x!tt.ptr<f16>> -> tensor<1x32x!tt.ptr<f16>>
    %k_ptrs = tt.broadcast %k2 : tensor<1x32x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %v2 = tt.expand_dims %vp {axis = 0 : i32} : tensor<32x!tt.ptr<f16>> -> tensor<1x32x!tt.ptr<f16>>
    %v_ptrs = tt.broadcast %v2 : tensor<1x32x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %o2 = tt.expand_dims %op {axis = 0 : i32} : tensor<32x!tt.ptr<f32>> -> tensor<1x32x!tt.ptr<f32>>
    %o_ptrs = tt.broadcast %o2 : tensor<1x32x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>

    %q = tt.load %q_ptrs : tensor<32x32x!tt.ptr<f16>>
    %k = tt.load %k_ptrs : tensor<32x32x!tt.ptr<f16>>
    %v = tt.load %v_ptrs : tensor<32x32x!tt.ptr<f16>>

    // Stage 1: Q @ K^T in VTCM
    %z0 = arith.constant dense<0.0> : tensor<32x32xf32>
    %s = tt.dot %q, %k, %z0 : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
    %sc = arith.constant dense<0.0883883461> : tensor<32x32xf32>
    %ss = arith.mulf %s, %sc : tensor<32x32xf32>
    // Stage 2: Online Softmax in VTCM
    %p_f32 = math.exp %ss : tensor<32x32xf32>
    %p_f16 = arith.truncf %p_f32 : tensor<32x32xf32> to tensor<32x32xf16>
    // Stage 3: P @ V in VTCM
    %o = tt.dot %p_f16, %v, %z0 : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>

    tt.store %o_ptrs, %o : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: hexagon.uses_hmx = true
// CHECK-DAG: hvx_pack_2tiles_kt_32x64_f16
// CHECK-DAG: hvx_online_softmax_step
// CHECK-DAG: v_prob_rowpair_to_hmx_f16
// CHECK-DAG: hmx_run_qkt
// CHECK-DAG: hmx_run_pv
// CHECK-DAG: fa_hmx_async_fn
// CHECK-DAG: fa_hvx_worker
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
// CHECK-NOT: hexkl
