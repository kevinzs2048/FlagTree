// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s --check-prefix=NOIEEE
// RUN: %opt %s --triton-to-hexagon-commonir="target=v81" --commonir-to-hexagon-c="target=v81" | %FileCheck %s --check-prefix=V81

// Standard @triton.jit SwiGLU + Bias + Residual with huge BLOCK_SIZE=16384
// (triggers deterministic VTCM auto-sub-tiling to 4096 elems double-buffered!)
module {
  tt.func public @swiglu_bias_res_triton(
      %gate_ptr: !tt.ptr<f32>,
      %bias_ptr: !tt.ptr<f32>,
      %up_ptr: !tt.ptr<f32>,
      %res_ptr: !tt.ptr<f32>,
      %out_ptr: !tt.ptr<f32>,
      %n: i32) {
    %pid = tt.get_program_id x : i32
    %c16384 = arith.constant 16384 : i32
    %base_off = arith.muli %pid, %c16384 : i32
    %range = tt.make_range {end = 16384 : i32, start = 0 : i32} : tensor<16384xi32>
    %base_splat = tt.splat %base_off : i32 -> tensor<16384xi32>
    %offs = arith.addi %base_splat, %range : tensor<16384xi32>

    %gs = tt.splat %gate_ptr : !tt.ptr<f32> -> tensor<16384x!tt.ptr<f32>>
    %bs = tt.splat %bias_ptr : !tt.ptr<f32> -> tensor<16384x!tt.ptr<f32>>
    %us = tt.splat %up_ptr   : !tt.ptr<f32> -> tensor<16384x!tt.ptr<f32>>
    %rs = tt.splat %res_ptr  : !tt.ptr<f32> -> tensor<16384x!tt.ptr<f32>>
    %os = tt.splat %out_ptr  : !tt.ptr<f32> -> tensor<16384x!tt.ptr<f32>>
    %gp = tt.addptr %gs, %offs : tensor<16384x!tt.ptr<f32>>, tensor<16384xi32>
    %bp = tt.addptr %bs, %offs : tensor<16384x!tt.ptr<f32>>, tensor<16384xi32>
    %up = tt.addptr %us, %offs : tensor<16384x!tt.ptr<f32>>, tensor<16384xi32>
    %rp = tt.addptr %rs, %offs : tensor<16384x!tt.ptr<f32>>, tensor<16384xi32>
    %op = tt.addptr %os, %offs : tensor<16384x!tt.ptr<f32>>, tensor<16384xi32>

    %gate = tt.load %gp : tensor<16384x!tt.ptr<f32>>
    %bias = tt.load %bp : tensor<16384x!tt.ptr<f32>>
    %u    = tt.load %up : tensor<16384x!tt.ptr<f32>>
    %res  = tt.load %rp : tensor<16384x!tt.ptr<f32>>

    %g = arith.addf %gate, %bias : tensor<16384xf32>
    %ng = arith.negf %g : tensor<16384xf32>
    %e = math.exp %ng : tensor<16384xf32>
    %c1 = arith.constant dense<1.0> : tensor<16384xf32>
    %denom = arith.addf %c1, %e : tensor<16384xf32>
    %silu = arith.divf %g, %denom : tensor<16384xf32>
    %prod = arith.mulf %silu, %u : tensor<16384xf32>
    %out = arith.addf %prod, %res : tensor<16384xf32>

    tt.store %op, %out : tensor<16384x!tt.ptr<f32>>
    tt.return
  }
}

// NOIEEE-DAG: hexagon.target = "v73-noieee"
// NOIEEE-DAG: hexagon.auto_subtiled = true
// NOIEEE-DAG: hexagon.sub_tile_elems = 4096
// NOIEEE-DAG: FLAGTREE_HEXAGON_IEEE_FP 0
// NOIEEE-DAG: Q6_Vqf32_vadd_VsfVsf
// NOIEEE-DAG: v_exp_sf_n<4>
// NOIEEE-DAG: v_rcp_sf_n<4>
// NOIEEE-DAG: __builtin_expect
// NOIEEE-DAG: flagtree_kernel_launch
// NOIEEE-NOT: qurt_
// NOIEEE-NOT: HAP_

// V81-DAG: hexagon.target = "v81"
// V81-DAG: hexagon.num_hvx_threads = 6
// V81-DAG: FLAGTREE_HEXAGON_IEEE_FP 1
// V81-DAG: Q6_Vsf_vadd_VsfVsf
// V81-DAG: Q6_Vsf_vmpy_VsfVsf
