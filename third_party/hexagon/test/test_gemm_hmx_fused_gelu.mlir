// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee async-hmx=true" | %FileCheck %s

// FP16 MatMul + Fused Bias + GELU-tanh Epilogue (0 compiler changes -> proves pure-gen epilogue!)
module {
  tt.func public @gemm_hmx_bias_gelu(
      %a_ptr: !tt.ptr<f16>,
      %b_ptr: !tt.ptr<f16>,
      %bias_ptr: !tt.ptr<f32>,
      %c_ptr: !tt.ptr<f32>,
      %m: i32, %n: i32, %k: i32) {
    %rm = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %as = tt.splat %a_ptr : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %bs = tt.splat %b_ptr : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %biass = tt.splat %bias_ptr : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %cs = tt.splat %c_ptr : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %ap = tt.addptr %as, %rm : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %bp = tt.addptr %bs, %rm : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %biasp = tt.addptr %biass, %rm : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %cp = tt.addptr %cs, %rm : tensor<32x!tt.ptr<f32>>, tensor<32xi32>

    %a2 = tt.expand_dims %ap {axis = 1 : i32} : tensor<32x!tt.ptr<f16>> -> tensor<32x1x!tt.ptr<f16>>
    %a_ptrs = tt.broadcast %a2 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %b2 = tt.expand_dims %bp {axis = 0 : i32} : tensor<32x!tt.ptr<f16>> -> tensor<1x32x!tt.ptr<f16>>
    %b_ptrs = tt.broadcast %b2 : tensor<1x32x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
    %c2 = tt.expand_dims %cp {axis = 0 : i32} : tensor<32x!tt.ptr<f32>> -> tensor<1x32x!tt.ptr<f32>>
    %c_ptrs = tt.broadcast %c2 : tensor<1x32x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>

    %a = tt.load %a_ptrs : tensor<32x32x!tt.ptr<f16>>
    %b = tt.load %b_ptrs : tensor<32x32x!tt.ptr<f16>>
    %bias = tt.load %biasp : tensor<32x!tt.ptr<f32>>

    %zero = arith.constant dense<0.0> : tensor<32x32xf32>
    %acc = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>

    %b_exp = tt.expand_dims %bias {axis = 0 : i32} : tensor<32xf32> -> tensor<1x32xf32>
    %b_bc = tt.broadcast %b_exp : tensor<1x32xf32> -> tensor<32x32xf32>
    %x = arith.addf %acc, %b_bc : tensor<32x32xf32>
    %x2 = arith.mulf %x, %x : tensor<32x32xf32>
    %x3 = arith.mulf %x2, %x : tensor<32x32xf32>
    %c0447 = arith.constant dense<0.044715> : tensor<32x32xf32>
    %t1 = arith.mulf %x3, %c0447 : tensor<32x32xf32>
    %t2 = arith.addf %x, %t1 : tensor<32x32xf32>
    %csqrt = arith.constant dense<0.7978845608> : tensor<32x32xf32>
    %t3 = arith.mulf %t2, %csqrt : tensor<32x32xf32>
    %th = math.tanh %t3 : tensor<32x32xf32>
    %c1 = arith.constant dense<1.0> : tensor<32x32xf32>
    %t4 = arith.addf %c1, %th : tensor<32x32xf32>
    %c05 = arith.constant dense<0.5> : tensor<32x32xf32>
    %hx = arith.mulf %x, %c05 : tensor<32x32xf32>
    %out = arith.mulf %hx, %t4 : tensor<32x32xf32>

    tt.store %c_ptrs, %out : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: hexagon.uses_hmx = true
// CHECK-DAG: v_tanh_sf_n<4>
// CHECK-DAG: hmx_deep_mm_f16
// CHECK-DAG: hmx_submit
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
