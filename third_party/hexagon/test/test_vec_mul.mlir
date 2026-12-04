// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

// Standard @triton.jit elementwise multiply: y = a * b (for Qwen3 FFN gate_silu * up)
module {
  tt.func public @vec_mul(%a_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>, %y_ptr: !tt.ptr<f32>, %n: i32) {
    %off = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %as = tt.splat %a_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %bs = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %ys = tt.splat %y_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %ap = tt.addptr %as, %off : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %bp = tt.addptr %bs, %off : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %yp = tt.addptr %ys, %off : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %a = tt.load %ap : tensor<4096x!tt.ptr<f32>>
    %b = tt.load %bp : tensor<4096x!tt.ptr<f32>>
    %y = arith.mulf %a, %b : tensor<4096xf32>
    tt.store %yp, %y : tensor<4096x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: elem_worker
// CHECK-DAG: Q6_Vqf32_vmpy_VsfVsf
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
