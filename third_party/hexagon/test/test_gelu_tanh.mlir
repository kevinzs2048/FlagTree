// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

module {
  tt.func public @gelu_tanh_triton(%x_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %n: i32) {
    %r = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %xs = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %os = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %xp = tt.addptr %xs, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %op = tt.addptr %os, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %x = tt.load %xp : tensor<4096x!tt.ptr<f32>>

    %x2 = arith.mulf %x, %x : tensor<4096xf32>
    %x3 = arith.mulf %x2, %x : tensor<4096xf32>
    %c0447 = arith.constant dense<0.044715> : tensor<4096xf32>
    %t1 = arith.mulf %x3, %c0447 : tensor<4096xf32>
    %t2 = arith.addf %x, %t1 : tensor<4096xf32>
    %csqrt = arith.constant dense<0.7978845608> : tensor<4096xf32>
    %t3 = arith.mulf %t2, %csqrt : tensor<4096xf32>
    %th = math.tanh %t3 : tensor<4096xf32>
    %c1 = arith.constant dense<1.0> : tensor<4096xf32>
    %t4 = arith.addf %c1, %th : tensor<4096xf32>
    %c05 = arith.constant dense<0.5> : tensor<4096xf32>
    %hx = arith.mulf %x, %c05 : tensor<4096xf32>
    %out = arith.mulf %hx, %t4 : tensor<4096xf32>

    tt.store %op, %out : tensor<4096x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: v_tanh_sf_n<4>
// CHECK-DAG: compute_tail_scalar
// CHECK-DAG: s_tanh_f32
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
