// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

module {
  tt.func public @blind_polycom(%x_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %n: i32) {
    %r = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %xs = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %bs = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %os = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %xp = tt.addptr %xs, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %bp = tt.addptr %bs, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %op = tt.addptr %os, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %x = tt.load %xp : tensor<4096x!tt.ptr<f32>>
    %b = tt.load %bp : tensor<4096x!tt.ptr<f32>>

    %c05 = arith.constant dense<0.5> : tensor<4096xf32>
    %c025 = arith.constant dense<0.25> : tensor<4096xf32>
    %c0125 = arith.constant dense<0.125> : tensor<4096xf32>
    %x2 = arith.mulf %x, %x : tensor<4096xf32>
    %x3 = arith.mulf %x2, %x : tensor<4096xf32>
    %t1 = arith.mulf %x, %c05 : tensor<4096xf32>
    %t2 = arith.mulf %x2, %c025 : tensor<4096xf32>
    %t3 = arith.mulf %x3, %c0125 : tensor<4096xf32>
    %p12 = arith.addf %t1, %t2 : tensor<4096xf32>
    %p123 = arith.addf %p12, %t3 : tensor<4096xf32>
    %nx2 = arith.negf %x2 : tensor<4096xf32>
    %g = math.exp %nx2 : tensor<4096xf32>
    %gb = arith.mulf %g, %b : tensor<4096xf32>
    %out = arith.addf %p123, %gb : tensor<4096xf32>

    tt.store %op, %out : tensor<4096x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: v_exp_sf_n<4>
// CHECK-DAG: compute_tail_scalar
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
