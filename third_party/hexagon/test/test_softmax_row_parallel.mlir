// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

module {
  tt.func public @softmax_triton(%x_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %rows: i32, %cols: i32) {
    %r = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %xs = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %os = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %xp = tt.addptr %xs, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %op = tt.addptr %os, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %x = tt.load %xp : tensor<4096x!tt.ptr<f32>>

    %m = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %mx = arith.maximumf %a, %b : f32
      tt.reduce.return %mx : f32
    }) : (tensor<4096xf32>) -> f32

    %m_sp = tt.splat %m : f32 -> tensor<4096xf32>
    %xm = arith.subf %x, %m_sp : tensor<4096xf32>
    %ex = math.exp %xm : tensor<4096xf32>

    %s = "tt.reduce"(%ex) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sm = arith.addf %a, %b : f32
      tt.reduce.return %sm : f32
    }) : (tensor<4096xf32>) -> f32

    %c1 = arith.constant 1.0 : f32
    %inv_s = arith.divf %c1, %s : f32
    %inv_sp = tt.splat %inv_s : f32 -> tensor<4096xf32>
    %out = arith.mulf %ex, %inv_sp : tensor<4096xf32>

    tt.store %op, %out : tensor<4096x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: hexagon.schedule = "row_parallel"
// CHECK-DAG: v_hmax_sf
// CHECK-DAG: v_exp_sf_n<4>
// CHECK-DAG: v_hsum_qf32
// CHECK-DAG: __builtin_expect
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
