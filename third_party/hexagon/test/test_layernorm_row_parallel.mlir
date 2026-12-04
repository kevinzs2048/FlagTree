// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

module {
  tt.func public @layernorm_triton(
      %x_ptr: !tt.ptr<f32>, %w_ptr: !tt.ptr<f32>, %b_ptr: !tt.ptr<f32>,
      %out_ptr: !tt.ptr<f32>, %rows: i32, %cols: i32) {
    %pid = tt.get_program_id x : i32
    %row_off = arith.muli %pid, %cols : i32
    %x_row = tt.addptr %x_ptr, %row_off : !tt.ptr<f32>, i32
    %o_row = tt.addptr %out_ptr, %row_off : !tt.ptr<f32>, i32

    %r = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %xs = tt.splat %x_row : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %ws = tt.splat %w_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %bs = tt.splat %b_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %os = tt.splat %o_row : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %xp = tt.addptr %xs, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %wp = tt.addptr %ws, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %bp = tt.addptr %bs, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %op = tt.addptr %os, %r : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>

    %x = tt.load %xp : tensor<4096x!tt.ptr<f32>>
    %w = tt.load %wp : tensor<4096x!tt.ptr<f32>>
    %b = tt.load %bp : tensor<4096x!tt.ptr<f32>>
    %cols_f = arith.sitofp %cols : i32 to f32

    %sum1 = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%u: f32, %v: f32):
      %s = arith.addf %u, %v : f32
      tt.reduce.return %s : f32
    }) : (tensor<4096xf32>) -> f32
    %mean = arith.divf %sum1, %cols_f : f32
    %mean_sp = tt.splat %mean : f32 -> tensor<4096xf32>
    %xc = arith.subf %x, %mean_sp : tensor<4096xf32>
    %xc2 = arith.mulf %xc, %xc : tensor<4096xf32>

    %sum2 = "tt.reduce"(%xc2) <{axis = 0 : i32}> ({
    ^bb0(%u: f32, %v: f32):
      %s = arith.addf %u, %v : f32
      tt.reduce.return %s : f32
    }) : (tensor<4096xf32>) -> f32
    %var = arith.divf %sum2, %cols_f : f32
    %eps = arith.constant 1.0e-5 : f32
    %ve = arith.addf %var, %eps : f32
    %inv = math.rsqrt %ve : f32
    %inv_sp = tt.splat %inv : f32 -> tensor<4096xf32>
    %xn = arith.mulf %xc, %inv_sp : tensor<4096xf32>
    %xw = arith.mulf %xn, %w : tensor<4096xf32>
    %out = arith.addf %xw, %b : tensor<4096xf32>

    tt.store %op, %out : tensor<4096x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: hexagon.schedule = "row_parallel"
// CHECK-DAG: hexagon.broadcast_row
// CHECK-DAG: v_hsum_qf32
// CHECK-DAG: s_rsqrt_f32
// CHECK-DAG: __builtin_expect
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
