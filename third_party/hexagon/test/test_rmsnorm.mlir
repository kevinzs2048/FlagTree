// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

// Standard @triton.jit RMSNorm (row_parallel, broadcast weight auto-detected!)
module {
  tt.func public @rmsnorm_row(
      %x_ptr: !tt.ptr<f32>,
      %w_ptr: !tt.ptr<f32>,
      %y_ptr: !tt.ptr<f32>,
      %cols: i32) {
    %pid = tt.get_program_id x : i32
    %off = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32>
    %row_off = arith.muli %pid, %cols : i32
    %row_sp = tt.splat %row_off : i32 -> tensor<4096xi32>
    %x_idx = arith.addi %row_sp, %off : tensor<4096xi32>

    %xs = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %ws = tt.splat %w_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>
    %ys = tt.splat %y_ptr : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>>

    %xp = tt.addptr %xs, %x_idx : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %wp = tt.addptr %ws, %off : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>
    %yp = tt.addptr %ys, %x_idx : tensor<4096x!tt.ptr<f32>>, tensor<4096xi32>

    %x = tt.load %xp : tensor<4096x!tt.ptr<f32>>
    %w = tt.load %wp : tensor<4096x!tt.ptr<f32>>

    %sq = arith.mulf %x, %x : tensor<4096xf32>
    %sum = "tt.reduce"(%sq) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<4096xf32>) -> f32

    %cols_f = arith.sitofp %cols : i32 to f32
    %mean = arith.divf %sum, %cols_f : f32
    %eps = arith.constant 1.0e-6 : f32
    %v = arith.addf %mean, %eps : f32
    %inv = math.rsqrt %v : f32
    %inv_sp = tt.splat %inv : f32 -> tensor<4096xf32>
    %xn = arith.mulf %x, %inv_sp : tensor<4096xf32>
    %y = arith.mulf %xn, %w : tensor<4096xf32>
    tt.store %yp, %y : tensor<4096x!tt.ptr<f32>>
    tt.return
  }
}

// CHECK-DAG: hexagon.schedule = "row_parallel"
// CHECK-DAG: row_bundle_worker
// CHECK-DAG: s_rsqrt_f32
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
