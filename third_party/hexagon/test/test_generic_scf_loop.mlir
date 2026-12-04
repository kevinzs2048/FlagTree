// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

// Phase 5B: Generic Composable scf.for Tile-Loop Lowering (ZERO hardcoded op template!)
// Compiles arbitrary multi-slice fused loop: Y[j] = sum_{k=0}^{K-1} (silu(X[k,j]) * W[k,j]) + B[j]
module {
  tt.func public @generic_silu_weighted_sum(
      %x_ptr: !tt.ptr<f32>,
      %w_ptr: !tt.ptr<f32>,
      %b_ptr: !tt.ptr<f32>,
      %y_ptr: !tt.ptr<f32>,
      %k_slices: i32, %cols: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<32xf32>
    %one = arith.constant dense<1.000000e+00> : tensor<32xf32>

    %acc_final = scf.for %k = %c0 to %k_slices step %c1 iter_args(%acc = %zero) -> (tensor<32xf32>) : i32 {
      %x_buf = tile.alloc {space = 10 : i64, shape = [32], dtype = f32, policy = 0 : i64, comment = "slice_x"} : <[32], f32, sram>
      %w_buf = tile.alloc {space = 10 : i64, shape = [32], dtype = f32, policy = 0 : i64, comment = "slice_w"} : <[32], f32, sram>
      tile.copy %x_ptr -> %x_buf {engine = 7 : i64, comment = "udma_x"} : !tt.ptr<f32>, !tile.buf<[32], f32, sram>
      tile.copy %w_ptr -> %w_buf {engine = 7 : i64, comment = "udma_w"} : !tt.ptr<f32>, !tile.buf<[32], f32, sram>
      %x = tile.to_tensor %x_buf : <[32], f32, sram> -> tensor<32xf32>
      %w = tile.to_tensor %w_buf : <[32], f32, sram> -> tensor<32xf32>
      %nx = arith.negf %x : tensor<32xf32>
      %ex = math.exp %nx : tensor<32xf32>
      %den = arith.addf %one, %ex : tensor<32xf32>
      %sig = arith.divf %one, %den : tensor<32xf32>
      %silu = arith.mulf %x, %sig : tensor<32xf32>
      %prod = arith.mulf %silu, %w : tensor<32xf32>
      %acc_next = arith.addf %acc, %prod : tensor<32xf32>
      scf.yield %acc_next : tensor<32xf32>
    }

    %b_buf = tile.alloc {space = 10 : i64, shape = [32], dtype = f32, policy = 0 : i64, comment = "bias"} : <[32], f32, sram>
    %out_buf = tile.alloc {space = 10 : i64, shape = [32], dtype = f32, policy = 0 : i64, comment = "out"} : <[32], f32, sram>
    tile.copy %b_ptr -> %b_buf {engine = 7 : i64, comment = "udma_b"} : !tt.ptr<f32>, !tile.buf<[32], f32, sram>
    %b = tile.to_tensor %b_buf : <[32], f32, sram> -> tensor<32xf32>
    %out = arith.addf %acc_final, %b : tensor<32xf32>
    tile.store_tensor %out -> %out_buf : tensor<32xf32>, <[32], f32, sram>
    tile.copy %out_buf -> %y_ptr {engine = 8 : i64, comment = "udma_out"} : !tile.buf<[32], f32, sram>, !tt.ptr<f32>
    tt.return
  }
}

// CHECK-DAG: Generic Composable scf.for Tile-Loop Kernel: generic_silu_weighted_sum
// CHECK-DAG: for (uint32_t k = 0; k < K; ++k)
// CHECK-DAG: ft_hx::v_exp_sf_n<4>
// CHECK-DAG: ft_hx::v_rcp_sf_n<4>
// CHECK-DAG: ft_hx::v_store_nt
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
// CHECK-NOT: hexkl
