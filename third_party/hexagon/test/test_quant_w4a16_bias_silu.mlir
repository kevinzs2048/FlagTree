// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

// Phase 3-#2: CommonIR W4A16 (INT4) Quantized MatMul + Compiler-Gen Fused Bias+SiLU Epilogue
module {
  tt.func public @quant_w4a16_bias_silu(
      %x_ptr: !tt.ptr<f32>,
      %wq_ptr: !tt.ptr<i8>,
      %ws_ptr: !tt.ptr<f16>,
      %bias_ptr: !tt.ptr<f32>,
      %y_ptr: !tt.ptr<f32>,
      %m: i32, %n: i32, %k: i32) attributes {hexagon.quant_mode = "w4a16"} {
    %x_buf = tile.alloc {space = 10 : i64, shape = [32, 32], dtype = f32, policy = 0 : i64, comment = "act_x"} : <[32, 32], f32, sram>
    %w_buf = tile.alloc {space = 10 : i64, shape = [32, 32], dtype = i8, policy = 1 : i64, comment = "w_w4a16"} : <[32, 32], i8, sram>
    %s_buf = tile.alloc {space = 10 : i64, shape = [32], dtype = f16, policy = 1 : i64, comment = "w_scale"} : <[32], f16, sram>
    %b_buf = tile.alloc {space = 10 : i64, shape = [32], dtype = f32, policy = 0 : i64, comment = "bias"} : <[32], f32, sram>
    %acc_buf = tile.alloc {space = 10 : i64, shape = [32, 32], dtype = f32, policy = 0 : i64, comment = "acc"} : <[32, 32], f32, sram>
    %out_buf = tile.alloc {space = 10 : i64, shape = [32, 32], dtype = f32, policy = 0 : i64, comment = "out"} : <[32, 32], f32, sram>

    tile.copy %x_ptr -> %x_buf {engine = 7 : i64, comment = "udma_x"} : !tt.ptr<f32>, !tile.buf<[32, 32], f32, sram>
    tile.copy %wq_ptr -> %w_buf {engine = 7 : i64, comment = "udma_wq"} : !tt.ptr<i8>, !tile.buf<[32, 32], i8, sram>
    tile.copy %ws_ptr -> %s_buf {engine = 7 : i64, comment = "udma_ws"} : !tt.ptr<f16>, !tile.buf<[32], f16, sram>
    tile.copy %bias_ptr -> %b_buf {engine = 7 : i64, comment = "udma_b"} : !tt.ptr<f32>, !tile.buf<[32], f32, sram>

    tile.cube_launch a(%x_buf) b(%w_buf) acc(%acc_buf) stage_a(%x_buf) stage_b(%w_buf) dst(%y_ptr) {
        init, mma = "32x32x32_f32_i8_i4", comment = "vrmpy_w4a16"
    } : (!tile.buf<[32, 32], f32, sram>, !tile.buf<[32, 32], i8, sram>, !tile.buf<[32, 32], f32, sram>,
         !tile.buf<[32, 32], f32, sram>, !tile.buf<[32, 32], i8, sram>, <f32>)
    tile.cube_wait

    %acc = tile.to_tensor %acc_buf : <[32, 32], f32, sram> -> tensor<32x32xf32>
    %bias = tile.to_tensor %b_buf : <[32], f32, sram> -> tensor<32xf32>
    %b_exp = tt.expand_dims %bias {axis = 0 : i32} : tensor<32xf32> -> tensor<1x32xf32>
    %b_bc = tt.broadcast %b_exp : tensor<1x32xf32> -> tensor<32x32xf32>
    %x = arith.addf %acc, %b_bc : tensor<32x32xf32>
    %nx = arith.negf %x : tensor<32x32xf32>
    %e = math.exp %nx : tensor<32x32xf32>
    %one = arith.constant dense<1.0> : tensor<32x32xf32>
    %denom = arith.addf %one, %e : tensor<32x32xf32>
    %out = arith.divf %x, %denom : tensor<32x32xf32>
    tile.store_tensor %out -> %out_buf : tensor<32x32xf32>, <[32, 32], f32, sram>
    tile.copy %out_buf -> %y_ptr {engine = 8 : i64, comment = "udma_out"} : !tile.buf<[32, 32], f32, sram>, !tt.ptr<f32>
    tt.return
  }
}

// CHECK-DAG: W4A16 (INT4 nibble + vrmpy_VubRb)
// CHECK-DAG: Q6_Vw_vrmpyacc_VwVubRb
// CHECK-DAG: v_exp_sf_n<4>
// CHECK-DAG: v_rcp_sf_n<4>
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
// CHECK-NOT: hexkl
