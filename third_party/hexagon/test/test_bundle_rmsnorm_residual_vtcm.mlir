// RUN: %opt %s --tile-lower-structs="keep-for-c-emit=true" --hexagon-bundle-vtcm-handoff="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

// Multi-Op CommonIR Bundle (RMSNorm -> Residual) with:
//   1. Chip-neutral CommonIR aliases (space=10 sram, engine=7 dma_in, engine=8 dma_out, PIPE_DMA_IN)
//   2. PR #1421 !tile.struct<{base: !tt.ptr<f32>:0, ...}> preserved via keep-for-c-emit
//   3. Cross-op VTCM handoff (`lifetime = 1 : i64` loop_carried, 0 intermediate DDR round-trip!)

!TensorView = !tile.struct<{
  base: !tt.ptr<f32>:0,
  shape: !tile.array<i32, 4>:8,
  stride: !tile.array<i32, 4>:24,
  ndim: i32:40
}, size = 48, align = 8>

!BundleDesc = !tile.struct<{
  x_view: !TensorView:0,
  eps: f32:48,
  mode: i32:52,
  iters: i32:56,
  rows_done: i32:60,
  elapsed_us: i32:64
}, size = 72, align = 8>

module attributes {hexagon.bundle} {
  tt.func public @stage0_rmsnorm(
      %x_unused: !tt.ptr<f32>,
      %w_ptr: !tt.ptr<f32>,
      %r_ptr: !tt.ptr<f32>,
      %y_ptr: !tt.ptr<f32>,
      %desc: !tt.ptr<!BundleDesc>) attributes {hexagon.bundle_order = 0 : i64, hexagon.schedule = "row_parallel"} {
    %xv_p = tile.struct_gep %desc, "x_view" : !tt.ptr<!BundleDesc> -> !tt.ptr<!TensorView>
    %xb_p = tile.struct_gep %xv_p, "base" : !tt.ptr<!TensorView> -> !tt.ptr<!tt.ptr<f32>>
    %x_ptr = tt.load %xb_p : !tt.ptr<!tt.ptr<f32>>
    %eps_p = tile.struct_gep %desc, "eps" : !tt.ptr<!BundleDesc> -> !tt.ptr<f32>
    %eps = tt.load %eps_p : !tt.ptr<f32>
    %sh_p = tile.struct_gep %xv_p, "shape" : !tt.ptr<!TensorView> -> !tt.ptr<!tile.array<i32, 4>>
    %c1_i32 = arith.constant 1 : i32
    %cols_p = tile.array_gep %sh_p, %c1_i32 : !tt.ptr<!tile.array<i32, 4>>, i32 -> !tt.ptr<i32>
    %cols_i = tt.load %cols_p : !tt.ptr<i32>
    %cols_f = arith.sitofp %cols_i : i32 to f32

    %bx = tile.alloc {space = 10 : i64, shape = [4096], dtype = f32, policy = 1 : i64} : !tile.buf<[4096], f32, sram>
    %bw = tile.alloc {space = 10 : i64, shape = [4096], dtype = f32, policy = 0 : i64, comment = "weight_rms"} : !tile.buf<[4096], f32, sram>
    %bh = tile.alloc {space = 10 : i64, shape = [4096], dtype = f32, policy = 0 : i64, lifetime = 1 : i64, comment = "rms_to_res"} : !tile.buf<[4096], f32, sram>

    tile.copy %x_ptr -> %bx {engine = 7 : i64} : !tt.ptr<f32>, !tile.buf<[4096], f32, sram>
    tile.copy %w_ptr -> %bw {engine = 7 : i64} : !tt.ptr<f32>, !tile.buf<[4096], f32, sram>
    tile.set_flag [PIPE_DMA_IN, PIPE_VECTOR, EVENT_ID0]
    tile.wait_flag [PIPE_DMA_IN, PIPE_VECTOR, EVENT_ID0]

    %tx = tile.to_tensor %bx : !tile.buf<[4096], f32, sram> -> tensor<4096xf32>
    %tw = tile.to_tensor %bw : !tile.buf<[4096], f32, sram> -> tensor<4096xf32>

    %x2 = arith.mulf %tx, %tx : tensor<4096xf32>
    %sum = "tt.reduce"(%x2) <{axis = 0 : i32}> ({
    ^bb0(%u: f32, %v: f32):
      %s = arith.addf %u, %v : f32
      tt.reduce.return %s : f32
    }) : (tensor<4096xf32>) -> f32
    %mean = arith.divf %sum, %cols_f : f32
    %ms_eps = arith.addf %mean, %eps : f32
    %inv = math.rsqrt %ms_eps : f32
    %inv_bc = tt.splat %inv : f32 -> tensor<4096xf32>
    %xn = arith.mulf %tx, %inv_bc : tensor<4096xf32>
    %out = arith.mulf %xn, %tw : tensor<4096xf32>

    tile.store_tensor %out -> %bh : tensor<4096xf32>, !tile.buf<[4096], f32, sram>
    tt.return
  }

  tt.func public @stage1_residual(
      %x_unused: !tt.ptr<f32>,
      %w_ptr: !tt.ptr<f32>,
      %r_ptr: !tt.ptr<f32>,
      %y_ptr: !tt.ptr<f32>,
      %desc: !tt.ptr<!BundleDesc>) attributes {hexagon.bundle_order = 1 : i64, hexagon.schedule = "row_parallel"} {
    %bh = tile.alloc {space = 10 : i64, shape = [4096], dtype = f32, policy = 0 : i64, lifetime = 1 : i64, comment = "rms_to_res"} : !tile.buf<[4096], f32, sram>
    %br = tile.alloc {space = 10 : i64, shape = [4096], dtype = f32, policy = 1 : i64} : !tile.buf<[4096], f32, sram>
    %by = tile.alloc {space = 10 : i64, shape = [4096], dtype = f32, policy = 1 : i64} : !tile.buf<[4096], f32, sram>

    tile.copy %r_ptr -> %br {engine = 7 : i64} : !tt.ptr<f32>, !tile.buf<[4096], f32, sram>
    %th = tile.to_tensor %bh : !tile.buf<[4096], f32, sram> -> tensor<4096xf32>
    %tr = tile.to_tensor %br : !tile.buf<[4096], f32, sram> -> tensor<4096xf32>
    %ty = arith.addf %th, %tr : tensor<4096xf32>
    tile.store_tensor %ty -> %by : tensor<4096xf32>, !tile.buf<[4096], f32, sram>
    tile.copy %by -> %y_ptr {engine = 8 : i64} : !tile.buf<[4096], f32, sram>, !tt.ptr<f32>
    tt.return
  }
}

// CHECK-DAG: hexagon.bundled
// CHECK-DAG: hexagon.bundle_handoff_count = 1
// CHECK-DAG: struct alignas(8) FtStruct_0
// CHECK-DAG: static_assert(sizeof(FtStruct_0) == 48
// CHECK-DAG: static_assert(sizeof(FtStruct_1) == 72
// CHECK-DAG: relocate_ptr<float>
// CHECK-DAG: vtcm_handoff_0
// CHECK-DAG: stage_0_row
// CHECK-DAG: stage_1_row
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
