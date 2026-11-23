// REQUIRES: flagtree-common-ir
// RUN: triton-opt %s -split-input-file --tle-select-auto-shared-layout | FileCheck %s

// Placeholder layout emitted by tle.gpu.alloc(layout=None) on HIP targets.
#plain = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 1, isTranspose = true, warpsPerCTA = [2, 4]}>
#smem = #ttg.shared_memory

// A tagged rank-2 buffer whose only reader is a WMMA A operand gets the
// layout AMD's pipeliner composes for that operand; the tag is consumed.
// CHECK-DAG: #[[$A:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
// CHECK-LABEL: @operand_a
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #[[$A]], #smem, mutable>
// CHECK-NOT: tle.auto_shared_layout
// CHECK: ttg.local_store {{.*}} -> !ttg.memdesc<128x64xf16, #[[$A]], #smem, mutable>
// CHECK: ttg.local_load {{.*}} : !ttg.memdesc<128x64xf16, #[[$A]], #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1151", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @operand_a(%v: tensor<128x64xf16, #blocked>) -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>> {
    %buf = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    ttg.local_store %v, %buf : tensor<128x64xf16, #blocked> -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    %r = ttg.local_load %buf : !ttg.memdesc<128x64xf16, #plain, #smem, mutable> -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    tt.return %r : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
  }
}

// -----

#plain = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 1, isTranspose = true, warpsPerCTA = [2, 4]}>
#smem = #ttg.shared_memory

// The dot operand encoding is also found through one convert_layout (the form
// before remove-layout-conversions folds it into the local_load).
// CHECK-DAG: #[[$A2:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
// CHECK-LABEL: @through_convert
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #[[$A2]], #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1151", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @through_convert() -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>> {
    %buf = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    %l = ttg.local_load %buf : !ttg.memdesc<128x64xf16, #plain, #smem, mutable> -> tensor<128x64xf16, #blocked>
    %r = ttg.convert_layout %l : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    tt.return %r : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
  }
}

// -----

#plain3 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#plain = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 1, isTranspose = true, warpsPerCTA = [2, 4]}>
#smem = #ttg.shared_memory

// Multi-stage buffer: the rank-3 allocation and every slot view are retyped
// consistently, stage dimension slowest.
// CHECK-DAG: #[[$S3:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
// CHECK-DAG: #[[$S2:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
// CHECK-LABEL: @staged
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<2x128x64xf16, #[[$S3]], #smem, mutable>
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<128x64xf16, #[[$S2]], #smem, mutable>
// CHECK: ttg.local_load {{.*}} : !ttg.memdesc<128x64xf16, #[[$S2]], #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1151", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @staged(%i: i32) -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>> {
    %buf = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<2x128x64xf16, #plain3, #smem, mutable>
    %s = ttg.memdesc_index %buf[%i] : !ttg.memdesc<2x128x64xf16, #plain3, #smem, mutable> -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    %r = ttg.local_load %s : !ttg.memdesc<128x64xf16, #plain, #smem, mutable> -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    tt.return %r : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
  }
}

// -----

#plain = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 1, isTranspose = true, warpsPerCTA = [2, 4]}>
#smem = #ttg.shared_memory

// Not rewritten: no tag (explicit user layout), a non-dot reader, a view this
// pass does not model, and readers that disagree on the operand.
// CHECK-LABEL: @untouched
// CHECK-NOT: vec = 8
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
// CHECK: ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
// CHECK: ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
// CHECK: ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1151", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @untouched() {
    %explicit = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    %e = ttg.local_load %explicit : !ttg.memdesc<128x64xf16, #plain, #smem, mutable> -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %elementwise = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    %w = ttg.local_load %elementwise : !ttg.memdesc<128x64xf16, #plain, #smem, mutable> -> tensor<128x64xf16, #blocked>
    %transposed = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    %t = ttg.memdesc_trans %transposed {order = array<i32: 1, 0>} : !ttg.memdesc<128x64xf16, #plain, #smem, mutable> -> !ttg.memdesc<64x128xf16, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>, #smem, mutable>
    %both = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<64x64xf16, #plain, #smem, mutable>
    %b0 = ttg.local_load %both : !ttg.memdesc<64x64xf16, #plain, #smem, mutable> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %b1 = ttg.local_load %both : !ttg.memdesc<64x64xf16, #plain, #smem, mutable> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    tt.return
  }
}

// -----

#plain = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 1, isTranspose = true, warpsPerCTA = [2, 4]}>
#smem = #ttg.shared_memory

// Subslices: a 64-row slice of a 128-row buffer stays legal under the selected
// 8-row swizzle and is rewritten. An 8-row slice of a 64x128 buffer would split
// the swizzle pattern selected for that view, which the memdesc_subslice
// verifier rejects, so that buffer keeps its placeholder (and its tag).
// CHECK-DAG: #[[$SW:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
// CHECK-LABEL: @subslices
// CHECK: %[[ROWS:.*]] = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #[[$SW]], #smem, mutable>
// CHECK: ttg.memdesc_subslice %[[ROWS]][64, 0] : !ttg.memdesc<128x64xf16, #[[$SW]], #smem, mutable> -> !ttg.memdesc<64x64xf16, #[[$SW]], #smem, mutable, 128x64>
// CHECK: ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
// CHECK: ttg.memdesc_subslice {{.*}}[8, 0] : !ttg.memdesc<64x128xf16, #shared1, #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1151", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @subslices() {
    %rows = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<128x64xf16, #plain, #smem, mutable>
    %r = ttg.memdesc_subslice %rows[64, 0] : !ttg.memdesc<128x64xf16, #plain, #smem, mutable> -> !ttg.memdesc<64x64xf16, #plain, #smem, mutable, 128x64>
    %r0 = ttg.local_load %r : !ttg.memdesc<64x64xf16, #plain, #smem, mutable, 128x64> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %thin = ttg.local_alloc {tle.auto_shared_layout} : () -> !ttg.memdesc<64x128xf16, #plain, #smem, mutable>
    %t = ttg.memdesc_subslice %thin[8, 0] : !ttg.memdesc<64x128xf16, #plain, #smem, mutable> -> !ttg.memdesc<8x128xf16, #plain, #smem, mutable, 64x128>
    %t0 = ttg.local_load %t : !ttg.memdesc<8x128xf16, #plain, #smem, mutable, 64x128> -> tensor<8x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    tt.return
  }
}
