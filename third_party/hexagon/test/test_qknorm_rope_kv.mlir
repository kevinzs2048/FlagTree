// RUN: %opt %s --triton-to-hexagon-commonir="target=v73-noieee" --commonir-to-hexagon-c="target=v73-noieee" | %FileCheck %s

// Phase 4-#2: CommonIR Fused QK-Norm + NeoX RoPE + KV-Cache Append
module {
  tt.func public @qknorm_rope_kv(
      %qin: !tt.ptr<f32>, %kin: !tt.ptr<f32>, %vin: !tt.ptr<f32>,
      %qw: !tt.ptr<f32>, %kw: !tt.ptr<f32>,
      %cos: !tt.ptr<f32>, %sin: !tt.ptr<f32>,
      %qo32: !tt.ptr<f32>, %qo16: !tt.ptr<f16>,
      %kc: !tt.ptr<f16>, %vc: !tt.ptr<f16>)
      attributes {hexagon.schedule = "qknorm_rope_kv"} {
    %qb = tile.alloc {space = 10 : i64, shape = [128], dtype = f32, policy = 0 : i64, comment = "q_head"} : <[128], f32, sram>
    tile.copy %qin -> %qb {engine = 7 : i64} : !tt.ptr<f32>, !tile.buf<[128], f32, sram>
    tile.copy %qb -> %qo32 {engine = 8 : i64} : !tile.buf<[128], f32, sram>, !tt.ptr<f32>
    tt.return
  }
}

// CHECK-DAG: rmsnorm_rope_head
// CHECK-DAG: qknorm_rope_worker
// CHECK-DAG: v_signed_f32x2_to_f16
// CHECK-NOT: qurt_
// CHECK-NOT: HAP_
// CHECK-NOT: hexkl
