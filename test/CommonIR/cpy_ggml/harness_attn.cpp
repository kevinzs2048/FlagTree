// Pure C++ host program: loads the AOT CPY library (no Python/torch/Triton), runs paged decode,
// compares bit-for-bit with the JIT output, then times it.
#include "cpyattn.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)
static std::vector<char> rd(const char* d, const char* n) {
  char p[512]; snprintf(p, sizeof p, "%s/%s.bin", d, n); FILE* f = fopen(p, "rb"); fseek(f, 0, SEEK_END);
  long s = ftell(f); fseek(f, 0, SEEK_SET); std::vector<char> b(s); fread(b.data(), 1, s, f); fclose(f); return b; }
static void* up(const std::vector<char>& b) { void* p; CK(hipMalloc(&p, b.size())); CK(hipMemcpy(p, b.data(), b.size(), hipMemcpyHostToDevice)); return p; }
int main(int argc, char** argv) {
  const char* d = argv[1];
  int B, HKV, G, bts, sp, ns; double scl;
  FILE* m = fopen((std::string(d) + "/meta.txt").c_str(), "r"); fscanf(m, "%d %d %d %d %d %d %lf", &B, &HKV, &G, &bts, &sp, &ns, &scl); fclose(m);
  auto q = rd(d, "q"), k = rd(d, "k"), v = rd(d, "v"), bt = rd(d, "bt"), sl = rd(d, "sl"), ref = rd(d, "out");
  void *dq = up(q), *dk = up(k), *dv = up(v), *dbt = up(bt), *dsl = up(sl), *dout;
  CK(hipMalloc(&dout, ref.size()));
  PagedCfg cfg{};
  const int D = 128;
  CK(hipMalloc(&cfg.part_o, (size_t)B * HKV * ns * G * D * 4)); CK(hipMalloc(&cfg.part_ml, (size_t)B * HKV * ns * 2 * G * 4));
  CK(hipMalloc(&cfg.counters, B * HKV * 4)); CK(hipMemset(cfg.counters, 0, B * HKV * 4));
  cfg.bt_stride = bts; cfg.split_pages = sp; cfg.max_splits = ns; cfg.scale_log2 = (float)scl;
  PagedCfg* dcfg; CK(hipMalloc(&dcfg, sizeof cfg)); CK(hipMemcpy(dcfg, &cfg, sizeof cfg, hipMemcpyHostToDevice));
  auto launch = [&] { return (G == 4 ? cpyattn_paged_decode_bf16_g4 : cpyattn_paged_decode_bf16_g8)(0, HKV, ns, B, dcfg, dq, dk, dv, dbt, dsl, dout); };
  for (int rep = 0; rep < 3; rep++) {
    CK(hipMemset(dout, 0xff, ref.size())); CK(launch()); CK(hipDeviceSynchronize());
    std::vector<char> o(ref.size()); CK(hipMemcpy(o.data(), dout, o.size(), hipMemcpyDeviceToHost));
    printf("rep %d: output %s JIT output (%zu bytes)\n", rep, memcmp(o.data(), ref.data(), o.size()) ? "DIFFERS from" : "bit-identical to", o.size());
  }
  hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
  for (int i = 0; i < 20; i++) CK(launch());
  CK(hipEventRecord(a)); for (int i = 0; i < 200; i++) CK(launch()); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
  float ms; CK(hipEventElapsedTime(&ms, a, b)); printf("AOT C++ launch: %.2f us/call (stream, incl. launch overhead)\n", ms * 1000 / 200);
  return 0;
}
