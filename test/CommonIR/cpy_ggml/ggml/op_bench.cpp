// Cold-cache single-op benchmark through the ggml public API (ROCm backend).
// One graph = R independent copies of the op on distinct weight buffers (R * bytes >= 256 MiB),
// so every op reads its weights from DRAM, not from the 32 MiB MALL. The same binary measures
// ggml's kernels (GGML_CPY_OPS unset) and the CPY kernels (GGML_CPY_OPS=...), same dispatch path.
//   op_bench gemv <type> <N> <K> | rms <ncols> <nrows> <mul 0/1>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static ggml_type parse_type(const char * s) {
    if (!strcmp(s, "iq4_xs")) return GGML_TYPE_IQ4_XS;
    if (!strcmp(s, "q4_0")) return GGML_TYPE_Q4_0;
    if (!strcmp(s, "q8_0")) return GGML_TYPE_Q8_0;
    if (!strcmp(s, "q4_k")) return GGML_TYPE_Q4_K;
    fprintf(stderr, "type?\n"); exit(1);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage\n"); return 1; }
    std::string op = argv[1];
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    ggml_init_params ip = {ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> inputs, outs;
    size_t op_bytes = 0;
    int R = 1;
    std::mt19937 rng(1);
    if (op == "gemv") {
        ggml_type t = parse_type(argv[2]);
        int64_t N = atoll(argv[3]), K = atoll(argv[4]);
        size_t wbytes = ggml_row_size(t, K) * N;
        R = std::max<int>(1, (int) ((256ull << 20) / wbytes + 1));
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        inputs.push_back(x);
        for (int r = 0; r < R; r++) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, t, K, N);
            inputs.push_back(w);
            outs.push_back(ggml_mul_mat(ctx, w, x));
        }
        op_bytes = wbytes;
    } else if (op == "gemm") {  // gemm <type> <N> <K> <M tokens>: prefill mul_mat (ggml: quantize_q8_1 + mmq)
        ggml_type t = parse_type(argv[2]);
        int64_t N = atoll(argv[3]), K = atoll(argv[4]), Mt = atoll(argv[5]);
        size_t wbytes = ggml_row_size(t, K) * N;
        R = std::max<int>(1, (int) ((128ull << 20) / wbytes + 1));
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, Mt);
        inputs.push_back(x);
        for (int r = 0; r < R; r++) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, t, K, N);
            inputs.push_back(w);
            outs.push_back(ggml_mul_mat(ctx, w, x));
        }
        op_bytes = (size_t) (2.0 * N * K * Mt / 1e3);  // reported "GB/s" column = TOPS for gemm
    } else if (op == "gdn") {  // gdn <Hk> <Hv> <S>: gated delta net, one token, scalar gate
        int64_t Hk = atoll(argv[2]), Hv = atoll(argv[3]), S = atoll(argv[4]);
        size_t sb = (size_t) S * S * Hv * 4;
        R = std::max<int>(1, (int) ((256ull << 20) / (2 * sb) + 1));
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, 1, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, 1, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hv, 1, 1);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, 1, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, 1, 1);
        for (auto * t : {q, k, v, g, b}) inputs.push_back(t);
        for (int r = 0; r < R; r++) {
            ggml_tensor * s0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, Hv, 1);
            inputs.push_back(s0);
            outs.push_back(ggml_gated_delta_net(ctx, q, k, v, g, b, s0, 1));
        }
        op_bytes = 2 * sb;
    } else if (op == "fa") {  // fa <n_kv> <H> <Hkv> <D>: decode attention, f16 KV cache layout [D*Hkv, n_kv]
        int64_t n_kv = atoll(argv[2]), H = atoll(argv[3]), Hkv = atoll(argv[4]), D = atoll(argv[5]);
        size_t kvb = 2 * (size_t) n_kv * Hkv * D * 2;
        R = std::max<int>(1, (int) ((256ull << 20) / kvb + 1));
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, H);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
        inputs.push_back(q);
        inputs.push_back(mask);
        for (int r = 0; r < R; r++) {
            ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * Hkv, n_kv);
            ggml_tensor * vc = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D * Hkv, n_kv);
            inputs.push_back(kc);
            inputs.push_back(vc);
            ggml_tensor * k = ggml_view_3d(ctx, kc, D, n_kv, Hkv, kc->nb[1], D * 2, 0);
            ggml_tensor * v = ggml_view_3d(ctx, vc, D, n_kv, Hkv, vc->nb[1], D * 2, 0);
            outs.push_back(ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / sqrtf((float) D), 0.0f, 0.0f));
        }
        op_bytes = kvb;
    } else if (op == "rms") {
        int64_t nc = atoll(argv[2]), nr = atoll(argv[3]);
        bool mul = atoi(argv[4]);
        size_t b = nc * nr * 4;
        R = std::max<int>(1, (int) ((256ull << 20) / (2 * b) + 1));
        R = std::min(R, 1000);
        ggml_tensor * wt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nc);
        inputs.push_back(wt);
        for (int r = 0; r < R; r++) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, nr);
            inputs.push_back(x);
            ggml_tensor * y = ggml_rms_norm(ctx, x, 1e-6f);
            outs.push_back(mul ? ggml_mul(ctx, y, wt) : y);
        }
        op_bytes = 2 * b;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    for (auto * o : outs) ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    // fill inputs: f32 ~ N(0,1); quantized = random bytes with fp16 scales ~ N(0, 0.02)
    for (auto * t : inputs) {
        std::vector<uint8_t> h(ggml_nbytes(t));
        if (t->type == GGML_TYPE_F16) {
            std::normal_distribution<float> nd;
            ggml_fp16_t * f = (ggml_fp16_t *) h.data();
            const bool is_mask = t->ne[1] == 1 && ggml_n_dims(t) <= 2;
            for (size_t i = 0; i < h.size() / 2; i++) f[i] = ggml_fp32_to_fp16(is_mask ? 0.0f : nd(rng));
        } else if (t->type == GGML_TYPE_F32) {
            std::normal_distribution<float> nd;
            float * f = (float *) h.data();
            for (size_t i = 0; i < h.size() / 4; i++) f[i] = nd(rng);
        } else {
            for (auto & c : h) c = (uint8_t) rng();
            const size_t bs = ggml_type_size(t->type);
            std::normal_distribution<float> nd(0.f, 0.02f);
            for (size_t o = 0; o < h.size(); o += bs) {
                ggml_fp16_t d = ggml_fp32_to_fp16(nd(rng));
                memcpy(&h[o], &d, 2);  // d is the first field of q4_0 / q8_0 / iq4_xs / q4_K blocks
            }
        }
        ggml_backend_tensor_set(t, h.data(), 0, h.size());
    }
    for (int i = 0; i < 3; i++) ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    std::vector<double> ts;
    for (int it = 0; it < 7; it++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int k = 0; k < 5; k++) ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        auto t1 = std::chrono::high_resolution_clock::now();
        ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (5.0 * R));
    }
    std::sort(ts.begin(), ts.end());
    const double us = ts[ts.size() / 2];
    // checksum of the first output (to compare ggml vs CPY numerically)
    std::vector<float> o0(ggml_nelements(outs[0]));
    ggml_backend_tensor_get(outs[0], o0.data(), 0, o0.size() * 4);
    double cs = 0, mx = 0;
    for (float v : o0) { cs += v; mx = std::max(mx, (double) std::fabs(v)); }
    const char * mode = getenv("GGML_CPY_OPS");
    std::string desc = op == "gdn" ? (std::string("Hk=") + argv[2] + " Hv=" + argv[3] + " S=" + argv[4])
                     : op == "gemm" ? (std::string(argv[2]) + " N=" + argv[3] + " K=" + argv[4] + " M=" + argv[5])
                     : op == "gemv" ? (std::string(argv[2]) + " N=" + argv[3] + " K=" + argv[4])
                     : op == "fa" ? (std::string("n_kv=") + argv[2] + " H=" + argv[3] + " Hkv=" + argv[4] + " D=" + argv[5])
                     : (std::string("ncols=") + argv[2] + " nrows=" + argv[3] + " mul=" + argv[4]);
    printf("%s %s ops/graph=%d  %.2f us/op  %.1f GB/s  checksum=%.6e maxabs=%.4e  [%s]\n", op.c_str(), desc.c_str(),
           R, us, op_bytes / us / 1e3, cs, mx, mode && *mode ? mode : "ggml");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}
