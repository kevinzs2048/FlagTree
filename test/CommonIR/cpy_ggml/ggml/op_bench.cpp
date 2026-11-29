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
        int64_t Hk = atoll(argv[2]), Hv = atoll(argv[3]), S = atoll(argv[4]), T = argc > 5 ? atoll(argv[5]) : 1;
        size_t sb = (size_t) S * S * Hv * 4;
        R = std::max<int>(1, (int) ((256ull << 20) / (2 * sb) + 1));
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hv, T, 1);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, 1);
        ggml_set_name(g, "gdn_gate");
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, 1);
        ggml_set_name(k, "gdn_k");
        ggml_set_name(b, "gdn_beta");
        for (auto * t : {q, k, v, g, b}) inputs.push_back(t);
        for (int r = 0; r < R; r++) {
            ggml_tensor * s0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, Hv, 1);
            inputs.push_back(s0);
            outs.push_back(ggml_gated_delta_net(ctx, q, k, v, g, b, s0, 1));
        }
        op_bytes = 2 * sb;
    } else if (op == "fap") {  // fap <n_q> <n_kv> <H> <Hkv> <D>: prefill attention, causal mask with n_kv - n_q past tokens
        int64_t nq = atoll(argv[2]), n_kv = atoll(argv[3]), H = atoll(argv[4]), Hkv = atoll(argv[5]), D = atoll(argv[6]);
        R = 3;
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, nq, H);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, nq);
        ggml_set_name(mask, "causal_mask");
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
        // causal FLOPs: 4 * D * H * sum_i (past + i + 1)
        const double past = (double) (n_kv - nq);
        op_bytes = (size_t) (4.0 * D * H * (nq * past + nq * (nq + 1) / 2.0) / 1e3);  // "GB/s" column = TFLOPS
    } else if (op == "sm") {  // sm <ncols> <nrows> <heads>: soft_max_ext(x*scale + mask), f16 mask [ncols, nrows]
        int64_t nc = atoll(argv[2]), nr = atoll(argv[3]), nh = atoll(argv[4]);
        size_t b = (size_t) nc * nr * nh * 4;
        R = std::max<int>(1, std::min<int>(1000, (int) ((256ull << 20) / (2 * b) + 1)));
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nc, nr);
        inputs.push_back(mask);
        for (int r = 0; r < R; r++) {
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc, nr, nh);
            inputs.push_back(x);
            outs.push_back(ggml_soft_max_ext(ctx, x, mask, 0.125f, 0.0f));
        }
        op_bytes = 2 * b;
    } else if (op == "gr") {  // gr <type> <ne00> <src rows> <n ids>: get_rows -> f32
        ggml_type t = !strcmp(argv[2], "f32") ? GGML_TYPE_F32 : !strcmp(argv[2], "f16") ? GGML_TYPE_F16 : parse_type(argv[2]);
        int64_t ne00 = atoll(argv[3]), nrows = atoll(argv[4]), nid = atoll(argv[5]);
        size_t rb = ggml_row_size(t, ne00) * nid + (size_t) ne00 * nid * 4;
        R = std::max<int>(1, std::min<int>(1000, (int) ((256ull << 20) / rb + 1)));
        // every copy allocates the whole source table: cap the total at 8 GiB
        R = std::max<int>(1, std::min<int>(R, (int) ((8ull << 30) / (ggml_row_size(t, ne00) * nrows))));
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nid);
        ggml_set_name(ids, "row_ids");
        inputs.push_back(ids);
        for (int r = 0; r < R; r++) {
            ggml_tensor * src = ggml_new_tensor_2d(ctx, t, ne00, nrows);
            inputs.push_back(src);
            outs.push_back(ggml_get_rows(ctx, src, ids));
        }
        op_bytes = rb;
    } else if (op == "rope") {  // rope <mode> <head_dim> <heads> <tokens> <n_dims>: f32, qwen35-like imrope sections
        int mode = atoi(argv[2]);
        int64_t hd = atoll(argv[3]), nh = atoll(argv[4]), nt = atoll(argv[5]), nd = atoll(argv[6]);
        size_t b = (size_t) hd * nh * nt * 4;
        R = std::max<int>(1, std::min<int>(1000, (int) ((256ull << 20) / (2 * b) + 1)));
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt * ((mode & 8) ? 4 : 1));
        ggml_set_name(pos, "row_ids");
        inputs.push_back(pos);
        int sections[4] = {11, 11, 10, 0};
        for (int r = 0; r < R; r++) {
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, nh, nt);
            inputs.push_back(x);
            outs.push_back((mode & 8) ? ggml_rope_multi(ctx, x, pos, nullptr, nd, sections, mode, 262144, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)
                                      : ggml_rope_ext(ctx, x, pos, nullptr, nd, mode, 262144, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f));
        }
        op_bytes = 2 * b;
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
        if (t->type == GGML_TYPE_I32) {
            int32_t * iv = (int32_t *) h.data();
            const int64_t lim = !strcmp(ggml_get_name(t), "row_ids") && op == "gr" ? atoll(argv[4]) : 100000;
            for (size_t i = 0; i < h.size() / 4; i++) iv[i] = (int32_t) (rng() % lim);
        } else if (t->type == GGML_TYPE_F16) {
            std::normal_distribution<float> nd;
            ggml_fp16_t * f = (ggml_fp16_t *) h.data();
            const bool is_mask = t->ne[1] == 1 && ggml_n_dims(t) <= 2;
            const bool causal = strcmp(ggml_get_name(t), "causal_mask") == 0;
            for (size_t i = 0; i < h.size() / 2; i++) {
                if (causal) {
                    const int64_t row = i / t->ne[0], col = i % t->ne[0], past = t->ne[0] - t->ne[1];
                    f[i] = ggml_fp32_to_fp16(col <= past + row ? 0.0f : -INFINITY);
                } else {
                    f[i] = ggml_fp32_to_fp16(is_mask ? 0.0f : nd(rng));
                }
            }
        } else if (t->type == GGML_TYPE_F32) {
            std::normal_distribution<float> nd;
            float * f = (float *) h.data();
            // GDN inputs as in the model: log decay <= 0, beta = sigmoid in (0, 1), k ~ unit norm per head
            const bool gate = strcmp(ggml_get_name(t), "gdn_gate") == 0;
            const bool beta = strcmp(ggml_get_name(t), "gdn_beta") == 0;
            const bool kk = strcmp(ggml_get_name(t), "gdn_k") == 0;
            const float ks = kk ? 1.0f / std::sqrt((float) t->ne[0]) : 1.0f;
            for (size_t i = 0; i < h.size() / 4; i++) {
                const float r = nd(rng);
                f[i] = gate ? -std::fabs(r) * 0.1f : beta ? 1.0f / (1.0f + std::exp(-r)) : r * ks;
            }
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
    std::string desc = op == "sm" ? (std::string("ncols=") + argv[2] + " rows=" + argv[3] + " heads=" + argv[4])
                     : op == "gr" ? (std::string(argv[2]) + " ne00=" + argv[3] + " src_rows=" + argv[4] + " ids=" + argv[5])
                     : op == "rope" ? (std::string("mode=") + argv[2] + " hd=" + argv[3] + " heads=" + argv[4] + " tok=" + argv[5] + " n_dims=" + argv[6])
                     : op == "gdn" && argc > 5 ? (std::string("Hk=") + argv[2] + " Hv=" + argv[3] + " S=" + argv[4] + " T=" + argv[5])
                     : op == "fap" ? (std::string("n_q=") + argv[2] + " n_kv=" + argv[3] + " H=" + argv[4] + " Hkv=" + argv[5] + " D=" + argv[6])
                     : op == "gdn" ? (std::string("Hk=") + argv[2] + " Hv=" + argv[3] + " S=" + argv[4])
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
