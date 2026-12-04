/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * FlagTree Hexagon Decoupled Runtime Library (Layer 1: libflagtree_hexagon_rt.so).
 *
 * OWNS 100% OF OS/PLATFORM DEPENDENCIES:
 *   - QuRT persistent 4-HVX-thread pool (spin-then-futex, zero coroutine)
 *   - QuRT persistent 5th dedicated HMX worker thread (true HVX || HMX async overlap!)
 *   - HAP power voting (DCVS v3 MAX, HVX, HMX_v2 MAX)
 *   - HAP compute_resource VTCM (up to 8 MB single-page) + HMX lease/lock
 *   - HAP_mmap_get / HAP_mmap_put dmabuf mapping + cache maintenance
 *   - dlopen/dlsym static operator cache (loads Layer 2 pure-ISA operator .so!)
 *
 * Layer 2 compiler-generated operator .so files NEVER call qurt_* or HAP_*!
 */

#include "hexagon_rt_abi.h"

#include <dlfcn.h>
#include <string.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "qurt.h"
#include "qurt_memory.h"
#include "qurt_hvx.h"

namespace {

#ifndef FLAGTREE_RT_NUM_HVX_THREADS
#define FLAGTREE_RT_NUM_HVX_THREADS 4u
#endif

constexpr uint32_t kNumHvxThreads = FLAGTREE_RT_NUM_HVX_THREADS;
constexpr uint32_t kNumHvxWorkers = kNumHvxThreads - 1u;
constexpr uint32_t kStackBytes = 64u * 1024u;
constexpr uint64_t kSpinTicks = 5760ull; // ~300 us @ 19.2 MHz QTimer

// ============================================================================
// 1. Power / Clock Control (DCVS v3 MAX + HVX + HMX_v2 MAX)
// ============================================================================
unsigned g_power_client = 0;
int g_turbo_voted = 0;
int g_hmx_voted = 0;

int power_vote_turbo() {
    if (g_turbo_voted) return 0;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set(&g_power_client, &req)) return -1;

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = TRUE;
    if (HAP_power_set(&g_power_client, &req)) return -2;

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set(&g_power_client, &req);
    g_turbo_voted = 1;
    return 0;
}

int power_vote_hmx() {
    if (g_hmx_voted) return 0;
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power = TRUE;
    req.hmx_v2.power_up = TRUE;
    req.hmx_v2.set_clock = TRUE;
    req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.min_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    if (HAP_power_set(&g_power_client, &req)) {
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HMX;
        req.hmx.power_up = TRUE;
        if (HAP_power_set(&g_power_client, &req)) return -1;
    }
    g_hmx_voted = 1;
    return 0;
}

// ============================================================================
// 2. Persistent 4-HVX-Thread Pool
// ============================================================================
struct HvxPoolState {
    FlagTreeThreadFn fn;
    void *ctx;
    alignas(8) unsigned generation;
    unsigned remaining;
    unsigned sleeping;
    int started;
    unsigned created;
    int stop;
    qurt_thread_t threads[kNumHvxWorkers > 0 ? kNumHvxWorkers : 1];
};

HvxPoolState g_hvx_pool;
alignas(8) unsigned char g_hvx_stacks[kNumHvxWorkers > 0 ? kNumHvxWorkers : 1][kStackBytes];
FlagTreeUdmaChannel g_udma_channels[kNumHvxThreads];

void hvx_pool_worker(void *arg) {
    const uint32_t tid = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(arg));
    unsigned seen = 0;
    for (;;) {
        unsigned now = __atomic_load_n(&g_hvx_pool.generation, __ATOMIC_ACQUIRE);
        if (now == seen) {
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            while ((now = __atomic_load_n(&g_hvx_pool.generation, __ATOMIC_ACQUIRE)) == seen &&
                   HAP_perf_get_qtimer_count() - t0 < kSpinTicks) {
                __asm__ __volatile__("pause(#8)" ::: "memory");
            }
        }
        if (now == seen) {
            __atomic_fetch_add(&g_hvx_pool.sleeping, 1u, __ATOMIC_SEQ_CST);
            qurt_futex_wait(&g_hvx_pool.generation, static_cast<int>(seen));
            __atomic_fetch_sub(&g_hvx_pool.sleeping, 1u, __ATOMIC_SEQ_CST);
            continue;
        }
        seen = now;
        if (__atomic_load_n(&g_hvx_pool.stop, __ATOMIC_ACQUIRE)) qurt_thread_exit(0);
        int hvx_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
        g_hvx_pool.fn(g_hvx_pool.ctx, tid, kNumHvxThreads);
        if (hvx_rc == 0) qurt_hvx_unlock();
        __atomic_fetch_sub(&g_hvx_pool.remaining, 1u, __ATOMIC_RELEASE);
    }
}

bool hvx_pool_ensure_started() {
    if (g_hvx_pool.started) return g_hvx_pool.started > 0;
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > 254) prio = 254;
    for (uint32_t i = 0; i < kNumHvxWorkers; ++i) {
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, g_hvx_stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, kStackBytes);
        qurt_thread_attr_set_priority(&attr, static_cast<unsigned short>(prio));
        if (qurt_thread_create(&g_hvx_pool.threads[i], &attr, hvx_pool_worker,
                               reinterpret_cast<void *>(static_cast<uintptr_t>(i + 1u))) != QURT_EOK) {
            g_hvx_pool.started = -1;
            return false;
        }
        ++g_hvx_pool.created;
    }
    g_hvx_pool.started = 1;
    return true;
}

void rt_parallel_for(void * /*impl*/, FlagTreeThreadFn fn, void *ctx) {
    if (!hvx_pool_ensure_started()) {
        int hvx_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
        for (uint32_t t = 0; t < kNumHvxThreads; ++t) fn(ctx, t, kNumHvxThreads);
        if (hvx_rc == 0) qurt_hvx_unlock();
        return;
    }
    g_hvx_pool.fn = fn;
    g_hvx_pool.ctx = ctx;
    __atomic_store_n(&g_hvx_pool.remaining, kNumHvxWorkers, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hvx_pool.generation, 1u, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_hvx_pool.sleeping, __ATOMIC_SEQ_CST)) {
        qurt_futex_wake(&g_hvx_pool.generation, static_cast<int>(kNumHvxWorkers));
    }
    int hvx_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    fn(ctx, 0u, kNumHvxThreads);
    if (hvx_rc == 0) qurt_hvx_unlock();
    while (__atomic_load_n(&g_hvx_pool.remaining, __ATOMIC_ACQUIRE)) {
        __asm__ __volatile__("pause(#16)" ::: "memory");
    }
}

// ============================================================================
// 3. Dedicated 5th Hardware Thread for Async HMX (True HVX || HMX Overlap!)
// ============================================================================
struct HmxWorkerState {
    FlagTreeHmxFn fn;
    void *ctx;
    alignas(8) unsigned generation;
    unsigned busy;
    unsigned sleeping;
    int started;
    int stop;
    qurt_thread_t thread;
};

HmxWorkerState g_hmx_worker;
alignas(8) unsigned char g_hmx_stack[kStackBytes];

void hmx_worker_entry(void * /*arg*/) {
    unsigned seen = 0;
    for (;;) {
        unsigned now = __atomic_load_n(&g_hmx_worker.generation, __ATOMIC_ACQUIRE);
        if (now == seen) {
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            while ((now = __atomic_load_n(&g_hmx_worker.generation, __ATOMIC_ACQUIRE)) == seen &&
                   HAP_perf_get_qtimer_count() - t0 < kSpinTicks) {
                __asm__ __volatile__("pause(#8)" ::: "memory");
            }
        }
        if (now == seen) {
            __atomic_fetch_add(&g_hmx_worker.sleeping, 1u, __ATOMIC_SEQ_CST);
            qurt_futex_wait(&g_hmx_worker.generation, static_cast<int>(seen));
            __atomic_fetch_sub(&g_hmx_worker.sleeping, 1u, __ATOMIC_SEQ_CST);
            continue;
        }
        seen = now;
        if (__atomic_load_n(&g_hmx_worker.stop, __ATOMIC_ACQUIRE)) qurt_thread_exit(0);
        // NOTE: Intentionally does NOT lock HVX so all 4 HVX threads remain free!
        g_hmx_worker.fn(g_hmx_worker.ctx);
        __atomic_store_n(&g_hmx_worker.busy, 0u, __ATOMIC_RELEASE);
    }
}

bool hmx_worker_ensure_started() {
    if (g_hmx_worker.started) return g_hmx_worker.started > 0;
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > 254) prio = 254;
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, g_hmx_stack);
    qurt_thread_attr_set_stack_size(&attr, kStackBytes);
    qurt_thread_attr_set_priority(&attr, static_cast<unsigned short>(prio));
    if (qurt_thread_create(&g_hmx_worker.thread, &attr, hmx_worker_entry, nullptr) != QURT_EOK) {
        g_hmx_worker.started = -1;
        return false;
    }
    g_hmx_worker.started = 1;
    return true;
}

void rt_hmx_submit(void * /*impl*/, FlagTreeHmxFn fn, void *ctx) {
    if (!hmx_worker_ensure_started()) {
        fn(ctx);
        return;
    }
    while (__atomic_load_n(&g_hmx_worker.busy, __ATOMIC_ACQUIRE)) {
        __asm__ __volatile__("pause(#8)" ::: "memory");
    }
    g_hmx_worker.fn = fn;
    g_hmx_worker.ctx = ctx;
    __atomic_store_n(&g_hmx_worker.busy, 1u, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hmx_worker.generation, 1u, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_hmx_worker.sleeping, __ATOMIC_SEQ_CST)) {
        qurt_futex_wake(&g_hmx_worker.generation, 1);
    }
}

void rt_hmx_wait(void * /*impl*/) {
    while (__atomic_load_n(&g_hmx_worker.busy, __ATOMIC_ACQUIRE)) {
        __asm__ __volatile__("pause(#8)" ::: "memory");
    }
}

// ============================================================================
// 4. VTCM + HMX Resource Lease Pool (Static BSS, ZERO malloc)
// ============================================================================
struct VtcmLeaseSlot {
    int in_use;
    unsigned ctx;
    uint8_t *ptr;
    uint32_t bytes;
    int has_hmx;
};
constexpr uint32_t kMaxVtcmLeases = 4u;
VtcmLeaseSlot g_vtcm_leases[kMaxVtcmLeases];

uint8_t *rt_vtcm_acquire(void * /*impl*/, uint32_t req_bytes, int need_hmx,
                         uint32_t *got_bytes, void **lease_handle) {
    if (got_bytes) *got_bytes = 0;
    if (lease_handle) *lease_handle = nullptr;

    VtcmLeaseSlot *slot = nullptr;
    for (uint32_t i = 0; i < kMaxVtcmLeases; ++i) {
        if (!g_vtcm_leases[i].in_use) {
            slot = &g_vtcm_leases[i];
            break;
        }
    }
    if (!slot) return nullptr;

    uint32_t aligned = (req_bytes + 65535u) & ~65535u;
    if (aligned < 65536u) aligned = 65536u;
    if (need_hmx && power_vote_hmx() != 0) return nullptr;

    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr)) return nullptr;
    HAP_compute_res_attr_set_serialize(&attr, 0);
    if (need_hmx) {
        if (HAP_compute_res_attr_set_hmx_param(&attr, 1)) return nullptr;
        if (HAP_compute_res_attr_set_vtcm_param_v2(&attr, aligned, aligned, aligned)) return nullptr;
    } else {
        if (HAP_compute_res_attr_set_vtcm_param(&attr, aligned, 1)) return nullptr;
    }
    unsigned ctx = HAP_compute_res_acquire(&attr, 100000);
    if (!ctx) return nullptr;

    void *base = nullptr;
    unsigned got = aligned;
    if (need_hmx) {
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &base, &got) || !base || got < aligned) {
            HAP_compute_res_release(ctx);
            return nullptr;
        }
    } else {
        base = HAP_compute_res_attr_get_vtcm_ptr(&attr);
        if (!base) {
            HAP_compute_res_release(ctx);
            return nullptr;
        }
    }
    slot->in_use = 1;
    slot->ctx = ctx;
    slot->ptr = static_cast<uint8_t *>(base);
    slot->bytes = got;
    slot->has_hmx = need_hmx ? 1 : 0;
    if (got_bytes) *got_bytes = got;
    if (lease_handle) *lease_handle = slot;
    return slot->ptr;
}

void rt_vtcm_release(void * /*impl*/, void *lease_handle) {
    if (!lease_handle) return;
    auto *slot = static_cast<VtcmLeaseSlot *>(lease_handle);
    if (slot->in_use && slot->ctx) {
        HAP_compute_res_release(slot->ctx);
    }
    memset(slot, 0, sizeof(*slot));
}

int rt_hmx_lock(void * /*impl*/, void *lease_handle) {
    if (!lease_handle) return -1;
    auto *slot = static_cast<VtcmLeaseSlot *>(lease_handle);
    if (!slot->in_use || !slot->has_hmx) return -2;
    return HAP_compute_res_hmx_lock(slot->ctx);
}

int rt_hmx_unlock(void * /*impl*/, void *lease_handle) {
    if (!lease_handle) return -1;
    auto *slot = static_cast<VtcmLeaseSlot *>(lease_handle);
    if (!slot->in_use || !slot->has_hmx) return -2;
    return HAP_compute_res_hmx_unlock(slot->ctx);
}

void rt_cache_clean_inv(void *addr, uint32_t bytes) {
    if (addr && bytes) {
        qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(addr), bytes,
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
}

uint64_t rt_time_us() {
    return HAP_perf_get_time_us();
}

// ============================================================================
// 5. Static Operator .so Cache (dlopen/dlsym, ZERO malloc)
// ============================================================================
constexpr uint32_t kMaxLoadedOps = 16u;
struct LoadedOp {
    int used;
    char path[248];
    char symbol[64];
    void *dl_handle;
    FlagTreeKernelEntryFn entry;
};
LoadedOp g_loaded_ops[kMaxLoadedOps];

FlagTreeKernelEntryFn resolve_operator(const char *path, const char *symbol, bool force_reload) {
    const char *sym = (symbol && symbol[0]) ? symbol : "flagtree_kernel_launch";
    for (uint32_t i = 0; i < kMaxLoadedOps; ++i) {
        if (g_loaded_ops[i].used &&
            strncmp(g_loaded_ops[i].path, path, sizeof(g_loaded_ops[i].path)) == 0 &&
            strncmp(g_loaded_ops[i].symbol, sym, sizeof(g_loaded_ops[i].symbol)) == 0) {
            if (!force_reload) return g_loaded_ops[i].entry;
            if (g_loaded_ops[i].dl_handle) dlclose(g_loaded_ops[i].dl_handle);
            memset(&g_loaded_ops[i], 0, sizeof(g_loaded_ops[i]));
            break;
        }
    }

    // Find free slot (or evict slot 0 if full)
    uint32_t slot = 0;
    bool found = false;
    for (uint32_t i = 0; i < kMaxLoadedOps; ++i) {
        if (!g_loaded_ops[i].used) {
            slot = i;
            found = true;
            break;
        }
    }
    if (!found) {
        if (g_loaded_ops[0].dl_handle) dlclose(g_loaded_ops[0].dl_handle);
        memset(&g_loaded_ops[0], 0, sizeof(g_loaded_ops[0]));
        slot = 0;
    }

    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;
    void *fn = dlsym(h, sym);
    if (!fn) {
        dlclose(h);
        return nullptr;
    }
    g_loaded_ops[slot].used = 1;
    strncpy(g_loaded_ops[slot].path, path, sizeof(g_loaded_ops[slot].path) - 1);
    strncpy(g_loaded_ops[slot].symbol, sym, sizeof(g_loaded_ops[slot].symbol) - 1);
    g_loaded_ops[slot].dl_handle = h;
    g_loaded_ops[slot].entry = reinterpret_cast<FlagTreeKernelEntryFn>(fn);
    return g_loaded_ops[slot].entry;
}

FlagTreeHexagonRt g_rt_vtable = {
    FLAGTREE_HEXAGON_RT_ABI_VERSION,
    kNumHvxThreads,
    8u * 1024u * 1024u,
    g_udma_channels,
    nullptr,
    rt_parallel_for,
    rt_hmx_submit,
    rt_hmx_wait,
    rt_vtcm_acquire,
    rt_vtcm_release,
    rt_hmx_lock,
    rt_hmx_unlock,
    rt_cache_clean_inv,
    rt_time_us,
};

__attribute__((destructor, used)) void rt_shutdown() {
    if (g_hvx_pool.created) {
        __atomic_store_n(&g_hvx_pool.stop, 1, __ATOMIC_RELEASE);
        __atomic_fetch_add(&g_hvx_pool.generation, 1u, __ATOMIC_SEQ_CST);
        qurt_futex_wake(&g_hvx_pool.generation, static_cast<int>(kNumHvxWorkers));
        for (uint32_t i = 0; i < g_hvx_pool.created; ++i) {
            int st = 0;
            qurt_thread_join(g_hvx_pool.threads[i], &st);
        }
        g_hvx_pool.created = 0;
        g_hvx_pool.started = 0;
    }
    if (g_hmx_worker.started > 0) {
        __atomic_store_n(&g_hmx_worker.stop, 1, __ATOMIC_RELEASE);
        __atomic_fetch_add(&g_hmx_worker.generation, 1u, __ATOMIC_SEQ_CST);
        qurt_futex_wake(&g_hmx_worker.generation, 1);
        int st = 0;
        qurt_thread_join(g_hmx_worker.thread, &st);
        g_hmx_worker.started = 0;
    }
    for (uint32_t i = 0; i < kMaxLoadedOps; ++i) {
        if (g_loaded_ops[i].used && g_loaded_ops[i].dl_handle) {
            dlclose(g_loaded_ops[i].dl_handle);
            memset(&g_loaded_ops[i], 0, sizeof(g_loaded_ops[i]));
        }
    }
}

} // namespace

// ============================================================================
// 6. FastRPC Entrypoint (compatible with QCS8550 HexagonSession runner)
//    buf[0] = FlagTreeDispatchHeader (pure-ISA operator .so path + symbol)
//    buf[1..N-1] = kernel argument buffers (forwarded as args->bufs[0..N-2])
// ============================================================================
extern "C" int main(int argc, char **argv) { (void)argc; (void)argv; return 0; }

extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len,
                                       unsigned char *out, int out_len,
                                       unsigned long long *us) {
    if (in_len < 4 || out_len < 16) return 90;
    uint32_t count = 0;
    memcpy(&count, in, 4);
    if (count < 2 || count > FLAGTREE_HEXAGON_MAX_BUFS + 1u) return 91;
    if (in_len < static_cast<int>(4 + 16 * count)) return 92;

    int32_t fds[FLAGTREE_HEXAGON_MAX_BUFS + 1u];
    uint8_t *ptrs[FLAGTREE_HEXAGON_MAX_BUFS + 1u];

    for (uint32_t i = 0; i < count; ++i) {
        int32_t fd = -1;
        uint64_t off = 0;
        memcpy(&fd, in + 4 + 16 * i, 4);
        memcpy(&off, in + 12 + 16 * i, 8);
        void *base = nullptr;
        uint64_t phys = 0;
        if (fd < 0 || HAP_mmap_get(fd, &base, &phys) != 0 || !base) {
            for (uint32_t j = 0; j < i; ++j) HAP_mmap_put(fds[j]);
            return 93 + static_cast<int>(i);
        }
        fds[i] = fd;
        ptrs[i] = static_cast<uint8_t *>(base) + off;
    }

    power_vote_turbo();
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);

    auto *hdr = reinterpret_cast<FlagTreeDispatchHeader *>(ptrs[0]);
    int rc = 0;
    const uint64_t t0 = HAP_perf_get_time_us();
    if (hdr->magic != FLAGTREE_DISPATCH_MAGIC) {
        rc = 95;
    } else {
        const bool force_reload = (hdr->flags & 2u) != 0;
        FlagTreeKernelEntryFn entry = resolve_operator(hdr->so_path, hdr->symbol, force_reload);
        if (!entry) {
            rc = 96;
        } else {
            FlagTreeLaunchArgs args;
            memset(&args, 0, sizeof(args));
            args.num_bufs = count - 1u;
            for (uint32_t i = 0; i < args.num_bufs; ++i) {
                args.bufs[i] = ptrs[i + 1u];
                args.buf_sizes[i] = 0;
            }
            rc = entry(&g_rt_vtable, &args);
        }
    }
    const uint64_t t1 = HAP_perf_get_time_us();
    const uint64_t elapsed = t1 - t0;

    hdr->status = rc;
    hdr->kernel_us = static_cast<int32_t>(elapsed);

    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    for (uint32_t i = 0; i < count; ++i) {
        HAP_mmap_put(fds[i]);
    }

    int32_t status = rc;
    memset(out, 0, 16);
    memcpy(out, &status, 4);
    memcpy(out + 8, &elapsed, 8);
    if (us) *us = elapsed;
    return 0;
}
