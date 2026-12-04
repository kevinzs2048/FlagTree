/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * FlagTree CommonIR -> Hexagon Pure C ABI (Layer 1 <-> Layer 2 Boundary).
 *
 * ZERO QuRT headers, ZERO HAP headers, ZERO OS dependencies.
 * Every compiler-generated operator .so depends ONLY on this ABI header and
 * pure ISA intrinsics (hexagon_isa_ops.h), so generated kernels are portable
 * across FastRPC, QNN HTP Custom Ops, and hexagon-sim.
 */
#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLAGTREE_HEXAGON_RT_ABI_VERSION 1u
#define FLAGTREE_HEXAGON_MAX_BUFS 16u
#define FLAGTREE_HEXAGON_UDMA_RING_SIZE 32u
#define FLAGTREE_HEXAGON_MAX_EVENTS 16u

/* Per-thread UserDMA descriptor (64B hardware format, Hexagon v68+/v73/v79/v81) */
struct alignas(64) FlagTreeUdmaDesc {
    void *next;
    uint32_t length_or_res0 : 24, desc_size : 2, dst_comp : 1, src_comp : 1,
        dst_bypass : 1, src_bypass : 1, order : 1, done : 1;
    const void *src;
    void *dst;
    uint32_t desc_type : 8, reserved1 : 24;
    uint32_t row_size : 16, nrows : 16;
    uint32_t src_stride : 16, dst_stride : 16;
    uint32_t src_offset : 16, dst_offset : 16;
};
static_assert(sizeof(FlagTreeUdmaDesc) == 64, "FlagTreeUdmaDesc must be 64B");

struct alignas(128) FlagTreeUdmaChannel {
    FlagTreeUdmaDesc descs[FLAGTREE_HEXAGON_UDMA_RING_SIZE];
    FlagTreeUdmaDesc *tail;
    uint32_t next;
    FlagTreeUdmaDesc *event_desc[FLAGTREE_HEXAGON_MAX_EVENTS];
};

typedef void (*FlagTreeThreadFn)(void *ctx, uint32_t tid, uint32_t nthreads);
typedef void (*FlagTreeHmxFn)(void *ctx);

/*
 * Runtime vtable provided by libflagtree_hexagon_rt.so (Layer 1: QuRT + HAP).
 * Generated operator .so (Layer 2) calls through this table and NEVER links
 * directly against qurt_* or HAP_*.
 */
struct FlagTreeHexagonRt {
    uint32_t abi_version;
    uint32_t num_hvx_threads;   /* 4 on v73/v79, 6 on v81 */
    uint32_t max_vtcm_bytes;    /* e.g. 8MB on QCS8550 */
    FlagTreeUdmaChannel *udma;  /* array[num_hvx_threads], 128B aligned */
    void *impl;                 /* opaque runtime state */

    /* Parallel HVX execution across num_hvx_threads persistent workers */
    void (*parallel_for)(void *impl, FlagTreeThreadFn fn, void *ctx);

    /* Dedicated 5th hardware thread for asynchronous HMX execution (HVX || HMX) */
    void (*hmx_submit)(void *impl, FlagTreeHmxFn fn, void *ctx);
    void (*hmx_wait)(void *impl);

    /* VTCM + optional HMX resource lease (backed by HAP_compute_res in Layer 1) */
    uint8_t *(*vtcm_acquire)(void *impl, uint32_t req_bytes, int need_hmx,
                             uint32_t *got_bytes, void **lease_handle);
    void (*vtcm_release)(void *impl, void *lease_handle);

    /* Lock/unlock HMX unit for current thread or dedicated HMX worker */
    int (*hmx_lock)(void *impl, void *lease_handle);
    int (*hmx_unlock)(void *impl, void *lease_handle);

    /* Cache maintenance & high-resolution timer */
    void (*cache_clean_inv)(void *addr, uint32_t bytes);
    uint64_t (*time_us)(void);
};

/*
 * Uniform launch arguments passed from Layer 1 runtime into Layer 2 operator.
 * - bufs[0..num_bufs-1]: already mapped 32-bit DSP VAs for all tensor / struct
 *   arguments (including dmabuf table for PR #1421 struct pointer relocation).
 */
struct FlagTreeLaunchArgs {
    uint32_t num_bufs;
    uint32_t reserved;
    void *bufs[FLAGTREE_HEXAGON_MAX_BUFS];
    uint32_t buf_sizes[FLAGTREE_HEXAGON_MAX_BUFS];
};

/*
 * Standard entry symbol exported by every FlagTree-generated Hexagon operator .so.
 */
typedef int (*FlagTreeKernelEntryFn)(const FlagTreeHexagonRt *rt,
                                     const FlagTreeLaunchArgs *args);

/*
 * Dispatch header written into the first buffer (buf[0]) when invoking
 * libflagtree_hexagon_rt.so through FastRPC hexagon_forward_buffers().
 * Remaining buffers buf[1..N-1] are forwarded directly as args->bufs[0..N-2].
 */
struct alignas(8) FlagTreeDispatchHeader {
    uint32_t magic;            /* 0x46544858 = "FTHX" */
    uint32_t flags;            /* bit 0: keep_loaded (1), bit 1: force_reload */
    char so_path[248];         /* absolute path to pure-ISA operator .so on DSP */
    char symbol[64];           /* entry symbol, default "flagtree_kernel_launch" */
    int32_t status;            /* output status */
    int32_t kernel_us;         /* output kernel time in us */
};
static_assert(sizeof(FlagTreeDispatchHeader) == 328, "FlagTreeDispatchHeader layout");
#define FLAGTREE_DISPATCH_MAGIC 0x46544858u

#ifdef __cplusplus
} /* extern "C" */
#endif
