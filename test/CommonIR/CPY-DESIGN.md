# CPY 算子设计说明（AMD gfx1151）

CPY 是一种写算子的方式：kernel 用 Triton DSL 写，但像写 C kernel 一样直接管理三样东西——

- **参数**：静态参数放进 C 布局结构体（`@tl.struct_type`，来自 custom types / #1421）；
- **片上内存**：显式申请 LDS（`tle.gpu.alloc` / `local_ptr` / `copy`，CommonIR 下降为 `tile.*`）；
- **跨 workgroup 协作**：显式使用原子操作和 ticket 计数。

本分支包含两部分：

1. 让 AMD 后端走共享 CommonIR GPU 路径所需的编译器改动；
2. 6 组算子及其测试。

所有算子都在 Radeon 8060S（gfx1151，RDNA3.5，40 CU）上验证，`FLAGTREE_COMMON_IR=1` 和 `=0` 两种模式下都要通过。

---

## 0. 分支结构

起点是 `a3a49c145`，即 main（`e9faa3ecc`）合入 #1353（CommonIR GPGPU）和 #1421（custom types，类型与 pass 位于 flir tile 方言），flir 钉在 `e69a1b6`。本分支自己的改动只看：

```
git diff a3a49c145..commonir-cpy-ops
```

| 提交 | 内容 |
|---|---|
| `[AMD][CommonIR] Wire the shared CommonIR GPU path into the AMD backend` | AMD 默认打开 CommonIR；`make_ttir` 在 inliner 之后调用 `convert-common-ir-to-ttgir`；加载 tile 方言；编译缓存键加入 CommonIR 开关 |
| `Consumer-driven shared layout for layout=None buffers` | 新 pass `tle-select-auto-shared-layout`（见 §1.2） |
| `Map enable-async-copy to the AMD async-copy opt-in` | `tile.copy` 只在 gfx950/gfx1250 且 `TRITON_HIP_USE_ASYNC_COPY` 打开时变成 direct-to-LDS 异步拷贝 |
| `Support masked pointer-tensor copies on the GPU path` | `tle.gpu.copy(mask=, other=)` 在 CommonIR 下的实现（见 §1.3） |
| `Keep the placeholder when a subslice would split the swizzle` / `Review fixes` / `Keep alloc(alignment_bytes=...)` | layout pass 的保护条件，以及 alignment 属性的透传 |
| `Whitelist gpu.set_layout and gpu.buffered_tensor.subslice` | AMD 的 TLE 白名单 |
| `Let custom-type address ops through the CommonIR GPU conversion` | #1353 与 #1421 叠加时的接缝修复（见 §1.4） |
| 5 个算子提交 | §2–§7 |

---

## 1. 编译器侧

### 1.1 AMD 接入共享 CommonIR 路径

`third_party/amd/backend/compiler.py` 的改动：

- `make_ttir`：`inliner → tle.passes.commonir.add_to_ttgir(pm, async_copy)`。`tile.alloc/copy/...` 在 TTIR 阶段就被换成 `ttg.local_alloc / local_load / local_store`，之后的流水线与原生 TLE 相同。
- `make_ttgir`：在 `remove_layout_conversions` 之后插入 `add_select_auto_shared_layout`，此时 WMMA 的 dot operand 编码已经确定。
- `hash()`：编译缓存键加入 `commonir{0,1}`。两种模式生成的 IR 不同，不能共用缓存。

`FLAGTREE_COMMON_IR` 的构建默认值（`cmake/FlagTreeOptions.cmake`、`setup_helper.py`）把 `amd` 加进了默认开启的后端列表。

### 1.2 `layout=None` 的 LDS 布局由消费者决定

问题：前端申请 LDS 时（`tle.gpu.alloc(..., layout=None)`）选不出好的 swizzle，因为 swizzle 取决于后端稍后为 `tl.dot` 选定的 WMMA/MFMA 操作数编码。

做法：

1. 前端在 HIP 目标上先放一个普通 swizzled 占位布局，并打上 `tle.auto_shared_layout` 标记。
2. 新 pass `SelectAutoSharedLayout.cpp` 在后端选定 dot 编码之后执行：如果该 buffer 的 `local_load`（直接，或经过一次 `convert_layout`）被 dot 操作数消费，就把占位布局换成 `SwizzledSharedEncodingAttr::get(dotOperandEncoding, ...)`，与后端 pipeliner 自己会选的布局一致。

改写只涉及物理布局：所有访问都经过 `local_load/local_store`，其下降跟随 memdesc 类型，语义不变。出现其他类型的 user，或某个 subslice 会切断 swizzle 周期时，保留占位布局不改。lit 测试：`test/CommonIR/gpu-select-auto-shared-layout.mlir`。

### 1.3 带 mask 的指针张量拷贝

CommonIR 冻结的 `tile.copy` 没有 mask 操作数。为了不扩展方言，带 mask 的拷贝改用 CommonIR 的计算出口表达：

| 方向 | 表达方式 |
|---|---|
| global → LDS | `tl.load(mask, other)` → `tile.store_tensor`，整块写入，被 mask 掉的元素写 `other` |
| LDS → global | `tile.to_tensor` → `tl.store(mask)`，只写 mask 选中的元素 |

它与原生 TLE 的 masked copy 契约相同，见 `semantic.masked_copy`。测试：`test/CommonIR/test_gpu_masked_copy.py`、`python/test/tle/unit/test_tle.py`。

### 1.4 #1353 与 #1421 的接缝

#1421 把结构体字段访问改成了 `tile.struct_gep` / `tile.array_gep`（属于 tile 方言）。而 #1353 的共享 pass `convert-common-ir-to-ttgir` 最后会检查是否还有残留的 `tile.*` op，有就报错。在 `make_ttir` 中，这个 pass 在 `tile-lower-structs` 之前执行，所以 CommonIR 模式下所有带结构体参数的 kernel 都会编译失败。

修复：检查时放过 `tile::StructGepOp` 和 `tile::ArrayGepOp`。这两个 op 由随后的 `tile-lower-structs` 消除，pass 顺序不变。iluvatar/metax/mthreads 使用同一个共享 pass，也一并受益。NVIDIA 后端有一份同名 pass，含同样的检查，本分支没有改（没有机器验证）。

---

## 2. 共同的设计约定

- **静态参数放结构体，每次都变的张量走普通参数。** 结构体在 host 端用 ctypes 构造，通过 `to_device()` 得到一份常驻设备内存的描述符。描述符按「地址 + 形状」缓存，只有地址或尺寸变化时才重建，所以每次调用没有额外上传，CUDA graph 捕获也安全。kernel 里的 `args.field` 下降为 `tile.struct_gep` + load，最终变成标量 `s_load`。以 moe_align 的融合 kernel 为例：先 1 条 `s_load_b64` 取描述符地址，然后用到的 9 个字段合并成 3 条标量 load（`b256` / `b128` / `b32`）。
- **片上数据显式放 LDS。** 直方图、游标、候选集、K/V 页都由 `tle.gpu.alloc(scope=smem)` 申请。LDS 原子操作写成 `tl.atomic_add(tle.gpu.local_ptr(buf, (idx,)), ..., scope="cta")`。
- **跨 workgroup 协作不另起 launch。** 用 acq_rel ticket 判断「最后一个完成的 workgroup」，由它做合并并把计数器复位，下一次调用不需要 memset。cumsum 的 look-back 状态字也由最后完成者清零。
- **调优参数集中在每个文件的 `CFG` 字典里。** 默认值是在 gfx1151 上扫出来的，可以用环境变量覆盖（`CPY_MOE_CFG`、`CPY_TOPK_CFG`、`CPY_TS_CFG`、`CPY_SCAN_CFG`、`CPY_ATTN_CFG` 等，JSON 格式）。

---

## 3. add32（`test/CommonIR/test_gpu_cpy_add32.py`）

最小的结构体参数示例，用来分别验证「结构体传参」和「CommonIR LDS 计算」两件事：

| kernel | 作用 |
|---|---|
| `add32_ptrs` | 基线：3 个指针直接传参，global → LDS → add → global |
| `struct_probe` | 只验证结构体：`AddArgs{x, y, out}`，用普通 Triton 读一个元素 |
| `cpy_add32` | 上面两者组合：计算体同 `add32_ptrs`，指针从结构体字段读 |
| `cpy_addn` | 长度 `n` 也放进结构体（`AddArgsN`），尾部用 masked copy 处理 |

测试覆盖以下几点：

- ctypes 布局与编译器布局一致（ABI）；
- 描述符原地更新、换新描述符这两种情况下都读到当前值；
- 路径证据：源码 IR 含 `tile.struct_gep`，而 TTIR 不再含 `!tile.struct`。

---

## 4. moe_align_block_size（`cpy_moe_align/cpy_moe_align.py`）

**语义**：与 vLLM 的 `moe_align_block_size` 相同。按专家对 token 排序，每个专家段补齐到 `block_size` 的整数倍，输出 `sorted_ids`、`expert_ids` 和 `post_pad`。补齐位和尾部填 `numel`；id ≥ E 的元素跳过。

**参数**：`MoeAlignArgs` 结构体，内容是 4 个输出/输入指针、各种尺寸、多 workgroup 直方图表 `hist` 以及每个 workgroup 的 `chunk`。

**两条路径**，按 `numel` 分流，阈值为 `multi_wg_min_numel = 2048`：

- **`numel < 2048`：单 workgroup 融合 kernel `cpy_moe_align_fused`**（16 warps，`BLOCK_T = 1024`）
  1. LDS 直方图：对每个专家 id 做 LDS `atomic_add`；
  2. 各专家计数对齐到 block，block 内做 exclusive scan 得到每段起点，再写回 LDS 作为 scatter 游标；
  3. 写 `expert_ids`，尾部清零；
  4. 写补齐位（一次二维 masked store）和尾部；
  5. scatter：对 LDS 游标做 `atomic_add`，得到每个 token 的写入位置。

  第 4、5 步写的是互不相交的地址（补齐位与 token 位），因此 workgroup 内部不需要跨 wave 的全局内存排序。
- **`numel ≥ 2048`：两个 kernel，不用全局原子**
  - `cpy_moe_hist`：每个 workgroup 统计自己那段 chunk 的 LDS 直方图，写入 `hist[w]`，并把整个 `sorted_ids` 先填成 `numel`。补齐位因此不需要单独处理，kernel 2 会覆盖 token 位，两次写入由 kernel 边界保证顺序。
  - `cpy_moe_scatter`：每个 workgroup 读入完整的 `hist` 表，自己重算 scan，得到「专家起点 + 前面各 workgroup 中该专家的 token 数」，以此作为本地 LDS 游标的初值，再 scatter 自己的 chunk。元数据按专家分摊给各个 workgroup 写。
  - workgroup 数 = `clamp(ceil(numel / 512), 2, 64)`。

**测试**：
- `test_cpy_moe_align.py`：与独立实现的 CPU 参考逐位比较，两条路径都测，配置 E=256/top8 和 E=64/top6。
- `test_edge_all.py`：边界情况，包括非法 id、E 和 B 不是 2 的幂、E<32、奇数 numel、空 workgroup、numel > 2^18。

---

## 5. 词表 top-k（`cpy_topk/cpy_topk.py`）

**语义**：对 2-D fp32/bf16/fp16 张量的最后一维求 top-k，结果降序。返回的值与 `torch.topk` 完全相同，NaN 排在 +inf 之上，与 torch 一致。索引保证互不重复且与值一一对应；遇到并列值时，选中哪几个下标见下面的说明。

**参数**：`TopkArgs32/16` 结构体，内容是候选缓冲区和尺寸。`x` 与输出每次都变，走普通参数。

**算法**：
- **整数 key**：浮点位翻转成保序整数 key（`_to_key`）。所有 NaN 映射到最大 key。
- **Stage 1**，grid = (chunk, row)，每个 chunk 2048 个元素：
  - chunk 一次性读进寄存器，转成 key；
  - 做精确 radix select：每轮看 8 bit，LDS 直方图（LDS 原子）配合 suffix scan，选出第 K 大 key 所在的那一位数字；
  - 「digit 选择」和「更高位数字里的元素数」打包进同一次规约（`ge >= k_rem` 计数放低 13 位，计数和放高位），每轮只需一次规约。
  - 输出本 chunk 的局部 top-K：严格大于阈值的元素全部保留，等于阈值的再保留 `k_rem` 个。写入位置有两种分配方式：
    - `place=1`（默认）：两个 LDS 计数器（LDS 原子）发号。并列元素中选中哪几个取决于原子操作的先后，不固定；
    - `place=0`：前缀和。按位置取前 `k_rem` 个，结果确定，但 VGPR 用量约为 `place=1` 的 2 倍。
- **Stage 2**，grid = (row,)：
  - 对所有 chunk 的候选再做一次相同的 radix select；
  - 胜出者放进 LDS，打包成 64 位 `(key, ~idx)`，做一次 `K_PAD` 规模的排序；
  - 解包后写出值和索引。进入排序的候选里，值相同时 idx 小的在前。
- warp 数：stage 1 在 workgroup 少于 128 个时用 8 warp，否则用 2 warp；stage 2 用 16 warp。

**限制**：`k ≤ 2048`（chunk 大小），且 `n_chunks × k ≤ 16384`（stage 2 只用一个 workgroup）。

**测试**：`test_cpy_topk.py`，覆盖：
- 随机数据：3 种 dtype × B∈{1,3,16} × V∈{151936, 32000, 4097, 2048} × k∈{1,50,64}；
- 并列值与正负号、NaN/inf；
- 大 k（100/1024/2048）。

---

## 6. MoE router topk_softmax 和 cumsum（`cpy_ops/`）

### 6.1 topk_softmax（`cpy_topk_softmax.py`）

**语义**：与 vLLM `topk_softmax` 相同。

- 权重是 softmax 后被选中专家的概率；
- 索引按值降序，值相同时专家号小的在前；
- `token_expert_indices[t, j] = j * T + t`；
- 可选 renormalize。

**参数**：`GateCfg{num_experts, k, renormalize}` 结构体，按 `(E, k, renorm)` 缓存。

**两种选择方式**（每个 program 处理 1 行，1 个 warp）：
- **packed**，`T ≤ 512` 时使用：logit 的保序 key 和 `~expert` 打包成 64 位，k 轮里每轮只做一次行规约，同时得到值和索引。在 logit 上选与在 softmax 上选等价，因为是单调映射。
- **value + index 规约**，`T > 512` 时使用：在概率上做 `tl.max(..., return_indices=True, tie_break_left=True)`，与 vLLM 相同。

**限制**：输入 fp32 且连续；k 为 2 的幂。

### 6.2 cumsum（`cpy_cumsum.py`）

**语义**：沿最后一维做 inclusive prefix sum，fp32。

**两种实现：**
- **`cumsum_cpy`：两个 kernel**
  - ① 每个 4096 元素的 chunk 求和，写入 `partial[row, c]`；
  - ② 每个 workgroup 用一次 masked 规约把自己前面所有 chunk 的 partial 加起来，再 scan 自己的 chunk。
  - 参数结构体为 `ScanCfg`。
- **`cumsum_cpy_lookback`：单 kernel，decoupled look-back**
  - 用原子 ticket 决定 chunk 顺序：一个 workgroup 等待的 chunk 一定已经分配出去、正在运行，因此不会死锁。
  - 状态字 64 位，高 32 位是 flag（0 = 未就绪，1 = 本块聚合值，2 = 含前缀的值），低 32 位是 float 位。
  - 最后一个完成的 workgroup 清空状态字和计数器，所以能在 CUDA graph 里反复重放。
  - 参数结构体为 `LookbackCfg`。

### 6.3 tile.* 变体（`*_tile.py`）

这两个文件用 `tle.gpu.alloc/copy/set_layout`（CommonIR 下即 `tile.alloc/copy`）重写，用来看显式 LDS 能带来什么：

- **`cpy_topk_softmax_tile.py`**：`[ROWS, E]` 的 logit 块合并拷贝到 LDS，再用 `set_layout` 按「每行只占 LPR 条 lane」读回。k 轮选择大部分在线程内完成，只剩 log2(LPR) 次跨 lane。`STAGE=0` 是对照组：布局相同，但直接从 global 读。
- **`cpy_cumsum_tile.py`**：chunk 放在 LDS 而不是寄存器里，look-back 等待期间不占寄存器；scan 按 SUB 分片读回，带进位。chunk 可以开得更大，look-back 链因此更短。协议与 `cpy_scan_lookback` 相同。

**测试**：
- `test_cpy_topk_softmax.py`：indices 与 float64 参考完全一致，weights 误差 ≤ 2e-6；覆盖 E∈{8,60,64,128,256}、T∈{1,7,512,3000}、k∈{1,2,8}、两种选择方式、renorm。
- `test_cpy_cumsum.py`：与 fp64 参考比较；奇数尺寸、负数、5M 元素、重复调用、graph 重放。
- `test_cpy_tile_ops.py`：两个 tile 变体，覆盖它们支持的各种 layout/chunk 配置。

---

## 7. Paged decode attention（`cpy_attn/`）

**语义**：每条序列 1 个 query token。KV cache 布局 `[num_blocks, 16, Hkv, D]`，支持 GQA（G = Hq/Hkv）。

**参数**：`PagedCfg` 结构体，内容是 partial 缓冲区、ticket 计数器、block table 行宽、split 页数、最大 split 数，以及 `scale·log2e`。

**设计**（`cpy_attn.py`）：
- **grid = (kv_head, split, seq)，kv_head 变化最快。** 在这种布局下，同一 token 的 Hkv 行在同一个 DRAM 行里，相邻 workgroup 几乎同时读到它。
- **一个 workgroup 负责一个 (seq, kv_head, split)，同时处理共享这个 KV head 的 G 个 query head。** G 补齐到 16 行，以便使用 `tl.dot`（gfx11 上就是 WMMA）。
- **QKᵀ 和 PV 都用 `tl.dot`**，按页做 online softmax；q 预先乘以 `scale·log2e`，全程用 `exp2`。
- **split-KV 在 kernel 内合并。** 每个 workgroup 写出 (O, m, l)，再取一个 acq_rel ticket；该 (seq, kv_head) 最后一个拿到 ticket 的 workgroup 合并所有 partial，并把 ticket 复位。整个过程只需一次 launch。只有 1 个 split 时直接写输出。
- **split 规划**（`plan()`）：目标约 80 个 workgroup，每个 split 4–64 页。

**tile 变体**（`cpy_attn_tile.py`）：K/V 页显式拷贝到 LDS，`tl.dot` 从 LDS 读操作数。`NS=1` 是单槽；`NS=2` 是双槽环形缓冲，先发出第 i+1 页的拷贝，再计算第 i 页。split 合并部分不变。

**限制**：G 必须是 2 的幂；fp16/bf16。

**测试**：`test_cpy_attn.py` / `test_cpy_attn_tile.py`，覆盖：
- 与 fp32 参考比较；
- ctx 取 1~16384，含页边界；
- G∈{1,4,8}，变长 batch；
- 极端 split 配置（每个 split 1 页，以及单 split）；
- 重复调用（ticket 自复位）；
- CUDA graph 重放时换输入。

---

## 8. llama.cpp 用的算子（`cpy_ggml/`）

这一组接到 llama.cpp 的 ggml-hip 后端上，所以与前面几组有两点不同：

1. **参数全部按值传标量，不用结构体。** ggml-hip 会做 HIP graph 捕获，设备端结构体每次调用都得重新上传。kernel 本身是纯 Triton DSL，没有用 tle 原语。
2. **AOT 编译，运行时不依赖 Python/Triton。** `cpy_aot.py` 调用 JIT 使用的同一个 `triton.compile()`，签名、constexpr 和指针属性也与 JIT 推导的一致，所以得到的 code object 与 JIT 产物相同（manifest 中记录 md5，可与 JIT cache 对比）。之后生成：
   - `cpyops.h`：每个 kernel 一个启动函数；
   - `cpyops.cpp`：内嵌所有 code object，懒加载，通过 `hipModuleLaunchKernel` 启动，只依赖 libamdhip64；
   - `cpyops.json`：manifest。

   `build_cpyops.py` 列出要编译的全部特化。

   指针属性的约定：
   - `D`：16 字节对齐；
   - `S`：buffer 小于 2 GB，AMD 后端可以使用 buffer 指令；
   - 整数参数上的 `:16`：表示该值是 16 的倍数。

   C 调用方必须保证这些前提成立，不满足时补丁会回退到 ggml。

### 8.1 算子与设计

| 算子（ggml op） | kernel | 设计要点 |
|---|---|---|
| Decode GEMV（`MUL_MAT`，激活只有 1 列）IQ4_XS / Q4_0 / Q8_0 | `quantize_x_q8` + `gemv_*_i8` | 与 ggml mmvq 同算法：x 每 32 个值量化成 int8（`d = amax/127`，正确舍入的除法 + `roundf`，与 ggml 一致）。点积用 `v_dot4_i32_iu8`，IQ4 查表用 `v_perm_b32`（4 个值一条指令），两者都通过 `tl.inline_asm_elementwise` 发射。每个 wave lane 处理一个 qs 字 |
| 同上，f32 路径 | `gemv_q4_0/q8_0/iq4_xs` | x 保持 f32、权重反量化后计算。设 `GGML_CPY_OPS_GEMV_F32=1` 启用；Q4_0/Q8_0 的 GLU 融合也走这条路径 |
| `MUL_MAT(gate)+MUL_MAT(up)+GLU(SWIGLU)` 融合 | `gemv_glu_*` | 一次读 x，两组权重，直接输出 `silu(Wg·x)·(Wu·x)` |
| `MUL_MAT+ADD` 融合（bias/残差） | `gemv_add_iq4_xs_i8` | epilogue 里加上 b |
| `RMS_NORM`（可融合 `MUL`） | `rms_norm_f32` | 每行一个 program，`rsqrt(mean(x²)+eps)`，与 ggml 一致；按列数 128–8192 生成多份特化 |
| Prefill GEMM（IQ4_XS，`M ≥ 1024`） | `x_to_f16_iq4order` + `dequant_iq4_xs_f16`（v2）+ `gemm_f16_tn` | 分两步：权重整块反量化成 f16（存进 ggml pool），x 转成 f16 并按 IQ4 nibble 顺序重排（使反量化后的权重 tile 只需 join → reshape，不用 permute），然后做 128×64×64 的 f16 GEMM（指针增量推进，grouped grid）。要求 f16 权重副本小于 2 GiB，否则回退到 ggml mmq |
| `FLASH_ATTN_EXT` decode（n_q = 1） | `fa_decode_f16_split` + `fa_combine` | 算法同 §7，但合并拆成独立的 combine kernel：每个 (kv_head, query 行) 一个 program。在 kernel 内由最后一个 workgroup 串行合并是延迟瓶颈（消融：n_kv=512 时占总时间 30%）。每个 16-token tile 先读 mask，全为 -inf 就跳过 K/V（llama.cpp 会把 n_kv 补齐）。f16 KV，D∈{128,256}，G∈{1,2,4,6,8} |
| `FLASH_ATTN_EXT` prefill（n_q > 1） | `fa_prefill_f16` | 每个 program 处理 (query head, BM 个 query)；head 在 grid 中变化最快，同一 KV head 的 G 个 query head 一起运行，在 L2 中共享 K/V。mask tile 全为 -inf 时跳过（因果上三角、padding） |
| `GATED_DELTA_NET` decode | `gdn_decode` | 每个 program 处理 (head, seq, 32 列)。状态按 ggml 的转置存储，`kv = Sᵀk; δ = (v − g·kv)·β; S' = g·S + k·δᵀ; out = S'ᵀq·scale`。S∈{64,128} |
| `GATED_DELTA_NET` 通用 | `gdn_seq` | 支持任意 n_tokens，状态 tile 在多个 token 之间留在寄存器里；支持标量 gate 或 KDA（每行一个 gate），以及 K 个快照槽 |
| `SOFT_MAX` | `soft_max_f32` | scale、f16/f32 mask（带广播）、ALiBi、sinks；整行放进寄存器，一遍完成，行长 ≤ 16384 |
| `GET_ROWS` | `get_rows_f32/q8_0/q4_0/iq4_xs` | 先反量化，输出 f32；F16 用 `get_rows_f32` 的 F16 特化 |
| `ROPE` | `rope_f32` | NORM / NEOX / MROPE / IMROPE，YaRN，freq_factors，n_dims/n_offs；pow/cos/sin 都用精确版本 |

`cpy_ggml_ops.py` 里还保留了 3 个没有编进 AOT 库的 prefill GEMM 版本：`gemm_iq4_xs_i8`、`gemm_iq4_xs_f16(p)` 和融合版 `gemm_iq4_xs_v4`。它们是选型过程中的对比实现，单测仍然覆盖；生产路径用的是上表中的两步方案。

### 8.2 接入 llama.cpp

`ggml/cpy-ops-llama.cpp.patch` 是基于 llama.cpp `4413a1924` 的 5 个提交，用 `git am` 应用。改动只涉及以下文件：

- `ggml-cuda/cpy-ops.{cu,cuh}`（新增）；
- `ggml-cuda.cu` 中的几个钩子；
- `gated_delta_net.cu` 的入口；
- `ggml-hip/CMakeLists.txt`；
- `test-backend-ops` 中补充的 `RMS_NORM_MUL` 用例。

构建与运行：

```
python build_cpyops.py <out_dir>                       # 生成 cpyops.{h,cpp,json}（需要 Triton，不需要 GPU）
cmake ... -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_CPY_OPS_DIR=<out_dir>
GGML_CPY_OPS=all ./llama-bench ...                     # 或按算子开：gemv,rms_norm,fa,gdn,gemm,soft_max,get_rows,rope
GGML_CPY_OPS_STATS=1                                   # 退出时打印每种算子的命中次数和回退次数
```

不设 `GGML_CPY_OPS` 时行为与原版 ggml 完全相同。即使设了，形状、对齐或类型不满足条件的节点也会回退到 ggml。code object 在 `ggml_cuda_init` 时加载，早于任何 graph 捕获。其他开关：

- `GGML_CPY_FA_MIN_SPLIT`：默认 16；
- `GGML_CPY_GEMM_MIN_M`：默认 1024。

**测试**分两层：

1. **`test_ggml_ops_jit.py`（本分支内）**：在 JIT 下逐个检查 kernel，参考实现是 gguf-py 的 numpy 反量化或 float64 torch，都与这些 kernel 相互独立。覆盖以下 kernel：
   - GEMV（f32 与 int8 两条路径）、GLU / ADD 融合、x 量化；
   - RMS norm；
   - FA decode（in-kernel 合并版，以及生产用的 split + combine）、FA prefill；
   - 各版本 prefill GEMM；
   - GDN decode / seq；
   - SOFT_MAX、GET_ROWS。

   **ROPE 没有 JIT 用例。** 运行这个文件需要设置 `GGUF_PY=<llama.cpp>/gguf-py`，或者 `pip install gguf`。
2. **llama.cpp 的 `test-backend-ops`（打上补丁后运行，`GGML_CPY_OPS=all`）**：

   | 测试类 | 结果 |
   |---|---|
   | MUL_MAT | 2444/2444 |
   | MUL_MAT_VEC_FUSION | 1265/1265 |
   | RMS_NORM | 53/53 |
   | RMS_NORM_MUL（补丁新增） | 9/9 |
   | RMS_NORM_MUL_ADD | 37/37 |
   | FLASH_ATTN_EXT | 3993/3993 |
   | GATED_DELTA_NET | 36/36 |
   | SOFT_MAX | 214/214（209 个走 CPY） |
   | GET_ROWS | 216/216（26 个走 CPY，其余类型回退 ggml） |
   | ROPE | 450/450（236 个走 CPY） |

   prefill GEMM 另外在 `GGML_CPY_GEMM_MIN_M=2` 下重跑 MUL_MAT 2444/2444，其中 17 个走 CPY gemm。

   test-backend-ops 是用例级比较：同一个用例分别在 ggml-hip 和 CPU 后端上计算，两边结果对比。

---

## 9. 运行测试

```
# 两种模式都要跑
FLAGTREE_COMMON_IR=1 python -m pytest -n 8 test/CommonIR/ python/test/tle/unit/test_tle.py
FLAGTREE_COMMON_IR=0 python -m pytest -n 8 test/CommonIR/ python/test/tle/unit/test_tle.py
```

gfx1151 上的结果（本分支）：

- `FLAGTREE_COMMON_IR=1`：唯一失败是 #1353 自带的 `test_gpu_semantics.py::test_invalid_buffer_semantics[8-barrier is only supported for global-to-shared TMA copy]`。这是 TMA 用例，AMD 不适用。
- `FLAGTREE_COMMON_IR=0`：全部通过。

本分支只包含 CPY 实现和正确性测试。性能对比用到的 HIP C 基线（含 vLLM 的 kernel 拷贝）和调优脚本没有放进来。
