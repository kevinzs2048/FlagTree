# Hexagon host library (AP side)

`libflagmega_hexagon_host.so` is the aarch64 Linux side of the `hexagon`
device family (`runtime/device/hexagon.py`, located through
`FLAGMEGA_HEXAGON_HOST_LIBRARY`). It opens cDSP sessions (session 0 is the
default unsigned PD, sessions 1.. are reserved with
`FASTRPC_RESERVE_NEW_SESSION`), loads a generated FlagMega DSP library into
each, allocates dmabuf buffers from `/dev/dma_heap/system` (a single buffer
may exceed 2 GB), maps them with `fastrpc_mmap(FASTRPC_MAP_FD)` and launches
the library's `hexagon_forward_buffers` entry with (fd, offset) arguments.

It is built against the Hexagon SDK and the `hexagon_buffer_runner` FastRPC
transport (IDL, AP stub and DSP skel), which is not part of this tree:

```sh
SDK=$HEXAGON_SDK_ROOT            # 6.5.0.0
T=<hexagon_buffer_runner transport dir>   # hexagon_buffer_runner.h, _stub.c
aarch64-linux-gnu-gcc -O2 -Wall -fPIC -shared -I $T -I $SDK/incs -I $SDK/incs/stddef \
    flagmega_hexagon_host.c $T/hexagon_buffer_runner_stub.c \
    -L $SDK/ipc/fastrpc/remote/ship/UbuntuARM_aarch64 -lcdsprpc -o libflagmega_hexagon_host.so
```

On the device, `ADSP_LIBRARY_PATH` must reach `libhexagon_buffer_runner_skel.so`.
Measured limits on QCS9075 (v73): one mapping must stay below ~1.9 GB, so a
model whose weights exceed that is split into pipelined parts (importer
`part=prefix|middle|suffix`), one session each.
