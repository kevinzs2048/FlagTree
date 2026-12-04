#!/usr/bin/env python3
"""
FlagTree Hexagon Runtime Driver (FlagMega HexagonSession Bridge).

Provides a clean Python driver that loads an exported FlagTree -> FlagMega
asset bundle (`manifest.json` + Layer-1 `libflagtree_hexagon_rt.so` + Layer-2
pure-ISA operator `.so` kernels) and dispatches kernels over FlagMega's
persistent `HexagonSession` / FastRPC dmabuf transport.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

FLAGTREE_DISPATCH_MAGIC = 0x46544858  # "FTHX"


class FlagTreeDispatchHeader(ctypes.Structure):
    """Layer-1 dispatch header consumed by `libflagtree_hexagon_rt.so`."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("so_path", ctypes.c_char * 256),
        ("symbol", ctypes.c_char * 128),
        ("status", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class HexagonBundleDriver:
    """Thin FlagTree <-> FlagMega runtime driver over a single HexagonSession."""

    def __init__(
        self,
        bundle_dir: str | Path,
        session_id: int = 0,
        runtime_so: Optional[str | Path] = None,
    ):
        self.bundle_dir = Path(bundle_dir).resolve()
        manifest_path = self.bundle_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Asset bundle manifest not found: {manifest_path}")
        self.manifest: Dict = json.loads(manifest_path.read_text())
        self.kernels: Dict[str, Dict] = {k["name"]: k for k in self.manifest["kernels"]}

        rt_name = self.manifest.get("layer1_runtime_so") or "libflagtree_hexagon_rt.so"
        self.runtime_so = Path(runtime_so) if runtime_so else (self.bundle_dir / rt_name)
        if not self.runtime_so.exists():
            raise FileNotFoundError(f"Layer-1 runtime not found: {self.runtime_so}")

        # Ensure cDSP loader can resolve Layer-2 operator .so inside bundle_dir/kernels
        kernels_dir = str(self.bundle_dir / "kernels")
        cur_adsp = os.environ.get("ADSP_LIBRARY_PATH", "")
        parts = [p for p in cur_adsp.split(";") if p]
        if kernels_dir not in parts:
            os.environ["ADSP_LIBRARY_PATH"] = ";".join([kernels_dir, str(self.bundle_dir)] + parts)

        from triton.flagmega.runtime.device.hexagon import HexagonSession

        self._sess = HexagonSession(str(self.runtime_so), session=session_id)
        self._hdr_buf = self._sess.allocate(4096)

    def __enter__(self) -> "HexagonBundleDriver":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_sess", None) is not None:
            self._sess.close()
            self._sess = None

    def allocate(self, nbytes: int):
        aligned = (int(nbytes) + 4095) & ~4095
        return self._sess.allocate(max(4096, aligned))

    @staticmethod
    def write_bytes(buf, data: bytes) -> None:
        ctypes.memmove(buf.address, data, len(data))

    @staticmethod
    def read_struct(buf, struct_cls):
        return struct_cls.from_buffer_copy(ctypes.string_at(buf.address, ctypes.sizeof(struct_cls)))

    def list_kernels(self) -> List[str]:
        return sorted(self.kernels.keys())

    def launch(
        self,
        kernel_name_or_so: str,
        buffers: Sequence[Union[object, Tuple[object, int]]],
        symbol: str = "flagtree_kernel_launch",
    ) -> FlagTreeDispatchHeader:
        """Dispatch a Layer-2 pure-ISA kernel by bundle name or `.so` filename."""
        if kernel_name_or_so in self.kernels:
            so_name = Path(self.kernels[kernel_name_or_so]["so_filename"]).name
            symbol = self.kernels[kernel_name_or_so].get("entry_symbol", symbol)
        else:
            so_name = kernel_name_or_so

        hdr = FlagTreeDispatchHeader(
            magic=FLAGTREE_DISPATCH_MAGIC,
            flags=1,
            so_path=so_name.encode("utf-8"),
            symbol=symbol.encode("utf-8"),
        )
        self.write_bytes(self._hdr_buf, bytes(hdr))

        buf_pairs = [(self._hdr_buf, 0)]
        for item in buffers:
            if isinstance(item, tuple):
                buf_pairs.append(item)
            else:
                buf_pairs.append((item, 0))

        rc, _, _ = self._sess.launch(buf_pairs)
        out_hdr = self.read_struct(self._hdr_buf, FlagTreeDispatchHeader)
        if rc != 0:
            raise RuntimeError(
                f"Hexagon dispatch failed for {so_name} ({symbol}): rc={rc}, status={out_hdr.status}"
            )
        return out_hdr
