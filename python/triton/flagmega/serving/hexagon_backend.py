# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Text generation over FlagMega artifacts on a Hexagon cDSP (FastRPC).

The decoder may be split into pipelined artifacts (importer ``part`` prefix /
suffix) when one DSP session cannot map every weight: each artifact runs in
its own cDSP session and the hidden state passes between them. Every buffer
is dmabuf shared with the DSP; a token is one synchronous launch per part.
Prefill is a token scan of the compiled one-token entries. The recurrent
(GDN) state cannot be rewound, so a rewind to a shorter prefix resets the
sessions and replays that prefix.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from .sampling import SamplingConfig, sample_logits


def _state_tensors(ref_type, paged_state=None):
    """Host tensors for one RefType entry parameter, in field order.

    The paged-attention reference gets its initial cache bookkeeping (block
    table, sequence lengths, ...); every other state starts at zero, stored as
    raw bytes of the packed field type (vector lanes included)."""
    import torch
    tensors = []
    for field_name, field_type in ref_type.fields:
        if paged_state is not None:
            tensors.append(getattr(paged_state, field_name))
            continue
        dtype = field_type.dtype
        lanes = 1
        if hasattr(dtype, "lanes"):
            for lane in dtype.lanes:
                lanes *= int(lane)
            dtype = dtype.elem_type
        elements = lanes
        for extent in field_type.shape:
            elements *= int(extent.fixed_value)
        tensors.append(torch.zeros(elements, dtype=getattr(torch, dtype.value)))
    return tensors


def _local_type(value_type):
    return getattr(value_type, "tensor", value_type)


class HexagonPart:
    """One artifact in one cDSP session: its states, results and pools in dmabuf."""

    def __init__(self, index, artifact, library):
        import torch
        from triton.flagmega.artifacts import load_artifact
        from triton.flagmega.ir import RefType
        from triton.flagmega.ir.ops.nn._paged_attention_state import (
            create_paged_attention_state, paged_attention_state_config_from_type)
        from triton.flagmega.runtime.device.hexagon import HexagonSession

        artifact = Path(artifact)
        manifest, module = load_artifact(artifact, verify_rdata_payload=False)
        if manifest.get("target") != "hexagon-v73" or manifest.get("codegen_backend") != "cpp":
            raise ValueError(f"{artifact} is not a hexagon-v73 C++ artifact.")
        binding = manifest["codegen"]["runtime_binding"]
        signature = list(binding["signature"])
        pools = {pool["name"]: pool for pool in binding["pools"]}
        entry = module.function_map[module.entry]
        # One participant: a distributed value is its whole tensor.
        parameter_types = [_local_type(module.node_map[p].type) for p in entry.parameters]
        host, position, self.capacity = {}, 0, None
        for value_type in parameter_types:
            if isinstance(value_type, RefType):
                paged = None
                if value_type.name == "paged_attention_kv_cache":
                    config = paged_attention_state_config_from_type(value_type)
                    paged, self.capacity = create_paged_attention_state(config), config.max_sequence_length
                tensors = _state_tensors(value_type, paged)
            else:
                dtype = getattr(torch, value_type.dtype.value)
                tensors = [torch.zeros(tuple(d.fixed_value for d in value_type.shape), dtype=dtype)]
            for tensor in tensors:
                host[signature[position]] = tensor
                position += 1
        # States are updated in place; the remaining outputs are the results.
        outputs = [t for t in (_local_type(module.node_map[v].type) for v in entry.outputs)
                   if not isinstance(t, RefType)]
        self.results = [name for name in signature[position:] if name not in pools]
        if len(self.results) != len(outputs):
            raise ValueError(f"{artifact}: signature {signature} does not match {len(outputs)} entry outputs.")
        for name, value_type in zip(self.results, outputs):
            host[name] = torch.zeros(tuple(d.fixed_value for d in value_type.shape),
                                     dtype=getattr(torch, value_type.dtype.value))
        self.first_name = signature[0]
        self.metadata, self.manifest, self.artifact = module.metadata, manifest, artifact
        self._initial = {name: host[name].clone() for name in signature[1:position]}
        self.session = HexagonSession(library, session=index)
        self.views, self.arguments, self._signature = {}, [], signature
        try:
            for name in signature:
                pool = pools.get(name)
                if pool is None:
                    value = host[name]
                    buffer = self.session.allocate(value.numel() * value.element_size())
                    view = buffer.tensor(value.dtype, tuple(value.shape))
                    view.copy_(value)
                else:
                    buffer = self.session.allocate(int(pool["nbytes"]))
                    view = buffer.tensor()
                    if pool["storage"] == "rdata":
                        with open(artifact / manifest["rdata"]["image"], "rb") as image:
                            image.readinto(memoryview(view.numpy()))
                    else:
                        view.zero_()
                self.views[name] = view
                self.arguments.append((buffer, 0))
            # Only the input and the results cross to the host per token; the
            # weights, pools and states stay device-only between launches.
            for (buffer, _), name in zip(self.arguments, signature):
                if name != self.first_name and name not in self.results:
                    self.session.set_host_access(buffer, False)
        except BaseException:
            self.session.close()
            raise
        self.dsp_us = self.host_us = 0.0

    def run(self, first):
        """One launch; returns the result views (aliasing the dmabuf memory)."""
        self.views[self.first_name].copy_(first.reshape(self.views[self.first_name].shape))
        status, dsp_us, host_us = self.session.launch(self.arguments)
        if status:
            raise RuntimeError(f"Hexagon entry returned {status}.")
        self.dsp_us, self.host_us = dsp_us, host_us
        return [self.views[name] for name in self.results]

    def reset(self):
        buffers = {name: buffer for (buffer, _), name in zip(self.arguments, self._signature)}
        for name, value in self._initial.items():
            self.session.set_host_access(buffers[name], True)
            self.views[name].copy_(value)
            self.session.set_host_access(buffers[name], False)

    def close(self):
        self.session.close()


class HexagonPipelineBackend:
    """The serving backend interface (append/sample/rewind/reset/info/close) on cDSP sessions."""

    def __init__(self, parts, *, sampling=SamplingConfig()):
        """``parts``: pipelined artifact directories in order, or (artifact, library) pairs."""
        import torch
        started = time.perf_counter()
        self.parts = []
        try:
            for index, part in enumerate(parts):
                artifact, library = (part, None) if isinstance(part, (str, Path)) else part
                if library is None:
                    manifest = json.loads((Path(artifact) / "artifact.json").read_text())
                    library = Path(artifact) / manifest["codegen"]["library"]
                self.parts.append(HexagonPart(index, artifact, library))
        except BaseException:
            for part in self.parts:
                part.close()
            raise
        if self.parts[0].first_name != "input_ids" or any(p.first_name != "hidden" for p in self.parts[1:]):
            raise ValueError("A Hexagon pipeline starts at input_ids and continues with hidden states.")
        self.vocab_size = int(self.parts[-1].metadata["vocab_size"])
        layers = [index for part in self.parts for index in part.metadata.get("imported_layer_indices", ())]
        if layers != sorted(set(layers)):
            raise ValueError("Pipelined parts must cover distinct layers in order.")
        # The serving checks compare this with the checkpoint's layer count.
        self.model = SimpleNamespace(state_config=SimpleNamespace(num_layers=len(layers)))
        self.history = []
        self.capacity = min(part.capacity for part in self.parts if part.capacity is not None)
        self.sampling = sampling
        self.generator = torch.Generator().manual_seed(sampling.seed)
        self.length, self.closed, self._has_logits = 0, False, False
        self.logits = self.token = None
        self.load_ms = (time.perf_counter() - started) * 1000
        self.recomputed_tokens = 0
        # The first launch of each library rearranges its weights for the DSP
        # kernels (once per load): run it here, not in the first request.
        started = time.perf_counter()
        self.append(0)
        self.reset()
        self.prepare_ms = (time.perf_counter() - started) * 1000

    @classmethod
    def load(cls, parts, **kwargs):
        for key in ("device", "cuda_graph", "warmups"):  # GPU options of the artifact backend
            kwargs.pop(key, None)
        return cls(parts, **kwargs)

    def append(self, token):
        import torch
        self._require_open()
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length >= self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        value = torch.tensor([token], dtype=torch.int32)
        for part in self.parts:
            value, *rest = part.run(value)
        self.logits, self.token = value, rest[0]
        self.length += 1
        self.history.append(token)
        self._has_logits = True

    def sample(self):
        self._require_open()
        if not self._has_logits:
            raise ValueError("Sampling requires logits from the current prefix")
        if self.sampling.temperature != 0:
            return int(sample_logits(self.logits.reshape(1, -1), self.sampling, generator=self.generator).item())
        return int(self.token.reshape(-1)[0])

    def rewind(self, length):
        self._require_open()
        if not 0 <= length <= self.length:
            raise ValueError("Rewind length is outside the current prefix")
        if length == self.length:
            return
        # The GDN recurrent state cannot be rewound: recompute the prefix.
        prefix = self.history[:length]
        self.reset()
        for token in prefix:
            self.append(token)
        self.recomputed_tokens += len(prefix)

    def reset(self):
        self._require_open()
        for part in self.parts:
            part.reset()
        self.length, self._has_logits, self.history = 0, False, []

    def synchronize(self):
        return None

    def info(self):
        import torch
        self._require_open()
        return {"backend": "flagmega", "device": "hexagon-v73", "prefill": "compiled_token_scan", "vllm": False,
                "gpu": f"Hexagon v73 cDSP, {len(self.parts)} FastRPC sessions",
                "recomputed_tokens": self.recomputed_tokens,
                "sessions": len(self.parts), "capacity": self.capacity, "vocab_size": self.vocab_size,
                "parts": [{"artifact": str(p.artifact), "part": p.metadata.get("model_part", "full"),
                           "layers": list(p.metadata.get("imported_layer_indices", ())),
                           "rdata_bytes": p.manifest["rdata"]["nbytes"], "last_dsp_us": p.dsp_us,
                           "last_host_us": p.host_us} for p in self.parts],
                "numerics_profile": self.parts[0].metadata.get("numerics_profile"),
                "load_ms": self.load_ms, "torch": torch.__version__}

    def _require_open(self):
        if self.closed:
            raise ValueError("Generation backend is closed")

    def close(self):
        if not self.closed:
            for part in self.parts:
                part.close()
            self.closed = True


__all__ = ["HexagonPart", "HexagonPipelineBackend"]
