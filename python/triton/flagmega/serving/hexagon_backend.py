# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Text generation over FlagMega artifacts on a Hexagon cDSP (FastRPC).

The decoder may be split into pipelined artifacts (importer ``part`` prefix /
suffix) when one DSP session cannot map every weight: each artifact runs in
its own cDSP session and the hidden state passes between them. Every buffer
is dmabuf shared with the DSP; a token is one synchronous launch per part.
Prefill: with prefill artifacts (importer execution_phase="prefill", one
chunk of tokens per call, the same layer split) each part's decode and
prefill programs are one DSP library (libflagmega_programs.so in the first
prefill set's artifact, codegen.cpp.build.build_hexagon_program_library:
the decode source, then one source per set) in one session, on one rdata
buffer and the same state buffers, so a prompt streams the weights once per
chunk. Several sets of different chunk sizes cover a prompt with the largest
chunks that fit; the prompt's last token (whose logits are sampled) and
whatever no chunk covers run on the decode parts.
Without them prefill is a token scan of the one-token entries. The recurrent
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

    def __init__(self, index, artifact, library, shared_states=None, program=0, session=None, rdata_buffer=None):
        """``shared_states``: another part over the same layers whose state
        buffers, rdata buffer (when this artifact's rdata is a byte prefix of
        its) and session this part uses: ``program`` of that part's
        multi-program library. ``session``: an open session (another part's)
        whose library holds this part as ``program``, with this part's own
        states and rdata (several layer ranges in one cDSP process, each rdata
        its own mapping). rdata_buffer: a buffer of session already
        allocated for this part's rdata pool (a caller mapping every part's
        rdata before any state, so large states cannot split the address
        regions the rdata mappings need)."""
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
        host, position, self.capacity, ref_names = {}, 0, None, []
        for value_type in parameter_types:
            is_state = isinstance(value_type, RefType)
            if is_state:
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
                if is_state:
                    ref_names.append(signature[position])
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
        state_names = set(ref_names)
        if "last_row" in host:  # a last_logits prefill suffix: the head reads this row of the chunk
            host["last_row"].fill_(int(module.metadata.get("tokens_per_call", 1)) - 1)
        if shared_states is not None:
            if set(shared_states._initial) != state_names:
                raise ValueError(f"{artifact}: its state arguments differ from the part it shares them with.")
            for name in state_names:
                if tuple(shared_states.views[name].shape) != tuple(host[name].shape) \
                        or shared_states.views[name].dtype != host[name].dtype:
                    raise ValueError(f"{artifact}: state {name!r} differs from the shared part's.")
        # A shared state is reset by its owner.
        self._initial = {} if shared_states is not None else {name: host[name].clone() for name in state_names}
        self.program = program
        self._prefix_rdata = set()  # rdata digests verified as a prefix of this part's
        self._owns_session = shared_states is None and session is None
        if session is not None and shared_states is not None:
            raise ValueError("A part takes either shared_states or a session, not both.")
        self.session = (session if session is not None else
                        HexagonSession(library, session=index) if shared_states is None else shared_states.session)
        shared_rdata = None
        if shared_states is not None and "rdata" in pools and "rdata" in shared_states._signature:
            owner = shared_states.views["rdata"]
            nbytes = int(pools["rdata"]["nbytes"])
            # Prefill sets of one layer split carry the same rdata image: compare it once.
            digest = (manifest["rdata"].get("sha256"), manifest["rdata"].get("nbytes"))
            if digest[0] is None or digest not in shared_states._prefix_rdata:
                with open(artifact / manifest["rdata"]["image"], "rb") as image:
                    mine = image.read()
                if len(mine) > owner.numel() or mine != owner[:len(mine)].numpy().tobytes():
                    raise ValueError(f"{artifact}: its rdata is not a prefix of the shared part's.")
                shared_states._prefix_rdata.add(digest)
            if nbytes > owner.numel():
                raise ValueError(f"{artifact}: its rdata pool exceeds the shared part's.")
            shared_rdata = shared_states.buffer("rdata"), owner
        self.views, self.arguments, self._signature = {}, [], signature
        allocated = {}
        try:
            # The rdata pool first: one session maps at most ~1.9 GB contiguously,
            # and earlier small mappings fragment that address space.
            for name in sorted(signature, key=lambda name: name != "rdata"):
                pool = pools.get(name)
                if shared_states is not None and name in state_names:
                    buffer = shared_states.buffer(name)
                    view = shared_states.views[name]
                elif shared_rdata is not None and name == "rdata":
                    buffer, view = shared_rdata
                elif pool is None:
                    value = host[name]
                    buffer = self.session.allocate(value.numel() * value.element_size())
                    view = buffer.tensor(value.dtype, tuple(value.shape))
                    view.copy_(value)
                else:
                    if rdata_buffer is not None and pool["storage"] == "rdata":
                        buffer = rdata_buffer
                    else:
                        buffer = self.session.allocate(int(pool["nbytes"]))
                    view = buffer.tensor()
                    if pool["storage"] == "rdata":
                        with open(artifact / manifest["rdata"]["image"], "rb") as image:
                            image.readinto(memoryview(view.numpy()))
                    else:
                        view.zero_()
                self.views[name] = view
                allocated[name] = buffer
            self.arguments = [(allocated[name], 0) for name in signature]
            # Only the input and the results cross to the host per token; the
            # weights, pools and states stay device-only between launches.
            for (buffer, _), name in zip(self.arguments, signature):
                shared = shared_states is not None and (name in state_names or name == "rdata")
                # last_row stays host-visible: a padded prefill chunk sets it per call.
                if name != self.first_name and name not in self.results and name != "last_row" and not shared:
                    self.session.set_host_access(buffer, False)
        except BaseException:
            if self._owns_session:
                self.session.close()
            raise
        self.dsp_us = self.host_us = 0.0

    def buffer(self, name):
        return self.arguments[self._signature.index(name)][0]

    def run(self, first, flags=0, valid=None):
        """One launch; returns the result views (aliasing the dmabuf memory). ``valid``: of a prefill
        chunk's rows, the leading ones that are prompt tokens (the rest are padding, launch flags 4-13)."""
        self.views[self.first_name].copy_(first.reshape(self.views[self.first_name].shape))
        rows = int(self.metadata.get("tokens_per_call", 1))
        if valid is not None and valid != rows:
            if not 0 < valid < rows or valid > 0x3ff:
                raise ValueError(f"{valid} valid rows of a {rows}-row call.")
            flags = int(flags) | (int(valid) << 4)
        if "last_row" in self.views:
            self.views["last_row"].fill_((rows if valid is None else int(valid)) - 1)
        status, dsp_us, host_us = self.session.launch(self.arguments, self.program | (int(flags) << 16))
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
        if self._owns_session:
            self.session.close()


class HexagonPipelineBackend:
    """The serving backend interface (append/sample/rewind/reset/info/close) on cDSP sessions."""

    def __init__(self, parts, *, prefill=(), sampling=SamplingConfig()):
        """``parts``: pipelined artifact directories in order, or (artifact, library)
        pairs; ``prefill``: optional prefill chunk artifacts, one per part, or
        several such sets (one chunk size each, program 1 + set index)."""
        import torch
        started = time.perf_counter()
        self.parts = []
        prefill = list(prefill)
        sets = [prefill] if prefill and isinstance(prefill[0], (str, Path)) else [list(s) for s in prefill]
        try:
            if any(len(artifacts) != len(parts) for artifacts in sets):
                raise ValueError("Prefill artifacts must match the decode parts one to one.")
            for index, part in enumerate(parts):
                artifact, library = (part, None) if isinstance(part, (str, Path)) else part
                if sets:
                    library = Path(sets[0][index]) / "libflagmega_programs.so"
                    if not library.is_file():
                        raise ValueError(f"{library} is missing: build it with build_hexagon_program_library "
                                         "from the decode and prefill sources.")
                if library is None:
                    manifest = json.loads((Path(artifact) / "artifact.json").read_text())
                    library = Path(artifact) / manifest["codegen"]["library"]
                self.parts.append(HexagonPart(index, artifact, library))
            # One list of parts per chunk size, largest first.
            self.prefill_sets = {}
            for number, artifacts in enumerate(sets):
                chain = [HexagonPart(index, artifact, None, shared_states=self.parts[index], program=1 + number)
                         for index, artifact in enumerate(artifacts)]
                chunks = {int(p.metadata.get("tokens_per_call", 1)) for p in chain}
                self.prefill_sets.setdefault(chunks.pop() if len(chunks) == 1 else 0, []).append(chain)
        except BaseException:
            for part in [*self.parts, *(p for c in getattr(self, "prefill_sets", {}).values() for ch in c for p in ch)]:
                part.close()
            raise
        layers_of = lambda part: tuple(part.metadata.get("imported_layer_indices", ()))
        if (0 in self.prefill_sets or 1 in self.prefill_sets
                or any(len(chains) != 1 for chains in self.prefill_sets.values())
                or any([layers_of(p) for p in chain[0]] != [layers_of(p) for p in self.parts]
                       for chain in self.prefill_sets.values())):
            for part in [*(p for chains in self.prefill_sets.values() for c in chains for p in c), *self.parts]:
                part.close()
            raise ValueError("Each prefill set needs one chunk size of at least 2, distinct from the others, "
                             "and the decode parts' layers.")
        self.prefill_sets = {size: chains[0] for size, chains in sorted(self.prefill_sets.items(), reverse=True)}
        self.prefill_parts = [part for chain in self.prefill_sets.values() for part in chain]
        self.prefill_tokens = max(self.prefill_sets, default=0)
        # A prompt's last piece runs padded in a larger chunk only when every
        # prefill program honors the valid-rows launch flag.
        self.prefill_padding = bool(self.prefill_sets) and all(
            "valid-rows/v1" in part.manifest["codegen"].get("hexagon_launch_flags", ()) for part in self.prefill_parts)
        # Prefill sets whose last part ends in logits (last_logits): a prompt's
        # last chunk gives its next-token logits, so every token runs in chunks.
        self.prefill_logits = bool(self.prefill_sets) and all(
            len(chain[-1].results) >= 2 for chain in self.prefill_sets.values())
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
        started_chunk = time.perf_counter()
        self.append(0)  # timed after the first launch (its weight layout)
        self.decode_cost = time.perf_counter() - started_chunk
        # Every launch from an empty prefix: within the context, and the costs comparable.
        for size in self.prefill_sets:
            self.reset()
            self._prefill_chunk([0] * size)
        # The cost (seconds) of a chunk of each size, for planning padded prompts: timed on its
        # second launch (a program's first launch also lays out weights and checks offsets).
        self.prefill_cost = {}
        for size in self.prefill_sets:
            self.reset()
            started_chunk = time.perf_counter()
            self._prefill_chunk([0] * size)
            self.prefill_cost[size] = time.perf_counter() - started_chunk
        self.reset()
        self.prepare_ms = (time.perf_counter() - started) * 1000
        self.prefill_chunks = 0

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

    def _prefill_chunk(self, tokens, head=True, size=None):
        """``size``: the chunk program's rows, when larger than ``tokens`` (the rest padded)."""
        import torch
        size = len(tokens) if size is None else size
        valid = len(tokens)
        # Padding repeats the last token (any vocabulary ID: the padded rows change no state).
        value = torch.tensor(list(tokens) + [tokens[-1]] * (size - valid), dtype=torch.int32)
        for part in self.prefill_sets[size]:
            # Without head: the chunk's next-token logits are not read (a later chunk or token follows).
            value, *rest = part.run(value, 0 if head else 1, valid=valid if valid < size else None)
        if self.prefill_logits:
            self.logits, self.token = value, rest[0]

    def prefill(self, tokens):
        """Run a whole prompt from the empty prefix (the engine's batched prefill)."""
        self._require_open()
        tokens = [int(token) for token in tokens]
        if self.length:
            self.reset()
        if any(not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if len(tokens) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        done = 0
        # The largest chunks that fit; the last prompt token runs on the decode
        # parts (its logits are sampled) unless the chunks end in logits.
        keep = 0 if self.prefill_logits else 1
        sizes = list(self.prefill_sets)
        if self.prefill_padding and self.prefill_logits:
            # Whole chunks of one size, then the rest (2 or more tokens) in one chunk of the
            # smallest size that holds it, its rows after the prompt padded. Every chunk streams
            # all the weights: the plan of the least measured cost (prefill_cost) is taken, else
            # the one of the fewest chunks, then the fewest rows.
            cost = getattr(self, "prefill_cost", None) or {}
            measured = len(cost) == len(sizes)
            decode = getattr(self, "decode_cost", 0.0)
            # The exact plan (largest chunks that fit, a last token on the decode parts) competes.
            exact, left = [], len(tokens)
            for size in sizes:
                while left >= size:
                    exact.append(size)
                    left -= size
            best = ((sum(cost[size] for size in exact) + left * decode if measured else 0.0,
                     len(exact) + left, len(tokens), 1), None, 0, 0)
            for top in sizes:
                whole = len(tokens) // top
                rest = len(tokens) - whole * top
                fits = [size for size in sizes if rest <= size <= 0x3ff]  # valid rows: a 10-bit field
                if rest > 1 and (not fits or whole * top + min(fits) > self.capacity):
                    continue  # a rest no padded chunk may take: the exact plan
                tail = min(fits) if rest > 1 else 0  # one last token runs on the decode parts
                last = rest == 1  # a decode step
                estimate = (whole * cost[top] + (cost[tail] if tail else 0.0) + (decode if last else 0.0)) if measured else 0.0
                key = (estimate, whole + bool(tail) + last, whole * top + tail + last, -top)
                if key < best[0]:
                    best = (key, top, whole, tail)
            if best[1] is not None:
                _, top, whole, tail = best
                for _ in range(whole):
                    self._prefill_chunk(tokens[done:done + top], head=done + top >= len(tokens))
                    done += top
                    self.prefill_chunks += 1
                if tail:
                    self._prefill_chunk(tokens[done:], head=True, size=tail)
                    done = len(tokens)
                    self.prefill_chunks += 1
                keep = len(tokens) - done  # (a last token is appended below)
        for chunk in sizes:
            while len(tokens) - keep - done >= chunk:
                self._prefill_chunk(tokens[done:done + chunk], head=done + chunk >= len(tokens))
                done += chunk
                self.prefill_chunks += 1
        self.length, self.history = done, tokens[:done]
        self._has_logits = bool(done) and self.prefill_logits
        for token in tokens[done:]:
            self.append(token)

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
        return {"backend": "flagmega", "device": "hexagon-v73",
                "prefill": (f"chunks of {', '.join(map(str, self.prefill_sets))}" if self.prefill_sets
                            else "compiled_token_scan"),
                "vllm": False, "prefill_chunks": self.prefill_chunks,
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
            for part in [*self.prefill_parts, *self.parts]:  # importers before owners
                part.close()
            self.closed = True


__all__ = ["HexagonPart", "HexagonPipelineBackend"]
