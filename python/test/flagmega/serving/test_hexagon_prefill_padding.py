# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Hexagon prefill plans: whole chunks, then the prompt's rest in one padded chunk (valid rows)."""

import pytest

from triton.flagmega.serving.hexagon_backend import HexagonPart, HexagonPipelineBackend

SIZES = (288, 256, 224, 192, 160, 128, 96, 64, 32, 16, 8, 4, 2)


def _backend(padding, capacity=8192):
    backend = HexagonPipelineBackend.__new__(HexagonPipelineBackend)
    backend.prefill_sets = {size: [] for size in SIZES}
    backend.prefill_logits, backend.prefill_padding, backend.capacity = True, padding, capacity
    backend.vocab_size, backend.closed, backend.length, backend.prefill_chunks = 1 << 20, False, 0, 0
    backend.calls = []
    backend._prefill_chunk = lambda tokens, head=True, size=None: backend.calls.append(
        ("chunk", len(tokens), size or len(tokens), head))
    backend.append = lambda token: backend.calls.append(("decode", 1, 1, True))
    return backend


@pytest.mark.parametrize("length, plan", [
    (288, [("chunk", 288, 288, True)]),
    (300, [("chunk", 288, 288, False), ("chunk", 12, 16, True)]),
    (500, [("chunk", 288, 288, False), ("chunk", 212, 224, True)]),
    (1500, [("chunk", 288, 288, False)] * 5 + [("chunk", 60, 64, True)]),
    (960, [("chunk", 288, 288, False)] * 3 + [("chunk", 96, 96, True)]),
    (289, [("chunk", 288, 288, False), ("decode", 1, 1, True)]),
    (3, [("chunk", 3, 4, True)]),
    (1, [("decode", 1, 1, True)]),
])
def test_padded_plan(length, plan):
    backend = _backend(True)
    backend.prefill(list(range(length)))
    assert backend.calls == plan
    assert backend.prefill_chunks == sum(kind == "chunk" for kind, *_ in plan)


def test_unpadded_plan_is_unchanged():
    backend = _backend(False)
    backend.prefill(list(range(300)))
    assert backend.calls == [("chunk", 288, 288, False), ("chunk", 8, 8, False), ("chunk", 4, 4, True)]


def test_padding_stays_inside_the_context():
    backend = _backend(True, capacity=300)
    backend.prefill(list(range(300)))  # 288 + 16 would pass the context: exact chunks instead
    assert backend.calls == [("chunk", 288, 288, False), ("chunk", 8, 8, False), ("chunk", 4, 4, True)]




def test_run_encodes_valid_rows_and_the_last_row():
    import torch
    part = HexagonPart.__new__(HexagonPart)
    part.first_name, part.results, part.metadata, part.program = "input_ids", ["logits"], {"tokens_per_call": 16}, 0
    part.views = {"input_ids": torch.zeros(16, dtype=torch.int32), "last_row": torch.zeros(1, dtype=torch.int32),
                  "logits": torch.zeros(4)}
    launched = []

    class Session:
        def launch(self, arguments, program):
            launched.append(program)
            return 0, 1, 1.0

    part.session, part.arguments = Session(), []
    part.run(torch.arange(16, dtype=torch.int32), 0, valid=12)
    assert launched[-1] == (12 << 4) << 16 and int(part.views["last_row"]) == 11
    part.run(torch.arange(16, dtype=torch.int32), 1)
    assert launched[-1] == 1 << 16 and int(part.views["last_row"]) == 15
    with pytest.raises(ValueError):
        part.run(torch.arange(16, dtype=torch.int32), 0, valid=17)


# Chunk costs (s) close to the QCS9075 measurements: 320-row chunks cost a little more per row.
COST = {320: 0.607, 288: 0.552, 256: 0.500, 224: 0.452, 192: 0.410, 160: 0.360, 128: 0.320, 96: 0.236,
        64: 0.200, 32: 0.180, 16: 0.170, 8: 0.165, 4: 0.160, 2: 0.158}


def _measured(capacity=8192):
    backend = _backend(True, capacity)
    backend.prefill_sets = {size: [] for size in COST}
    backend.prefill_cost, backend.decode_cost = dict(COST), 0.11
    return backend


@pytest.mark.parametrize("length, plan", [
    (960, [("chunk", 320, 320, False)] * 2 + [("chunk", 320, 320, True)]),
    (2304, [("chunk", 288, 288, False)] * 7 + [("chunk", 288, 288, True)]),
    (300, [("chunk", 300, 320, True)]),
    (289, [("chunk", 289, 320, True)]),  # one 320-row chunk: cheaper than 288 rows and a decode step
])
def test_measured_costs_choose_the_plan(length, plan):
    backend = _measured()
    backend.prefill(list(range(length)))
    assert backend.calls == plan


def test_measured_costs_keep_the_exact_plan_when_it_is_cheaper():
    backend = _measured(capacity=300)  # no padded chunk fits after 288
    backend.prefill(list(range(300)))
    assert backend.calls == [("chunk", 288, 288, False), ("chunk", 8, 8, False), ("chunk", 4, 4, True)]


def test_valid_rows_claimed_only_when_every_kernel_honors_it():
    from triton.flagmega.codegen.cpp.renderer import _hexagon_valid_rows
    kernels = [{"family": "norm_apply", "variant": "local"}, {"family": "qkv_rope_with_cache", "variant": "decode"},
               {"family": "gdn_convolution", "variant": "persistent"}, {"family": "gdn_recurrent", "variant": "persistent"},
               {"family": "paged_attention_partial", "variant": "decode_t16"}]
    assert _hexagon_valid_rows({"render_calls": kernels})
    # an unfused cache update advances the sequence by every row of the call
    assert not _hexagon_valid_rows({"render_calls": kernels + [{"family": "update_paged_attention_kv_cache",
                                                                "variant": "decode"}]})
    assert not _hexagon_valid_rows({"render_calls": []})


def test_padded_tail_stays_inside_the_valid_rows_field():
    backend = _backend(True)
    backend.prefill_sets = {size: [] for size in (2048, 16)}
    backend.prefill(list(range(2048 + 1000)))  # 1000 rows would need a 2048-row tail (> 1023 valid rows)
    assert all(kind == "decode" or size <= 0x3ff or valid == size for kind, valid, size, _ in backend.calls)
    assert sum(valid for kind, valid, size, _ in backend.calls) == 3048
