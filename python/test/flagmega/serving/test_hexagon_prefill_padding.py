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
