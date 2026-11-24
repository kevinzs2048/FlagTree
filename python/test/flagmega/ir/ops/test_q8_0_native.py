# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Native GGUF Q8_0 weights: block layout, decoding (bit-identical to gguf-py),
and the IR ops that consume native encodings."""

import os

import numpy as np
import pytest
import torch

from triton.flagmega.ir import DType, tensor_type
from triton.flagmega.ir.ops.math._quantized import (
    BLOCK_BYTES, BLOCK_ELEMENTS, decode_native_rows, matrix_width, native_linear,
)
from triton.flagmega.ir.ops.math._block_scaled import block_scaled_linear
from triton.flagmega.ir.ops.nn.embedding import embedding


def q8_0_rows(rows, k, seed=0):
    """Random Q8_0 rows: finite FP16 scales (incl. zero and negative) and full int8 codes."""
    generator = np.random.default_rng(seed)
    blocks = rows * (k // 32)
    scales = generator.uniform(-0.05, 0.05, blocks).astype(np.float16)
    scales[::17] = 0
    codes = generator.integers(-128, 128, (blocks, 32), dtype=np.int8)
    packed = np.concatenate((scales.view(np.uint8).reshape(blocks, 2), codes.view(np.uint8)), axis=1)
    return torch.from_numpy(packed.reshape(rows, (k // 32) * 34).copy())


def test_q8_0_block_layout():
    assert BLOCK_BYTES["Q8_0"] == 34 and BLOCK_ELEMENTS["Q8_0"] == 32
    assert BLOCK_BYTES["IQ4_XS"] == 136 and BLOCK_ELEMENTS["IQ4_XS"] == 256


def test_q8_0_logical_width():
    weight = tensor_type(DType.UINT8, (8, 34 * 80))
    assert matrix_width(weight, "Q8_0").fixed_value == 2560
    from triton.flagmega.errors import IRSchemaError
    with pytest.raises(IRSchemaError, match="Q8_0"):
        matrix_width(tensor_type(DType.UINT8, (8, 35)), "Q8_0")


def test_q8_0_decode_is_scale_times_code():
    weight = q8_0_rows(3, 64)
    decoded = decode_native_rows(weight, "Q8_0")
    blocks = weight.numpy().reshape(3, 2, 34)
    scale = blocks[..., :2].copy().view(np.float16).astype(np.float32)
    codes = blocks[..., 2:].copy().view(np.int8).astype(np.float32)
    assert decoded.dtype == torch.float32 and decoded.shape == (3, 64)
    assert np.array_equal(decoded.numpy(), (scale * codes).reshape(3, 64))


def test_q8_0_decode_matches_gguf_py_bit_for_bit():
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize
    weight = q8_0_rows(16, 256, seed=3)
    expected = dequantize(weight.numpy(), gguf.GGMLQuantizationType.Q8_0)
    assert np.array_equal(decode_native_rows(weight, "Q8_0").numpy().view(np.uint32),
                          expected.astype(np.float32).view(np.uint32))


@pytest.mark.skipif(not os.environ.get("FLAGMEGA_TEST_Q8_0_GGUF"), reason="set FLAGMEGA_TEST_Q8_0_GGUF to a Q8_0 .gguf")
def test_q8_0_checkpoint_tensors_match_gguf_py():
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize
    reader = gguf.GGUFReader(os.environ["FLAGMEGA_TEST_Q8_0_GGUF"])
    checked = 0
    for tensor in reader.tensors:
        if tensor.tensor_type.name != "Q8_0" or checked >= 4:
            continue
        rows = np.asarray(tensor.data)[:64]
        expected = dequantize(rows, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
        decoded = decode_native_rows(torch.from_numpy(rows.copy()), "Q8_0").numpy()
        assert np.array_equal(decoded.view(np.uint32), expected.view(np.uint32)), tensor.name
        checked += 1
    assert checked == 4


def test_q8_0_native_projection_reference():
    weight = q8_0_rows(6, 128, seed=5)
    value = torch.randn(2, 128)
    expected = value @ decode_native_rows(weight, "Q8_0").T
    assert torch.equal(native_linear(value, weight, "Q8_0", output_dtype=torch.float32), expected)
    scale = torch.ones((1, 1), dtype=torch.float32)
    projected = block_scaled_linear(value, weight, scale, block_n=128, block_k=128,
                                    output_dtype=torch.float32, weight_encoding="Q8_0")
    assert torch.equal(projected, expected)


def test_q8_0_embedding_rows():
    table = q8_0_rows(10, 64, seed=7)
    ids = torch.tensor([3, 0, 9], dtype=torch.int32)
    rows = embedding(ids, table, weight_encoding="Q8_0")
    assert torch.equal(rows, decode_native_rows(table, "Q8_0")[[3, 0, 9]].bfloat16())
