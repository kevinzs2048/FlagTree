# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Target-selected decode numerics: native int16 activation quantization,
configurable KV cache and GDN convolution element types, and the profiles."""

import pytest
import torch

from triton.flagmega.errors import EvaluationError, IRSchemaError
from triton.flagmega.ir import DType, tensor_type
from triton.flagmega.ir.ops.math._block_scaled import (
    normalize_block_scaled_precision, quantize_native_activation, verify_block_scaled_precision_inputs,
)
from triton.flagmega.ir.ops.nn._gdn_state import GatedDeltaNetStateConfig, create_gdn_state
from triton.flagmega.ir.ops.nn._paged_attention_state import (
    PagedAttentionStateConfig, create_paged_attention_state, paged_attention_state_config_from_type,
)
from triton.flagmega.importer.numerics.dense_decode import (
    FLAGMEGA_BF16, HEXAGON_V73_DECODE, DenseDecodeNumerics, dense_decode_numerics,
)


def test_int16_block32_rounds_each_32_block_to_its_own_scale():
    value = torch.tensor([[1.0] * 31 + [3.0] + [0.0] * 32 + [-2.0, 0.5] + [0.25] * 30])
    quantized = quantize_native_activation(value, "int16_block32")
    blocks = value.reshape(3, 32)
    scale = blocks.abs().amax(-1, keepdim=True) / 32767.0
    inverse = torch.where(scale > 0, 1 / scale, torch.zeros_like(scale))
    expected = (torch.round(blocks * inverse).clamp(-32767, 32767) * scale).reshape(1, 96)
    assert torch.equal(quantized, expected)
    assert torch.equal(quantized[0, 32:64], torch.zeros(32))  # an all-zero block stays zero
    assert quantized[0, 31] == 3.0 and quantized[0, 64] == -2.0  # block maxima are exact


def test_int16_block32_rejects_partial_blocks_and_leaves_other_modes():
    with pytest.raises(EvaluationError):
        quantize_native_activation(torch.ones(1, 40), "int16_block32")
    value = torch.randn(1, 64)
    assert quantize_native_activation(value, "dynamic_fp8") is value


def test_int16_block32_requires_native_weights():
    assert normalize_block_scaled_precision(
        {"activation_quantization": "int16_block32", "weight_encoding": "Q8_0"}, "Op") == {
            "activation_quantization": "int16_block32"}
    with pytest.raises(IRSchemaError, match="native GGUF"):
        normalize_block_scaled_precision({"activation_quantization": "int16_block32"}, "Op")
    with pytest.raises(IRSchemaError, match="native GGUF"):
        normalize_block_scaled_precision({"activation_quantization": "int16_block32", "weight_encoding": "Q8_0",
                                          "weight_dequant_dtype": "float16"}, "Op")


def test_int16_block32_input_contract():
    weight = tensor_type(DType.UINT8, (8, 34 * 2))
    scale = tensor_type(DType.FLOAT32, (1, 1))
    attrs = {"activation_quantization": "int16_block32", "weight_encoding": "Q8_0"}
    verify_block_scaled_precision_inputs(tensor_type(DType.FLOAT32, (1, 64)), weight, scale, attrs, "Op")
    with pytest.raises(IRSchemaError):
        verify_block_scaled_precision_inputs(tensor_type(DType.INT32, (1, 64)), weight, scale, attrs, "Op")


@pytest.mark.parametrize("dtype, torch_dtype", [(DType.BFLOAT16, torch.bfloat16), (DType.FLOAT16, torch.float16)])
def test_paged_cache_element_type_round_trips(dtype, torch_dtype):
    config = PagedAttentionStateConfig(2, 2, 32, block_size=16, num_blocks=2, cache_dtype=dtype)
    assert config.cache_type.dtype.elem_type == dtype
    assert paged_attention_state_config_from_type(config.ref_type) == config
    state = create_paged_attention_state(config)
    assert state.kv_caches.dtype == torch_dtype
    state.update(torch.ones(2, 32), cache_kind="key", layer_id=0)
    state.update(torch.ones(2, 32), cache_kind="value", layer_id=0, advance_sequence=True)
    keys, values = state.gather(layer_id=0)
    assert keys.dtype == torch_dtype and keys.shape == (1, 2, 32)


def test_paged_cache_rejects_other_element_types():
    with pytest.raises(IRSchemaError, match="bfloat16 or float16"):
        PagedAttentionStateConfig(1, 1, 8, cache_dtype=DType.FLOAT32)


def test_paged_cache_default_is_unchanged():
    assert PagedAttentionStateConfig(1, 1, 8).cache_dtype == DType.BFLOAT16


@pytest.mark.parametrize("dtype, torch_dtype", [(DType.BFLOAT16, torch.bfloat16), (DType.FLOAT32, torch.float32)])
def test_gdn_convolution_state_follows_its_config(dtype, torch_dtype):
    config = GatedDeltaNetStateConfig(1, 2, 4, 8, 8, 4, 64, activation_dtype=dtype)
    state = create_gdn_state(config)
    assert state.convolution.dtype == torch_dtype and state.recurrent.dtype == torch.float32
    state.validate()
    with pytest.raises(EvaluationError):
        create_gdn_state(config, activation_dtype=torch.float16)


def test_gdn_convolution_state_rejects_integer_types():
    with pytest.raises(IRSchemaError):
        GatedDeltaNetStateConfig(1, 2, 4, 8, 8, 4, 64, activation_dtype=DType.INT32)


def test_numerics_profiles():
    assert dense_decode_numerics(None) is FLAGMEGA_BF16
    assert (FLAGMEGA_BF16.hidden, FLAGMEGA_BF16.kv_cache, FLAGMEGA_BF16.activation_quantization) == (
        "bfloat16", "bfloat16", None)
    assert dense_decode_numerics("hexagon-v73-decode") is HEXAGON_V73_DECODE
    assert (HEXAGON_V73_DECODE.hidden, HEXAGON_V73_DECODE.activation_quantization,
            HEXAGON_V73_DECODE.kv_cache, HEXAGON_V73_DECODE.convolution_state) == (
                "float32", "int16_block32", "float16", "float32")
    with pytest.raises(ValueError):
        dense_decode_numerics("no-such-profile")
    with pytest.raises(ValueError):
        DenseDecodeNumerics("bad", kv_cache="float32")


def test_gdn_recurrent_projection_quantization_requires_native_weights():
    from triton.flagmega.ir.ops.nn.gdn_recurrent_core import GatedDeltaNetRecurrentCore
    base = {"num_key_heads": 1, "num_value_heads": 1, "key_head_dim": 8, "value_head_dim": 8, "epsilon": 1e-6}
    attrs = GatedDeltaNetRecurrentCore.normalize_attrs({**base, "b_weight_encoding": "Q8_0", "a_weight_encoding": "Q8_0",
                                                        "projection_activation_quantization": "int16_block32"})
    assert attrs["projection_activation_quantization"] == "int16_block32"
    with pytest.raises(IRSchemaError):
        GatedDeltaNetRecurrentCore.normalize_attrs({**base, "projection_activation_quantization": "int16_block32"})


def test_native_embedding_output_type():
    from triton.flagmega.ir.ops.math._quantized import decode_native_rows
    from triton.flagmega.ir.ops.nn.embedding import Embedding, embedding
    scales = torch.tensor([0.01, -0.02, 0.0, 0.03] * 2, dtype=torch.float16).view(torch.uint8).reshape(8, 2)
    codes = torch.arange(-128, 128, dtype=torch.int16).repeat(1)[:256].to(torch.int8).view(torch.uint8).reshape(8, 32)
    table = torch.cat((scales, codes), dim=1).reshape(4, 68)
    rows = embedding(torch.tensor([2, 1]), table, weight_encoding="Q8_0", output_dtype=torch.float32)
    assert rows.dtype == torch.float32 and torch.equal(rows, decode_native_rows(table, "Q8_0")[[2, 1]])
    assert Embedding.normalize_attrs({"weight_encoding": "Q8_0", "output_data_type": "float32"})[
        "output_data_type"] == "float32"
    with pytest.raises(IRSchemaError):
        Embedding.normalize_attrs({"output_data_type": "float32"})
