# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Top-k routed experts over native GGUF expert stacks (Qwen3.5/3.6 MoE).

For every token row t: logits = router_weight x_t (FP32), p = softmax(logits) over the experts, the top_k
experts by p, their probabilities renormalized to sum to one (``normalize``), and

    result[t] = sum_k w_k * down_e(silu(gate_e(x_t)) * up_e(x_t)) + sigmoid(shared_gate_weight . x_t) * shared[t]

with gate_e, up_e: [intermediate, hidden] and down_e: [hidden, intermediate] slices of the stacked
[experts, rows, row_bytes] UINT8 native matrices (``*_encoding``: Q4_K, Q5_K, Q6_K or Q8_0). Each
projection has the numerics of the dense native GGUF projection (F.math.block_scaled_matmul with the
same encoding and activation quantization). The result is FP32.
"""

from triton.flagmega.errors import IRSchemaError
from triton.flagmega.ir.distributed_inference import tensor_of
from triton.flagmega.ir.model import DistributedType, tensor_type
from triton.flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from triton.flagmega.ir.type_pattern import has_rank, is_tensor
from triton.flagmega.ir.types import DType

_ENCODINGS = ("Q4_K", "Q5_K", "Q6_K", "Q8_0")


@op_definition("nn.routed_experts", namespace="nn", functional_name="routed_experts", display_name="NN.RoutedExperts")
class RoutedExperts(OpDefinition):
    supports_broadcast_lifting = False
    value = input_parameter(is_tensor() & has_rank(2))
    router_weight = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(3))
    up_weight = input_parameter(is_tensor() & has_rank(3))
    down_weight = input_parameter(is_tensor() & has_rank(3))
    shared = input_parameter(is_tensor() & has_rank(2))
    shared_gate_weight = input_parameter(is_tensor() & has_rank(1))
    top_k = attribute_parameter()
    intermediate_size = attribute_parameter()
    gate_encoding = attribute_parameter()
    up_encoding = attribute_parameter()
    down_encoding = attribute_parameter()
    activation_quantization = attribute_parameter(default=None)
    normalize = attribute_parameter(default=True)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("top_k", "intermediate_size"):
            if isinstance(attrs[name], bool) or not isinstance(attrs[name], int) or attrs[name] <= 0:
                raise IRSchemaError(f"RoutedExperts {name} must be a positive integer.")
        for name in ("gate_encoding", "up_encoding", "down_encoding"):
            if attrs[name] not in _ENCODINGS:
                raise IRSchemaError(f"RoutedExperts {name} must be one of {_ENCODINGS}.")
        if attrs["activation_quantization"] not in (None, "int16_block32", "int8_block32"):
            raise IRSchemaError("RoutedExperts activation_quantization must be None, int16_block32 or int8_block32.")
        attrs["normalize"] = bool(attrs["normalize"])
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        value, router = tensor_of(source), tensor_of(cls.router_weight.type_of(inputs))
        shared, shared_gate = tensor_of(cls.shared.type_of(inputs)), tensor_of(cls.shared_gate_weight.type_of(inputs))
        gate, up, down = (tensor_of(p.type_of(inputs)) for p in (cls.gate_weight, cls.up_weight, cls.down_weight))
        if value.dtype not in {DType.BFLOAT16, DType.FLOAT32} or router.dtype != DType.FLOAT32 \
                or shared_gate.dtype != DType.FLOAT32 or shared.dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("RoutedExperts requires BF16/FP32 values and FP32 router and shared-gate weights.")
        if router.shape[1] != value.shape[1] or shared.shape != value.shape or shared_gate.shape[0] != value.shape[1]:
            raise IRSchemaError("RoutedExperts router, shared output and shared gate must match the hidden size.")
        if any(w.dtype != DType.UINT8 for w in (gate, up, down)):
            raise IRSchemaError("RoutedExperts expert stacks are native UINT8 GGUF rows.")
        experts = router.shape[0]
        if not all(w.shape[0] == experts for w in (gate, up, down)) or gate.shape != up.shape:
            raise IRSchemaError("RoutedExperts expert stacks must agree with the router's expert count.")
        if not (experts.is_fixed and attrs["top_k"] <= experts.fixed_value):
            raise IRSchemaError("RoutedExperts top_k must not exceed the expert count.")
        if gate.shape[1].fixed_value != attrs["intermediate_size"] or down.shape[1] != value.shape[1]:
            raise IRSchemaError("RoutedExperts gate/up rows are the intermediate size, down rows the hidden size.")
        result = tensor_type(DType.FLOAT32, value.shape)
        if isinstance(source, DistributedType):
            return DistributedType(result, source.axis_policies, source.placement)
        return result

    @classmethod
    def evaluate(cls, node, arguments, context):
        import torch
        from triton.flagmega.ir.ops.math._block_scaled import block_scaled_linear
        attrs = node.attrs
        value = cls.value.read(arguments)
        logits = value.float() @ cls.router_weight.read(arguments).float().T
        shared = cls.shared.read(arguments).float()
        shared_gate = torch.sigmoid(value.float() @ cls.shared_gate_weight.read(arguments).float())
        stacks = {name: getattr(cls, name + "_weight").read(arguments) for name in ("gate", "up", "down")}
        hidden, inter, top_k = value.shape[1], attrs["intermediate_size"], attrs["top_k"]
        quant = {} if attrs["activation_quantization"] is None else {"activation_quantization": attrs["activation_quantization"]}

        def project(x, name, expert, n, k):
            scale = torch.ones(((n + 127) // 128, (k + 127) // 128), dtype=torch.float32)
            return block_scaled_linear(x[None, :], stacks[name][expert], scale, block_n=128, block_k=128,
                                       output_dtype=torch.float32, weight_encoding=attrs[name + "_encoding"],
                                       **quant)[0]

        result = torch.zeros((value.shape[0], hidden), dtype=torch.float32)
        probabilities = logits.softmax(dim=-1)
        for t in range(value.shape[0]):
            weights, ids = probabilities[t].topk(top_k)
            if attrs["normalize"]:
                weights = weights / weights.sum()
            x = value[t]
            for weight, expert in zip(weights.tolist(), ids.tolist()):
                gate = project(x, "gate", expert, inter, hidden)
                up = project(x, "up", expert, inter, hidden)
                activation = gate * torch.sigmoid(gate) * up
                result[t] += weight * project(activation, "down", expert, hidden, inter)
            result[t] += shared_gate[t] * shared[t]
        return result

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("routed-experts", "top-k"))


__all__ = ["RoutedExperts"]
