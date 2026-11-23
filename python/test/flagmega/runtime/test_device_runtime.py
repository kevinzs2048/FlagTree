# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""The device runtime interface: registry mapping, and the CUDA-like family's
one-to-one delegation to torch.cuda (checked without a GPU)."""

import pytest
import torch

from triton.flagmega.errors import RuntimeContractError
from triton.flagmega.runtime.device import (
    CudaLikeRuntime, HostRuntime, device_runtime, device_type_of, register_device_runtime,
)


@pytest.mark.parametrize("device, kind", [
    ("cuda", "cuda"), ("cuda:1", "cuda"), (torch.device("cuda", 0), "cuda"), (0, "cuda"), (None, "cuda"),
    ("cpu", "cpu"), (torch.device("cpu"), "cpu"),
])
def test_device_type_of(device, kind):
    assert device_type_of(device) == kind


def test_registry_returns_one_instance_per_family():
    assert isinstance(device_runtime("cuda:0"), CudaLikeRuntime)
    assert device_runtime("cuda:0") is device_runtime(torch.device("cuda", 1))
    assert isinstance(device_runtime("cpu"), HostRuntime)


def test_unknown_device_type_is_rejected():
    with pytest.raises(RuntimeContractError, match="no-such-device"):
        device_runtime("no-such-device:0")


def test_duplicate_registration_is_rejected():
    with pytest.raises(ValueError):
        register_device_runtime("cuda", CudaLikeRuntime)


# Each interface method, its torch.cuda counterpart, call arguments and the expected forwarded call.
_DELEGATION = [
    ("is_available", "is_available", (), {}, ((), {})),
    ("device_scope", "device", ("cuda:1",), {}, (("cuda:1",), {})),
    ("current_device", "current_device", (), {}, ((), {})),
    ("device_properties", "get_device_properties", ("cuda:0",), {}, (("cuda:0",), {})),
    ("device_capability", "get_device_capability", ("cuda:0",), {}, (("cuda:0",), {})),
    ("device_name", "get_device_name", ("cuda:0",), {}, (("cuda:0",), {})),
    ("current_stream", "current_stream", ("cuda:0",), {}, (("cuda:0",), {})),
    ("default_stream", "default_stream", ("cuda:0",), {}, (("cuda:0",), {})),
    ("external_stream", "ExternalStream", (1234,), {"device": "cuda:0"}, ((1234,), {"device": "cuda:0"})),
    ("new_stream", "Stream", (), {"device": "cuda:0", "priority": -1}, ((), {"device": "cuda:0", "priority": -1})),
    ("stream_scope", "stream", ("S",), {}, (("S",), {})),
    ("new_event", "Event", (), {"enable_timing": True}, ((), {"enable_timing": True})),
    ("synchronize", "synchronize", ("cuda:0",), {}, (("cuda:0",), {})),
    ("is_capturing", "is_current_stream_capturing", (), {}, ((), {})),
    ("new_graph", "CUDAGraph", (), {}, ((), {})),
    ("graph_capture", "graph", ("G",), {"stream": "S"}, (("G",), {"stream": "S"})),
    ("memory_allocated", "memory_allocated", ("cuda:0",), {}, (("cuda:0",), {})),
    ("max_memory_allocated", "max_memory_allocated", ("cuda:0",), {}, (("cuda:0",), {})),
]


@pytest.mark.parametrize("method, cuda_name, args, kwargs, expected", _DELEGATION, ids=[row[0] for row in _DELEGATION])
def test_cuda_like_delegates_to_the_same_torch_cuda_call(monkeypatch, method, cuda_name, args, kwargs, expected):
    calls = []
    sentinel = object()

    def recorder(*a, **k):
        calls.append((a, k))
        return sentinel

    monkeypatch.setattr(torch.cuda, cuda_name, recorder)
    result = getattr(CudaLikeRuntime(), method)(*args, **kwargs)
    assert calls == [expected]
    if method != "synchronize":
        assert result is sentinel


def test_cuda_like_stream_handle_and_addresses():
    class Stream:
        cuda_stream = 77
    runtime = CudaLikeRuntime()
    assert runtime.stream_handle(Stream()) == 77
    tensor = runtime.empty((4,), dtype=torch.int32, device="cpu")
    assert runtime.device_address(tensor) == tensor.data_ptr()


def test_host_runtime_is_synchronous_and_graphless():
    host = HostRuntime()
    assert host.is_available() and not host.is_capturing() and not host.supports_graph_capture
    with host.device_scope("cpu"), host.stream_scope(host.current_stream()):
        host.synchronize("cpu")
    assert host.stream_handle(host.current_stream()) == 0
    with pytest.raises(RuntimeContractError):
        host.new_graph()
    tensor = host.empty((3,), dtype=torch.float32, device="cpu")
    assert host.device_address(tensor) == tensor.data_ptr()
