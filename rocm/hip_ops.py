"""Inference-only gfx1201 kernels, compiled in memory once per active device."""

from __future__ import annotations

import ctypes as ct
import os
import sys
from functools import cache
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

_BIN: Final = Path(sys.prefix) / 'Lib/site-packages/_rocm_sdk_core/bin'
_TILES: Final = (4, 8, 16, 24, 32, 40)


class HipError(RuntimeError):
    """A native API call failed before or during dispatch."""

    def __init__(self, operation: str, status: int, detail: str = '') -> None:
        self.status = status
        super().__init__(f'{operation} failed ({status}): {detail}')


def _check(status: int, operation: str) -> None:
    if status:
        raise HipError(operation, status)


def _compile() -> ct.Array[ct.c_char]:
    """Keep the SDK directory visible while HIPRTC resolves its builtins."""
    with os.add_dll_directory(str(_BIN)):
        rtc = ct.CDLL(str(_BIN / 'hiprtc0717.dll'))
        source = Path(__file__).with_name('kernels.hip').read_bytes()
        program = ct.c_void_p()
        _check(rtc.hiprtcCreateProgram(ct.byref(program), source, b'kernels.hip', 0, None, None),
               'hiprtcCreateProgram')
        try:
            options = (ct.c_char_p * 3)(b'--gpu-architecture=gfx1201', b'-O3', b'-ffp-contract=off')
            status = rtc.hiprtcCompileProgram(program, len(options), options)
            size = ct.c_size_t()
            if status:
                _check(rtc.hiprtcGetProgramLogSize(program, ct.byref(size)), 'hiprtcGetProgramLogSize')
                log = ct.create_string_buffer(size.value)
                _check(rtc.hiprtcGetProgramLog(program, log), 'hiprtcGetProgramLog')
                raise HipError('hiprtcCompileProgram', status, log.value.decode(errors='replace'))
            _check(rtc.hiprtcGetCodeSize(program, ct.byref(size)), 'hiprtcGetCodeSize')
            code = ct.create_string_buffer(size.value)
            _check(rtc.hiprtcGetCode(program, code), 'hiprtcGetCode')
            return code
        finally:
            _check(rtc.hiprtcDestroyProgram(ct.byref(program)), 'hiprtcDestroyProgram')


@cache
def _module(device: int) -> tuple[ct.CDLL, ct.c_void_p]:
    """Keep the module resident for asynchronous launches on this torch device."""
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]
    if arch != 'gfx1201':
        raise HipError('device selection', device, f'expected gfx1201, got {arch}')
    hip = ct.CDLL(str(_BIN / 'amdhip64_7.dll'))
    module = ct.c_void_p()
    _check(hip.hipModuleLoadData(ct.byref(module), _compile()), 'hipModuleLoadData')
    return hip, module


@cache
def _kernel(device: int, name: str) -> tuple[ct.CDLL, ct.c_void_p]:
    hip, module = _module(device)
    function = ct.c_void_p()
    _check(hip.hipModuleGetFunction(ct.byref(function), module, name.encode('ascii')),
           f'hipModuleGetFunction({name})')
    return hip, function


def _launch(name: str, blocks: int, threads: int, *args: Tensor | int) -> None:
    """Pass contiguous tensor pointers and signed int32 scalars in declaration order."""
    device = torch.cuda.current_device()
    for arg in args:
        if isinstance(arg, Tensor):
            if not arg.is_cuda or arg.device.index != device or not arg.is_contiguous():
                raise ValueError(name, 'expected contiguous tensors on the current GPU')
        elif not isinstance(arg, int) or not -(1 << 31) <= arg < (1 << 31):
            raise ValueError(name, 'expected int32 argument', arg)
    if not blocks:
        return
    if not 0 < blocks < (1 << 31) or not 0 < threads <= 1024:
        raise ValueError(name, 'invalid launch dimensions', blocks, threads)
    hip, function = _kernel(device, name)
    stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    values = [ct.c_void_p(a.data_ptr()) if isinstance(a, Tensor) else ct.c_int32(a) for a in args]
    params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
    status = hip.hipModuleLaunchKernel(function, blocks, 1, 1, threads, 1, 1, 0, stream, params, None)
    _check(status, f'hipModuleLaunchKernel({name})')


def softmax_(scores: Tensor, past: int, sliding: bool) -> Tensor:
    """Replace BF16 logits with probabilities; past=-1 disables both masks."""
    rows, heads, keys = scores.shape
    if scores.dtype != torch.bfloat16 or heads != 8 or not 1 <= keys <= 10100:
        raise ValueError('expected BF16 [rows, 8, keys] with 1..10100 keys', scores.shape, scores.dtype)
    if past < -1 or (past >= 0 and past + rows > keys):
        raise ValueError('past must be -1 or a local starting key index', past, rows, keys)
    items = next(n for n in _TILES if keys <= n * 256)
    _launch(f'softmax_{items}', rows * heads, 256, scores, keys, past, sliding)
    return scores


def rotate_norm(x: Tensor, weight: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Fuse weighted RMSNorm and split-half RoPE, rounding through BF16 between them."""
    seq, heads, dim = x.shape
    if dim not in (256, 512) or x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.shape != (dim,):
        raise ValueError('expected BF16 x[seq, heads, 256 or 512] and weight[dim]', x.shape, weight.shape)
    pairs = cos.size(-1)
    if (cos.dtype != torch.float32 or sin.dtype != cos.dtype or cos.shape != sin.shape
            or cos.shape != (seq, 1, pairs) or not 0 < pairs <= dim // 2):
        raise ValueError('expected FP32 rotation tables [seq, 1, pairs]', cos.shape, sin.shape)
    out = torch.empty_like(x)
    _launch('rotate_norm', seq * heads, dim // 2, x, weight, cos, sin, out, heads, pairs)
    return out


def unpack32(data: Tensor, width: int) -> Tensor:
    if width <= 0 or width % 32 or data.dtype != torch.int16 or data.shape != (len(data), width * 5 // 16):
        raise ValueError('invalid G32 buffer', data.shape, width)
    out = torch.empty((len(data), width), device=data.device, dtype=torch.bfloat16)
    words = out.numel() // 8
    _launch('unpack32', (words + 255) // 256, 256, data, out, width // 8, words)
    return out


def sliding_blocks_(scores: Tensor) -> None:
    if scores.dtype != torch.bfloat16 or scores.shape[1:] != (128 * 8, 640):
        raise ValueError('expected BF16 [blocks, 1024, 640]')
    _launch('softmax_4', len(scores) * 1024, 256, scores, 640, 512, 2)


@cache
def _gelu_table() -> Tensor:
    values = torch.arange(65536, dtype=torch.int32, device='cuda').short().view(torch.bfloat16)
    return torch.nn.functional.gelu(values, approximate='tanh')


def gelu_mul_(gate: Tensor, up: Tensor) -> Tensor:
    if gate.dtype != torch.bfloat16 or gate.dtype != up.dtype or gate.shape != up.shape:
        raise ValueError('expected matching BF16 projections')
    size = gate.numel()
    _launch('gelu_mul', (size + 255) // 256, 256, gate, up, _gelu_table(), size)
    return gate
