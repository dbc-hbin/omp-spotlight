"""HIP layers and measured VRAM arena. Independent of PyTorch."""

import ctypes as ct
import os
import sys
from pathlib import Path

os.environ.update(
    GPU_RESOURCE_CACHE_SIZE="0",
    GPU_MAX_RESOURCE_CACHE_SIZE="0",
    GPU_MAX_SUBALLOC_SIZE="0",
    GPU_MAX_HW_QUEUES="2",
    GPU_MAX_SDMA_QUEUES="1",
    GPU_STAGING_BUFFER_SIZE="1",
    HIP_INITIAL_DM_SIZE="1048576",
    OPENBLAS_NUM_THREADS="1",
)
import numpy as np

P, I, ref = ct.c_void_p, ct.c_int, ct.byref
sdk = Path(sys.prefix) / "Lib/site-packages"
_BIN = sdk / "_rocm_sdk_core/bin"
_LIB = sdk / "_rocm_sdk_libraries/bin"
_dirs = [os.add_dll_directory(str(d)) for d in (_BIN, _LIB)]
os.environ["PATH"] = os.pathsep.join((str(_BIN), str(_LIB), os.environ["PATH"]))
os.environ["HIP_PATH"] = str(_BIN.parent)
root = Path(__file__).resolve().parent
hip = ct.CDLL(str(_BIN / "amdhip64_7.dll"))


class HipError(RuntimeError):
    """A native API call failed before or during dispatch."""

    def __init__(self, operation: str, status: int, detail: str = "") -> None:
        self.status = status
        super().__init__(f"{operation} failed ({status}): {detail}")


def _check(status: int, operation: str) -> None:
    if status:
        raise HipError(operation, status)


def _compile() -> ct.Array[ct.c_char]:
    """Keep the SDK directory visible while HIPRTC resolves its builtins."""
    with os.add_dll_directory(str(_BIN)):
        rtc = ct.CDLL(str(_BIN / "hiprtc0717.dll"))
        source = b"\n".join((root / f).read_bytes() for f in ("native.hip", "wmma.hip", "features.hip", "attention.hip"))
        program = ct.c_void_p()
        _check(
            rtc.hiprtcCreateProgram(ct.byref(program), source, b"kernels.hip", 0, None, None), "hiprtcCreateProgram"
        )
        try:
            options = (ct.c_char_p * 3)(b"--gpu-architecture=gfx1201", b"-O3", b"-ffp-contract=off")
            status = rtc.hiprtcCompileProgram(program, len(options), options)
            size = ct.c_size_t()
            if status:
                _check(rtc.hiprtcGetProgramLogSize(program, ct.byref(size)), "hiprtcGetProgramLogSize")
                log = ct.create_string_buffer(size.value)
                _check(rtc.hiprtcGetProgramLog(program, log), "hiprtcGetProgramLog")
                raise HipError("hiprtcCompileProgram", status, log.value.decode(errors="replace"))
            _check(rtc.hiprtcGetCodeSize(program, ct.byref(size)), "hiprtcGetCodeSize")
            code = ct.create_string_buffer(size.value)
            _check(rtc.hiprtcGetCode(program, code), "hiprtcGetCode")
            return code
        finally:
            _check(rtc.hiprtcDestroyProgram(ct.byref(program)), "hiprtcDestroyProgram")


class GPU:
    def __init__(self):
        _check(hip.hipSetDevice(0), "device")
        self.functions = {}
        self.module = P()
        _check(hip.hipModuleLoadData(ref(self.module), _compile()), "module")
        self.stream = P()
        self.dma = P()
        self.done, self.filled = [], []
        for group in (self.done, self.filled):
            for _ in range(2):
                event = P()
                _check(hip.hipEventCreateWithFlags(ref(event), 2), "event")
                group.append(event)
        self.io = P()
        _check(hip.hipHostMalloc(ref(self.io), 88 << 20, 2), "cache transfer")
        self.io_start = 0
        self.pending = []
        self.input_mem = P()
        _check(hip.hipHostMalloc(ref(self.input_mem), 40 << 20, 2), "input transfer")
        self.cpu_offset = 0
        self.offset = self.peak = 0
        self.base = self.size = self.reserved = 0
        self.pins = []
        self.frames = {}

    def begin(self, mib):
        if self.base and self.size >= mib << 20:
            return
        if self.base:
            self.release()
        # A second hardware queue overlaps H2D with compute but costs ~36 MiB
        # on PAL. Release it before allocating a large single-stream workspace.
        if mib > 188:
            self.trim()
        elif not self.dma.value:
            _check(hip.hipStreamCreateWithFlags(ref(self.dma), 1), "dma stream")
        self.size = mib << 20
        self.reserved = max(self.reserved, self.size)
        buf = P()
        _check(hip.hipMalloc(ref(buf), self.size), "arena")
        self.base, self.offset, self.peak = buf.value, 0, 0

    def release(self):
        if self.base:
            self.finish_kv()
            if self.dma.value:
                _check(hip.hipStreamSynchronize(self.dma), "wait")
            _check(hip.hipFree(P(self.base)), "release arena")
            self.base = self.offset = 0

    def trim(self):
        if self.dma.value:
            _check(hip.hipStreamDestroy(self.dma), "release DMA stream")
            self.dma = P()

    def enqueue(self, block, ptr, slot):
        _check(hip.hipStreamWaitEvent(self.dma, self.done[slot], 0), "wait for buffer")
        _check(hip.hipMemcpyAsync(P(ptr), P(block.data), block.size, 1, self.dma), "prefetch")
        _check(hip.hipEventRecord(self.filled[slot], self.dma), "record transfer")

    def pipeline(self, layers, dual):
        dual = dual and bool(self.dma.value)
        width = (max(b.size for b in layers) + 255) & -256
        start = self.alloc(width * (1 + dual))
        if not dual:
            for i, block in enumerate(layers):
                yield i, block.bind(self, start)
            return
        # Both buffers can alias embedding scratch just used on the compute stream.
        for event in self.done:
            _check(hip.hipEventRecord(event, self.stream), "release input scratch")
        self.enqueue(layers[0], start, 0)
        for i, block in enumerate(layers):
            slot = i & 1
            nxt = 1 - slot
            _check(hip.hipStreamWaitEvent(self.stream, self.filled[slot], 0), "wait for layer")
            if i + 1 < len(layers):
                self.enqueue(layers[i + 1], start + nxt * width, nxt)
            yield i, {k: start + slot * width + v for k, v in block.offsets.items()}
            _check(hip.hipEventRecord(self.done[slot], self.stream), "release layer")

    def download_later(self, src, shape, dtype=np.uint16):
        out = np.empty(shape, dtype=dtype)
        if self.io_start + out.nbytes > 88 << 20:
            raise MemoryError("KV staging")
        addr = self.io.value + self.io_start
        _check(hip.hipMemcpyAsync(P(addr), P(src), out.nbytes, 2, self.stream), "download KV")
        self.io_start += out.nbytes
        self.pending.append((out, addr))
        return out

    def finish_kv(self):
        self.sync()
        for out, addr in self.pending:
            ct.memmove(out.ctypes.data, addr, out.nbytes)
        self.pending.clear()
        self.cpu_offset = 0
        self.io_start = 0

    def alloc(self, n):
        off = self.offset
        self.offset += (int(n) + 255) & -256
        self.peak = max(self.peak, self.offset)
        if self.offset > self.size:
            raise MemoryError(self.offset, self.size)
        return self.base + off

    def upload(self, x):
        x = np.ascontiguousarray(x)
        out = self.alloc(x.nbytes)
        if x.nbytes > 40 << 20:
            raise MemoryError("input buffer capacity")
        if self.cpu_offset + x.nbytes > 40 << 20:
            self.sync()
            self.cpu_offset = 0
        source = self.input_mem.value + self.cpu_offset
        ct.memmove(source, x.ctypes.data, x.nbytes)
        self.cpu_offset += (x.nbytes + 255) & -256
        self.send(out, source, x.nbytes)
        return out

    def download(self, addr, shape, dtype=np.uint16):
        x = np.empty(shape, dtype)
        _check(hip.hipMemcpy(P(x.ctypes.data), P(addr), x.nbytes, 2), "download")
        return x

    def sync(self):
        _check(hip.hipStreamSynchronize(self.stream), "sync")

    def func(self, name):
        if name in self.functions:
            return self.functions[name]
        fn = P()
        _check(hip.hipModuleGetFunction(ref(fn), self.module, name.encode()), name)
        self.functions[name] = fn
        return fn

    def launch(self, name, blocks, threads, *args):
        count = len(args)
        # Pop, not get: ctypes can release the GIL during dispatch. A concurrent
        # or reentrant call needs its own frame until HIP has copied the values.
        frame = self.frames.pop(count, None)
        if frame is None:
            slots = tuple(ct.c_void_p() for _ in args)
            params = (ct.c_void_p * count)(*map(ct.addressof, slots))
            frame = slots, params
        else:
            slots, params = frame

        for slot, arg in zip(slots, args):
            # HIP copies the declared argument size. On little-endian x64 the
            # low four bytes also encode signed c_int values, e.g. mask -1.
            if isinstance(arg, int):
                slot.value = arg
            elif isinstance(arg, ct.c_int):
                slot.value = arg.value
            else:
                raise TypeError(f"{name}: expected device address or c_int, got {type(arg).__name__}")

        status = hip.hipModuleLaunchKernel(
            self.func(name), int(blocks), 1, 1, int(threads), 1, 1, 0, self.stream, params, None
        )
        self.frames[count] = frame
        _check(status, name)

    def send(self, dst, src, n):
        _check(hip.hipMemcpyAsync(P(dst), P(src), int(n), 1, self.stream), "send")

    def pinned(self, arr):
        ptr = P()
        _check(hip.hipHostMalloc(ref(ptr), arr.nbytes, 2), "hostMalloc")
        ct.memmove(ptr, arr.ctypes.data, arr.nbytes)
        self.pins.append(ptr)
        return ptr.value

    def write(self, ptr, x):
        if self.io_start + x.nbytes > 88 << 20:
            raise MemoryError("KV restore")
        source = self.io.value + self.io_start
        self.io_start += x.nbytes
        ct.memmove(source, x.ctypes.data, x.nbytes)
        _check(hip.hipMemcpyAsync(P(ptr), P(source), x.nbytes, 1, self.stream), "load cache")
