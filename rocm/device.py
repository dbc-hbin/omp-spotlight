"""Shared native dispatch and measured VRAM arena. Independent of PyTorch."""

import ctypes as ct
import os
import sys
from pathlib import Path

from backend import BACKEND

os.environ["OPENBLAS_NUM_THREADS"] = "1"
if BACKEND == "rocm":
    os.environ.update(
        GPU_RESOURCE_CACHE_SIZE="0",
        GPU_MAX_RESOURCE_CACHE_SIZE="0",
        GPU_MAX_SUBALLOC_SIZE="0",
        GPU_MAX_HW_QUEUES="2",
        GPU_MAX_SDMA_QUEUES="1",
        GPU_STAGING_BUFFER_SIZE="1",
        HIP_INITIAL_DM_SIZE="1048576",
    )
import numpy as np

P, I, ref = ct.c_void_p, ct.c_int, ct.byref
root = Path(__file__).resolve().parent
if BACKEND == "cuda":
    from cuda_driver import CudaDriver
else:
    sdk = Path(sys.prefix) / "Lib/site-packages"
    _BIN = sdk / "_rocm_sdk_core/bin"
    _LIB = sdk / "_rocm_sdk_libraries/bin"
    _dirs = [os.add_dll_directory(str(d)) for d in (_BIN, _LIB)]
    os.environ["PATH"] = os.pathsep.join((str(_BIN), str(_LIB), os.environ["PATH"]))
    os.environ["HIP_PATH"] = str(_BIN.parent)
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


class _HipDriver:
    address = P
    host_flags = 2
    check = staticmethod(_check)

    def __init__(self):
        _check(hip.hipSetDevice(0), "device")
        self.module = P()
        _check(hip.hipModuleLoadData(ref(self.module), _compile()), "module")
        self.get_function = hip.hipModuleGetFunction
        self.launch_kernel = hip.hipModuleLaunchKernel
        self.host_alloc = hip.hipHostMalloc
        self.mem_alloc = hip.hipMalloc
        self.mem_free = hip.hipFree
        self.event_create = hip.hipEventCreateWithFlags
        self.record = hip.hipEventRecord
        self.wait_event = hip.hipStreamWaitEvent
        self.stream_create = hip.hipStreamCreateWithFlags
        self.stream_destroy = hip.hipStreamDestroy
        self.stream_sync = hip.hipStreamSynchronize

    @staticmethod
    def h2d_async(dst, src, size, stream):
        return hip.hipMemcpyAsync(P(dst), P(src), size, 1, stream)

    @staticmethod
    def d2h_async(dst, src, size, stream):
        return hip.hipMemcpyAsync(P(dst), P(src), size, 2, stream)

    @staticmethod
    def d2h(dst, src, size):
        return hip.hipMemcpy(P(dst), P(src), size, 2)


class GPU:
    def __init__(self):
        self.driver = CudaDriver() if BACKEND == "cuda" else _HipDriver()
        self.check = self.driver.check
        self.functions = {}
        self.stream = P()
        self.dma = P()
        self.done, self.filled = [], []
        for group in (self.done, self.filled):
            for _ in range(2):
                event = P()
                self.check(self.driver.event_create(ref(event), 2), "event")
                group.append(event)
        self.io = P()
        self.check(self.driver.host_alloc(ref(self.io), 88 << 20, self.driver.host_flags), "cache transfer")
        self.io_start = 0
        self.pending = []
        self.input_mem = P()
        self.check(self.driver.host_alloc(ref(self.input_mem), 40 << 20, self.driver.host_flags), "input transfer")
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
            self.check(self.driver.stream_create(ref(self.dma), 1), "dma stream")
        self.size = mib << 20
        self.reserved = max(self.reserved, self.size)
        buf = self.driver.address()
        self.check(self.driver.mem_alloc(ref(buf), self.size), "arena")
        self.base, self.offset, self.peak = buf.value, 0, 0

    def release(self):
        if self.base:
            self.finish_kv()
            if self.dma.value:
                self.check(self.driver.stream_sync(self.dma), "wait")
            self.check(self.driver.mem_free(self.driver.address(self.base)), "release arena")
            self.base = self.offset = 0

    def trim(self):
        if self.dma.value:
            self.check(self.driver.stream_destroy(self.dma), "release DMA stream")
            self.dma = P()

    def enqueue(self, block, ptr, slot):
        self.check(self.driver.wait_event(self.dma, self.done[slot], 0), "wait for buffer")
        self.check(self.driver.h2d_async(ptr, block.data, block.size, self.dma), "prefetch")
        self.check(self.driver.record(self.filled[slot], self.dma), "record transfer")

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
            self.check(self.driver.record(event, self.stream), "release input scratch")
        self.enqueue(layers[0], start, 0)
        for i, block in enumerate(layers):
            slot = i & 1
            nxt = 1 - slot
            self.check(self.driver.wait_event(self.stream, self.filled[slot], 0), "wait for layer")
            if i + 1 < len(layers):
                self.enqueue(layers[i + 1], start + nxt * width, nxt)
            yield i, {k: start + slot * width + v for k, v in block.offsets.items()}
            self.check(self.driver.record(self.done[slot], self.stream), "release layer")

    def download_later(self, src, shape, dtype=np.uint16):
        out = np.empty(shape, dtype=dtype)
        if self.io_start + out.nbytes > 88 << 20:
            raise MemoryError("KV staging")
        addr = self.io.value + self.io_start
        self.check(self.driver.d2h_async(addr, src, out.nbytes, self.stream), "download KV")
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
        self.check(self.driver.d2h(x.ctypes.data, addr, x.nbytes), "download")
        return x

    def sync(self):
        self.check(self.driver.stream_sync(self.stream), "sync")

    def func(self, name):
        if name in self.functions:
            return self.functions[name]
        fn = P()
        self.check(self.driver.get_function(ref(fn), self.driver.module, name.encode()), name)
        self.functions[name] = fn
        return fn

    def launch(self, name, blocks, threads, *args):
        count = len(args)
        # Pop, not get: ctypes can release the GIL during dispatch. A concurrent
        # or reentrant call needs its own frame until the driver has copied the values.
        frame = self.frames.pop(count, None)
        if frame is None:
            slots = tuple(ct.c_void_p() for _ in args)
            params = (ct.c_void_p * count)(*map(ct.addressof, slots))
            frame = slots, params
        else:
            slots, params = frame

        for slot, arg in zip(slots, args):
            # The driver copies the declared argument size. On little-endian x64 the
            # low four bytes also encode signed c_int values, e.g. mask -1.
            if isinstance(arg, int):
                slot.value = arg
            elif isinstance(arg, ct.c_int):
                slot.value = arg.value
            else:
                raise TypeError(f"{name}: expected device address or c_int, got {type(arg).__name__}")

        status = self.driver.launch_kernel(
            self.func(name), int(blocks), 1, 1, int(threads), 1, 1, 0, self.stream, params, None
        )
        self.frames[count] = frame
        self.check(status, name)

    def send(self, dst, src, n):
        self.check(self.driver.h2d_async(dst, src, int(n), self.stream), "send")

    def pinned(self, arr):
        ptr = P()
        self.check(self.driver.host_alloc(ref(ptr), arr.nbytes, self.driver.host_flags), "hostMalloc")
        ct.memmove(ptr, arr.ctypes.data, arr.nbytes)
        self.pins.append(ptr)
        return ptr.value

    def write(self, ptr, x):
        if self.io_start + x.nbytes > 88 << 20:
            raise MemoryError("KV restore")
        source = self.io.value + self.io_start
        self.io_start += x.nbytes
        ct.memmove(source, x.ctypes.data, x.nbytes)
        self.check(self.driver.h2d_async(ptr, source, x.nbytes, self.stream), "load cache")
