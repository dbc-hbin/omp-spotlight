"""Windows CUDA Driver API and in-memory NVRTC compilation for the burst worker."""

import ctypes as ct
import os
import sys
from pathlib import Path

P, I, U, Size = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t
String = ct.c_char_p
Handles = ct.POINTER(P)
Strings = ct.POINTER(String)
DevicePtr = ct.c_uint64


def _bind(lib: ct.CDLL, name: str, *args: type):
    function = getattr(lib, name)
    function.argtypes = args
    function.restype = I
    return function


def _nvrtc_path() -> Path:
    directories = []
    toolkit = os.environ.get("CUDA_PATH")
    if toolkit and Path(toolkit).is_absolute():
        folder = Path(toolkit) / "bin"
        directories.extend((folder, folder / "x64"))
    directories.append(Path(sys.prefix) / "Lib/site-packages/nvidia/cuda_nvrtc/bin")
    for directory in directories:
        for dll in sorted(directory.glob("nvrtc64_[0-9]*_0.dll"), reverse=True):
            if dll.is_file():
                return dll
    raise FileNotFoundError("NVRTC not found: set CUDA_PATH to the CUDA Toolkit or install nvidia-cuda-nvrtc-cu12")


def _compile() -> ct.Array[ct.c_char]:
    root = Path(__file__).resolve().parent
    files = ("native.hip", "features.hip", "attention.hip", "cuda_g32.cu", "cuda_attention.cu")
    source = b"\n".join((root / file).read_bytes() for file in files)
    flags = (b"--std=c++17", b"--gpu-architecture=compute_80", b"--fmad=false", b"-DSPOTLIGHT_CUDA=1")
    options = (String * len(flags))(*flags)
    dll = _nvrtc_path()
    # Keep the matching nvrtc-builtins DLL available until the program is destroyed.
    with os.add_dll_directory(str(dll.parent)):
        rtc = ct.WinDLL(str(dll))
        error_string = _bind(rtc, "nvrtcGetErrorString", I)
        error_string.restype = String
        create = _bind(rtc, "nvrtcCreateProgram", Handles, String, String, I, Strings, Strings)
        compile_program = _bind(rtc, "nvrtcCompileProgram", P, I, Strings)
        log_size = _bind(rtc, "nvrtcGetProgramLogSize", P, ct.POINTER(Size))
        get_log = _bind(rtc, "nvrtcGetProgramLog", P, ct.POINTER(ct.c_char))
        ptx_size = _bind(rtc, "nvrtcGetPTXSize", P, ct.POINTER(Size))
        get_ptx = _bind(rtc, "nvrtcGetPTX", P, ct.POINTER(ct.c_char))
        destroy = _bind(rtc, "nvrtcDestroyProgram", Handles)

        def check(status: int, operation: str, detail: bytes = b"") -> None:
            if status:
                reason = error_string(status).decode(errors="replace")
                raise RuntimeError(f"{operation} failed ({status}): {reason} {detail.decode(errors='replace')}")

        program = P()
        check(create(ct.byref(program), source, b"sunbeam.cu", 0, None, None), "nvrtcCreateProgram")
        try:
            status = compile_program(program, len(options), options)
            size = Size()
            if status:
                check(log_size(program, ct.byref(size)), "nvrtcGetProgramLogSize")
                log = ct.create_string_buffer(size.value)
                check(get_log(program, log), "nvrtcGetProgramLog")
                check(status, "nvrtcCompileProgram", log.value)
            check(ptx_size(program, ct.byref(size)), "nvrtcGetPTXSize")
            ptx = ct.create_string_buffer(size.value)
            check(get_ptx(program, ptx), "nvrtcGetPTX")
            return ptx
        finally:
            check(destroy(ct.byref(program)), "nvrtcDestroyProgram")


class CudaDriver:
    address = DevicePtr
    host_flags = 0

    def __init__(self) -> None:
        if ct.sizeof(P) != 8:
            raise RuntimeError("CUDA requires 64-bit Python")
        # LOAD_LIBRARY_SEARCH_SYSTEM32: the driver is not a Toolkit DLL.
        cu = ct.WinDLL("nvcuda.dll", winmode=0x800)
        self._error_name = _bind(cu, "cuGetErrorName", I, Strings)
        self._error_string = _bind(cu, "cuGetErrorString", I, Strings)
        init = _bind(cu, "cuInit", U)
        get_device = _bind(cu, "cuDeviceGet", ct.POINTER(I), I)
        attribute = _bind(cu, "cuDeviceGetAttribute", ct.POINTER(I), I, I)
        retain = _bind(cu, "cuDevicePrimaryCtxRetain", Handles, I)
        set_current = _bind(cu, "cuCtxSetCurrent", P)
        load = _bind(cu, "cuModuleLoadData", Handles, P)
        self.get_function = _bind(cu, "cuModuleGetFunction", Handles, P, String)
        self.launch_kernel = _bind(cu, "cuLaunchKernel", P, U, U, U, U, U, U, U, P, Handles, Handles)
        self.host_alloc = _bind(cu, "cuMemHostAlloc", Handles, Size, U)
        self.mem_alloc = _bind(cu, "cuMemAlloc_v2", ct.POINTER(DevicePtr), Size)
        self.mem_free = _bind(cu, "cuMemFree_v2", DevicePtr)
        self.h2d_async = _bind(cu, "cuMemcpyHtoDAsync_v2", DevicePtr, P, Size, P)
        self.d2h_async = _bind(cu, "cuMemcpyDtoHAsync_v2", P, DevicePtr, Size, P)
        self.d2h = _bind(cu, "cuMemcpyDtoH_v2", P, DevicePtr, Size)
        self.event_create = _bind(cu, "cuEventCreate", Handles, U)
        self.record = _bind(cu, "cuEventRecord", P, P)
        self.wait_event = _bind(cu, "cuStreamWaitEvent", P, P, U)
        self.stream_create = _bind(cu, "cuStreamCreate", Handles, U)
        self.stream_destroy = _bind(cu, "cuStreamDestroy_v2", P)
        self.stream_sync = _bind(cu, "cuStreamSynchronize", P)

        self.check(init(0), "cuInit")
        device, major, minor = I(), I(), I()
        self.check(get_device(ct.byref(device), 0), "cuDeviceGet")
        self.check(attribute(ct.byref(major), 75, device), "compute capability major")
        self.check(attribute(ct.byref(minor), 76, device), "compute capability minor")
        if major.value < 8:
            raise RuntimeError(f"Sunbeam requires SM80+ for BF16 MMA, got SM{major.value}{minor.value}")

        ptx = _compile()
        # The cached scorer and all its dispatches live on one process-pool worker thread.
        self.context, self.module = P(), P()
        self.check(retain(ct.byref(self.context), device), "cuDevicePrimaryCtxRetain")
        self.check(set_current(self.context), "cuCtxSetCurrent")
        self.check(load(ct.byref(self.module), ptx), "cuModuleLoadData")

    def check(self, status: int, operation: str) -> None:
        if not status:
            return
        name, reason = String(), String()
        self._error_name(status, ct.byref(name))
        self._error_string(status, ct.byref(reason))
        detail = b": ".join(part for part in (name.value, reason.value) if part)
        error = MemoryError if status == 2 else RuntimeError  # CUDA_ERROR_OUT_OF_MEMORY
        raise error(f"CUDA {operation} failed ({status}): {detail.decode(errors='replace')}")
