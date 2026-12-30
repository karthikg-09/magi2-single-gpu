"""Minimal launcher: machine code, or PTX text that the driver compiles, on torch's current stream. No compiler and no extra library."""
import ctypes, sys, torch
_drv = None
def _d():
    global _drv
    if _drv is None: _drv = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    return _drv
def _ck(r, what):
    if r: raise RuntimeError(f"CUDA driver error {r} in {what}")
def driver_version():
    """CUDA version of the driver, such as 13020 for 13.2."""
    v = ctypes.c_int(); _ck(_d().cuDriverGetVersion(ctypes.byref(v)), "cuDriverGetVersion"); return v.value
def not_loaded(r, what, log):
    """Why the driver refused the kernels."""
    chip = tuple(torch.cuda.get_device_capability())
    if chip in ((8, 6), (8, 9)) or chip[0] == 12: return f"CUDA driver error {r} while loading {what}. NVIDIA driver 580 or newer is needed. {log.decode()}"
    return f"The kernels of this version did not load on {torch.cuda.get_device_name()} (chip {chip[0]}.{chip[1]}, CUDA error {r}). They are made for RTX 30, 40 and 50 cards."
class Module:
    def __init__(self, image):
        torch.cuda.init(); torch.cuda.current_stream().synchronize()
        if isinstance(image, str): image = image.encode() + b"\0"
        self.m = ctypes.c_void_p(); log = ctypes.create_string_buffer(8192)
        opts = (ctypes.c_int * 2)(5, 6); vals = (ctypes.c_void_p * 2)(ctypes.cast(log, ctypes.c_void_p), 8192)
        r = _d().cuModuleLoadDataEx(ctypes.byref(self.m), image, 2, opts, vals)
        if r: raise RuntimeError(not_loaded(r, "the kernels", log.value))
        self.f = {}; self.sm = {}
    def fn(self, name):
        if name not in self.f:
            f = ctypes.c_void_p(); _ck(_d().cuModuleGetFunction(ctypes.byref(f), self.m, name.encode()), name); self.f[name] = f
        return self.f[name]
    def attr(self, name, a):
        v = ctypes.c_int(); _ck(_d().cuFuncGetAttribute(ctypes.byref(v), a, self.fn(name)), name); return v.value
    def info(self, name): return {k: self.attr(name, a) for k, a in dict(threads=0, smem=1, local=3, regs=4).items()}
    def smem(self, name, n):
        if self.sm.get(name) != n: _ck(_d().cuFuncSetAttribute(self.fn(name), 8, n), name); self.sm[name] = n
    def __call__(self, name, grid, threads, smem, *args):
        self.smem(name, smem)
        vals = [ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_void_p() if a is None else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) for a in args]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        grid = (*grid, 1, 1)[:3] if isinstance(grid, tuple) else (grid, 1, 1)
        _ck(_d().cuLaunchKernel(self.fn(name), *grid, threads, 1, 1, smem, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None), name)
