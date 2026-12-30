"""What differs between Linux and Windows: direct reads, the reader library, large blocks of RAM. No PyTorch here."""
import ctypes
import functools
import logging
import mmap
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = sys.platform == "win32"
PAGE = 4096
UNTESTED = "These nodes are not tested on Windows. Run tests/windows_check.py from their folder with ComfyUI's Python: it shows in 10 minutes whether this PC can run them."


def names_the_test(f):
    """On Windows, every error of f also names the test of this PC. On Linux this is f itself."""
    if not WINDOWS:
        return f

    @functools.wraps(f)
    def run(*args, **settings):
        try:
            return f(*args, **settings)
        except Exception as e:
            if type(e).__name__ == "InterruptProcessingException" or UNTESTED in str(e):      # the user pressed stop, or it is there already
                raise
            if len(e.args) != 1:
                raise RuntimeError(f"{e}\n{UNTESTED}") from e
            e.args = (f"{e}\n{UNTESTED}",)
            raise
    return run

if WINDOWS:
    _k = ctypes.WinDLL("kernel32", use_last_error=True)
    _pointer, _number = ctypes.c_void_p, ctypes.c_uint32
    _k.CreateFileW.argtypes, _k.CreateFileW.restype = [ctypes.c_wchar_p, _number, _number, _pointer, _number, _number, _pointer], _pointer
    _k.CreateEventW.argtypes, _k.CreateEventW.restype = [_pointer, ctypes.c_int, ctypes.c_int, _pointer], _pointer
    _k.ReadFile.argtypes = [_pointer, _pointer, _number, _pointer, _pointer]
    _k.GetOverlappedResult.argtypes = [_pointer, _pointer, _pointer, ctypes.c_int]
    _k.CloseHandle.argtypes = [_pointer]
    _k.VirtualAlloc.argtypes, _k.VirtualAlloc.restype = [_pointer, ctypes.c_size_t, _number, _number], _pointer
    _k.VirtualFree.argtypes = [_pointer, ctypes.c_size_t, _number]
    _k.K32GetPerformanceInfo.argtypes = [_pointer, _number]

    class _Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t), ("Offset", _number), ("OffsetHigh", _number), ("hEvent", _pointer)]


    class _Info(ctypes.Structure):
        _fields_ = [("cb", _number)] + [(name, ctypes.c_size_t) for name in ("commit", "commit_limit", "commit_peak", "ram", "ram_free", "cache", "kernel", "paged", "nonpaged", "page")] + [("counts", _number * 3)]


def windows_memory():
    """In bytes: commit, what all programs have been promised; commit_limit, RAM and page file together; cache. None on Linux."""
    if not WINDOWS:
        return None
    i = _Info()
    i.cb = ctypes.sizeof(i)
    return {name: getattr(i, name) * i.page for name in ("commit", "commit_limit", "ram", "cache")} if _k.K32GetPerformanceInfo(ctypes.byref(i), i.cb) else None


def promise_left():
    """Bytes that Windows can still promise to programs. With a small page file that ends before the RAM does. No limit on Linux."""
    now = windows_memory()
    return now["commit_limit"] - now["commit"] if now else float("inf")


# ---- files

def open_direct(path):
    """(file, True if direct). Direct reads never touch the page cache, so the program's memory use is what it says. Some file systems do not offer them."""
    if not WINDOWS:
        if hasattr(os, "O_DIRECT"):
            try:
                return os.open(path, os.O_RDONLY | os.O_DIRECT), True
            except OSError:
                pass
        return os.open(path, os.O_RDONLY), False
    overlapped, unbuffered = 0x40000000, 0x20000000                              # overlapped: many reads at once on one file
    for flags in (overlapped | unbuffered, overlapped):
        file = _k.CreateFileW(os.path.abspath(path), 0x80000000, 1 | 4, None, 3, flags, None)
        if file not in (None, ctypes.c_void_p(-1).value):
            return file, bool(flags & unbuffered)
    raise ctypes.WinError(ctypes.get_last_error(), f"{path} cannot be opened")


def close_file(file):
    if WINDOWS:
        _k.CloseHandle(file)
    else:
        os.close(file)


def forget(file):
    """Takes a file out of the system's file cache. It may still be there from the download, or because direct reads are not offered,
    and a PC with little RAM then needs long to make room for the experts. Windows does it itself when a file is opened for direct reads."""
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(file, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


# ---- many reads at once

_own = threading.local()


def _read(file, address, size, at):
    """Bytes read at this place of the file, by the calling thread. 0 or less: failed."""
    if not WINDOWS:
        return os.preadv(file, [(ctypes.c_char * size).from_address(address)], at)
    if not hasattr(_own, "event"):
        _own.event = _k.CreateEventW(None, 1, 0, None)
    o, got = _Overlapped(Offset=at & 0xffffffff, OffsetHigh=at >> 32, hEvent=_own.event), _number()
    if not _k.ReadFile(file, address, min(size, 1 << 30), None, ctypes.byref(o)) and ctypes.get_last_error() != 997:      # 997: on its way
        return -1
    return got.value if _k.GetOverlappedResult(file, ctypes.byref(o), ctypes.byref(got), 1) else -1


class PythonReader:
    """submit() and wait_for() of kernels/reader.c with Python threads: slower, but it runs wherever the library does not."""
    name = "python"

    def __init__(self):
        self.pool, self.threads, self.lock = None, 0, threading.Lock()

    @staticmethod
    def _piece(file, at, size, address):
        done = 0
        try:
            while done < size:
                got = _read(file, address + done, size - done, at + done)
                if got <= 0:
                    return 1
                done += got
        except OSError:
            return 1
        return 0

    def submit(self, fds, n, at, size, to, threads):
        n = getattr(n, "value", n)
        with self.lock:
            if self.threads != max(1, threads):
                if self.pool:
                    self.pool.shutdown()                                         # its reads end first: never more at once than asked
                self.threads = max(1, threads)
                self.pool = ThreadPoolExecutor(self.threads, "reader crew")
            return [self.pool.submit(self._piece, fds[at[i] >> 40], at[i] & (1 << 40) - 1, size[i], to[i]) for i in range(n)]

    def wait_for(self, job):
        return max([piece.result() for piece in job], default=0)                 # waits for all of them, also after a failure


_library = None


def library():
    """submit() and wait_for() of kernels/reader.c, or the same in Python."""
    global _library
    if _library is None:
        chosen = os.environ.get("MAGI2_READER") == "python"                      # for tests
        _library = PythonReader() if chosen else _load() or PythonReader()
        if isinstance(_library, PythonReader) and not chosen:
            logging.getLogger("MAGI-2 Home").warning("The reader library does not load here. Python reads the experts instead, which can be slower.")
    return _library


def _load():
    path = os.path.join(HERE, "reader.dll" if WINDOWS else "reader.so")

    def load():
        lib = ctypes.CDLL(path)
        lib.submit.restype, lib.wait_for.argtypes, lib.name = ctypes.c_void_p, [ctypes.c_void_p], "c"
        return lib
    try:
        return load()
    except OSError:
        if WINDOWS:
            return None
    try:
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", os.path.join(HERE, "..", "kernels", "reader.c"), "-o", path], check=True, capture_output=True)
        return load()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---- RAM

class _Block:
    """Whole pages straight from Windows. They go back when the last tensor that looks at them is gone."""
    def __init__(self, size):
        self.address = _k.VirtualAlloc(None, size, 0x3000, 4)
        if not self.address:
            raise MemoryError(f"Windows did not give {size / 1e9:.1f} GB of RAM. Lower 'ram_gb', close other programs, or make the page file larger.")

    def __del__(self):
        if getattr(self, "address", None) and not sys.is_finalizing():
            _k.VirtualFree(self.address, 0, 0x8000)


def pages(size, huge=True):
    """At least `size` bytes of empty RAM that start at a whole page, as a buffer. huge: in pages of 2 MB, where Linux offers them."""
    size = -(-size // PAGE) * PAGE
    if WINDOWS:
        block = _Block(size)
        kind = type("Pages", (ctypes.c_ubyte * size,), {})                       # a class of its own can hold on to the block
        area = kind.from_address(block.address)
        area.block = block
        return area
    area = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        try:
            area.madvise(mmap.MADV_HUGEPAGE if huge else mmap.MADV_NOHUGEPAGE)
        except OSError:
            pass
    return area


def lockable_gb(share=.4):
    """How much RAM the card may read directly for us. Windows stops at about half of all RAM, with what ComfyUI holds for its other models."""
    if not WINDOWS:
        return float("inf")
    import psutil
    others = getattr(sys.modules.get("comfy.model_management"), "TOTAL_PINNED_MEMORY", 0)
    return max(0., min(psutil.virtual_memory().total * share, psutil.virtual_memory().total * .5 - others) / 1e9)
