"""Does ComfyUI-MAGI2-Mamad work on this PC? A test of a few minutes for Windows, which also runs on Linux. It downloads nothing, needs no model
files and changes no settings. Close other programs that use the card. In PowerShell, in the folder that holds python_embeded and ComfyUI:

    .\\python_embeded\\python.exe -s .\\ComfyUI\\custom_nodes\\ComfyUI-MAGI2-Mamad\\tests\\windows_check.py

--folder D:\\test   puts the test files on another disk, best the one that will hold the model
--ram 16           locks no more than so many GB of RAM
--comfy D:\\ComfyUI  names ComfyUI's folder, if this pack is not in its custom_nodes
It writes 1 GB of test files and deletes them. The report goes to the screen and to magi2_windows_check.txt in the folder where you start it. It
names the card, the versions of Windows, driver, Python, PyTorch and ComfyUI, sizes and speeds, and no names or folders."""
import argparse, ctypes, getpass, importlib.util, json, lzma, os, platform, random, socket, struct, sys, threading, time, traceback
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "0")
here = os.path.dirname(os.path.abspath(__file__)); pack = os.path.dirname(here); comfy = os.path.dirname(os.path.dirname(pack))
ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ask.add_argument("--folder", default=here); ask.add_argument("--ram", type=float, default=1e9); ask.add_argument("--comfy", default=comfy)
opt = ask.parse_args(); comfy = os.path.abspath(opt.comfy); sys.argv = sys.argv[:1]                                # ComfyUI reads the arguments too
WINDOWS, GIB = sys.platform == "win32", 1 << 30
name, hollow, odd = (os.path.join(os.path.abspath(opt.folder), "magi2_check" + end) for end in ("_pages.bin", "_empty.safetensors", " \u00e9\u7a7a"))
report, failed, now = [], [], ["start", time.time()]
sys.stdout.reconfigure(errors="replace"); sys.stderr.reconfigure(errors="replace")


def clean(text):
    """Without folders and the names of person and PC."""
    text = str(text).replace("\\\\", "\\")
    words = [os.path.abspath(opt.folder), pack, comfy, os.path.dirname(comfy), sys.prefix, os.getcwd(), os.path.expanduser("~")]
    for f in (getpass.getuser, socket.gethostname):
        try: words.append(f())
        except Exception: pass
    for word in sorted({w for w in words if len(w) > 2}, key=len, reverse=True):
        for w in (word, word.replace("\\", "/")): text = text.replace(w, "...")
    return text


def finish(late=None):
    if late: failed.append(late)
    last = "PASSED" if not failed else "FAILED: " + "; ".join(failed)
    text = "\n".join(["ComfyUI-MAGI2-Mamad, check for Windows", *report, last]) + "\n"
    for f in (name, hollow):
        try: os.path.exists(f) and os.remove(f)
        except OSError: print("Please delete", f)
    try:
        with open("magi2_windows_check.txt", "w", encoding="utf-8") as f: f.write(text)
        where = "This text is also in magi2_windows_check.txt, in the folder where you are now. If you report a problem, please add that file."
    except OSError:
        where = "If you report a problem, please add the text above."
    print("\n" + "-" * 60 + "\n" + text + "-" * 60 + "\n" + where, flush=True)


def watch():
    while True:
        time.sleep(2)
        if time.time() - now[1] > 420:
            report.append(f"FAILED  {now[0]}: no answer for 7 minutes"); finish(now[0]); os._exit(2)


def part(title):
    def run(f):
        now[:] = title, time.time(); print(f"... {title}", flush=True)
        try:
            good, line = f()
        except BaseException as e:
            traceback.print_exc()
            spots = [f"{os.path.basename(s.filename)}:{s.lineno}" for s in traceback.extract_tb(e.__traceback__)[-4:]]
            good, line = False, f"{type(e).__name__}: {str(e).splitlines()[0][:400] if str(e) else ''} (at {' > '.join(spots)})"
        if not good: failed.append(title)
        report.append(f"{'ok      ' if good else 'FAILED  '}{title}: {clean(line)} ({time.time() - now[1]:.1f} s)"); print(report[-1], flush=True)
    return run


def main():
    sys.path.insert(0, comfy)
    try: import cuda_malloc  # noqa: ComfyUI chooses PyTorch's memory system here, before PyTorch starts
    except Exception as e: print("cuda_malloc of ComfyUI:", e)
    import torch
    m = {}

    @part("PC")
    def _():
        import psutil
        if not torch.cuda.is_available(): return False, f"PyTorch {torch.__version__} sees no NVIDIA card"
        p, ram = torch.cuda.get_device_properties(0), psutil.virtual_memory()
        try:
            with open(os.path.join(comfy, "comfyui_version.py")) as f: version = f.read().split('"')[-2]
        except (OSError, IndexError): version = "?"
        return True, (f"{platform.system()} {platform.version()}, Python {platform.python_version()}, PyTorch {torch.__version__} (CUDA {torch.version.cuda}), ComfyUI {version}, {p.name}, {p.total_memory / 1e9:.1f} GB, "
                      f"{torch.cuda.mem_get_info()[0] / 1e9:.1f} free, RAM {ram.total / 1e9:.1f} GB, {ram.available / 1e9:.1f} free, swap {psutil.swap_memory().total / 1e9:.0f} GB, {os.cpu_count()} processors, memory system {torch.cuda.get_allocator_backend()}")

    if failed: return

    @part("Loading the nodes")
    def _():
        spec = importlib.util.spec_from_file_location("magi2_home", os.path.join(pack, "__init__.py"), submodule_search_locations=[pack])
        module = importlib.util.module_from_spec(spec); sys.modules["magi2_home"] = module; spec.loader.exec_module(module)
        from importlib import import_module
        for n in ("system", "loader", "files", "settings", "kernels", "selftest", "session", "steps", "cu"): m[n] = import_module("magi2_home.engine." + n)
        m["off"] = not m["kernels"].ready(); m["kernels"].OLDER_READY = True   # RTX 30 and 40: tested here before the nodes use them
        triton = hasattr(m["kernels"], "triton")                              # ComfyUI may load it for itself on Linux
        nodes, official = module.NODE_CLASS_MAPPINGS, "magi2_home.engine.official" in sys.modules
        if not os.path.isdir(os.path.join(comfy, "comfy")): return False, f"{len(nodes)} nodes, but ComfyUI was not found around them: the folder belongs into ComfyUI/custom_nodes"
        from comfy import model_management as mm
        for n in nodes.values(): n.INPUT_TYPES()
        return official and not triton, f"{len(nodes)} nodes, those for KSampler {'too' if official else 'MISSING'}, Triton {'STILL NEEDED' if triton else 'not used'}, driver {m['cu'].driver_version()}, ComfyUI may lock {getattr(mm, 'MAX_PINNED_MEMORY', 0) / 1e9:.1f} GB"
    if "cu" not in m: return
    system, L = m["system"], m["loader"]

    @part("Test file")
    def _():
        with open(name, "wb") as f:
            for i in range(0, GIB // 4096, 16384): f.write(torch.arange(i, i + 16384)[:, None].expand(-1, 512).contiguous().numpy().tobytes())
            f.flush(); os.fsync(f.fileno())
        if not WINDOWS: return True, "written"
        k = ctypes.WinDLL("kernel32", use_last_error=True); root = os.path.splitdrive(name)[0] + "\\"; a = [ctypes.c_uint32() for _ in range(4)]; kind = ctypes.create_unicode_buffer(64)
        k.GetDiskFreeSpaceW(ctypes.c_wchar_p(root), *[ctypes.byref(x) for x in a]); k.GetVolumeInformationW(ctypes.c_wchar_p(root), None, 0, None, None, None, kind, 64)
        m["disk"] = kind.value
        return a[1].value <= 4096, f"written, file system {kind.value}, sectors of {a[1].value} bytes"

    @part("File names")
    def _():
        try:
            with open(odd, "wb") as f: f.write(b"m" * 8192)
            file, direct = system.open_direct(odd); system.close_file(file)
        finally:
            if os.path.exists(odd): os.remove(odd)
        deep = os.path.join(os.path.abspath(opt.folder), *["magi2_check_long_name_" + "x" * 60] * 4); made, long = [], "not allowed on this PC: the full path of a model file must stay under 260 characters"
        try:
            p = os.path.abspath(opt.folder)
            for piece in ["magi2_check_long_name_" + "x" * 60] * 4: p = os.path.join(p, piece); os.mkdir(p); made.append(p)
            made.append(os.path.join(deep, "a.bin"))
            with open(made[-1], "wb") as f: f.write(b"m" * 8192)
            file, _ = system.open_direct(made[-1]); system.close_file(file); long = "allowed"
        except OSError: pass
        finally:
            for p in reversed(made):
                try: os.remove(p) if p.endswith(".bin") else os.rmdir(p)
                except OSError: pass
        return True, f"spaces and other letters work, direct {direct}; paths over 260 characters: {long}"

    def cache():
        """GB in the system's file cache, or None."""
        now = system.windows_memory()
        return now["cache"] / 1e9 if now else None

    @part("Page file")
    def _():
        """Windows promises programs no more than RAM and page file together. Does the card's memory count there too?"""
        a = system.windows_memory()
        if not a: return True, "only counts on Windows"
        x = torch.zeros(2 * GIB, dtype=torch.uint8, device="cuda"); torch.cuda.synchronize(); b = system.windows_memory(); del x; torch.cuda.empty_cache()
        left = (a["commit_limit"] - a["commit"]) / 1e9; more = (b["commit"] - a["commit"]) / 1e9
        return True, f"{a['commit_limit'] / 1e9:.1f} GB with the RAM, {left:.1f} GB still free; 2.1 GB on the card took {more:.1f} GB of it"

    def readers(lib):
        file, direct = system.open_direct(name); area = system.pages(256 * 786432); data = torch.frombuffer(area, dtype=torch.int64); base, reads = data.data_ptr(), L.Reads(lib, [file], 64); wrong = total = i = 0; rng = random.Random(1)
        def fails(*piece):
            reads.submit([piece])
            try: reads.wait(); return False
            except OSError: return True
        try:
            before, t = cache(), time.time()
            while time.time() - t < 4:
                places = [rng.randrange(GIB // 786432 - 1) * 786432 for _ in range(256)]; total += reads.submit([(at, 786432, base + j * 786432) for j, at in enumerate(places)]); reads.wait()
                if i % 4 == 0: wrong += int((data.view(256, -1)[:, ::512] != torch.tensor(places)[:, None] // 4096 + torch.arange(192)).sum())
                i += 1
            speed, after, past, crooked = total / (time.time() - t) / 1e9, cache(), fails(GIB, 4096, base), fails(4096, 4096, base + 8)
        finally:
            reads.drain(); system.close_file(file)
        grown = "" if before is None or after is None else f", file cache {after - before:+.1f} GB"
        good = not wrong and past and direct
        return good, f"{speed:.1f} GB/s, {'direct' if direct else 'NOT DIRECT'}, {wrong} wrong pages, a read past the end is {'noticed' if past else 'NOT NOTICED'}, one to a crooked address {'fails' if crooked else 'works'}{grown}"

    @part("Reader library")
    def _():
        lib = system._load()
        return readers(lib) if lib else (False, "does not load. The nodes work without it, with the Python reader. Did Windows or a virus scanner block engine\\reader.dll?")

    @part("Python reader")
    def _(): return readers(system.PythonReader())

    @part("RAM for the card")
    def _():
        import psutil
        before, whole, free = psutil.virtual_memory().available, psutil.virtual_memory().total / 1e9, m["settings"].free_ram_gb() - 6
        need = min(.4 * whole, free, opt.ram); sizes, most, refused = [1., need, *[whole * s for s in (.45, .49, .55)]], 0., None; speed = lost = 0.
        if need < 1: return False, f"only {free + 6:.0f} GB of RAM are free. Close other programs."
        for gb in sizes:
            if gb > min(free, opt.ram) + .01 or gb < most: continue
            t = time.time()
            try:
                x = L.Memory(int(gb * 1e9)); x.data[-(64 << 20):] = 7; y = x.data[-(64 << 20):].cuda(non_blocking=True); torch.cuda.synchronize(); good = bool((y == 7).all()); del y; x.close(); del x
                if not good: return False, f"the card read wrong bytes from {gb:.1f} GB"
                most, speed = gb, gb / (time.time() - t)
            except (MemoryError, RuntimeError) as e:
                refused = f"{gb:.1f} GB ({gb / whole:.0%}) refused: {str(e).splitlines()[0][:120]}"; break
        for _ in range(20):
            lost = (before - psutil.virtual_memory().available) / 1e9
            if lost < 1: break
            time.sleep(.25)
        return most >= need - .01, f"{most:.1f} GB locked at once ({most / whole:.0%} of the RAM, {speed:.0f} GB/s), {refused or 'nothing refused up to there'}; the nodes ask for {'at most %.1f GB' % m['system'].lockable_gb() if WINDOWS else 'what is free'}; not given back: {max(lost, 0):.1f} GB"

    @part("Kernels on the card")
    def _():
        off = m["selftest"].errors(torch.device("cuda")); limit = m["selftest"].LIMIT; bad = [n for n in limit if not off[n] <= limit[n]]
        torch.cuda.empty_cache()
        return not bad, ("wrong: " + ", ".join(bad) if bad else "all right") + (", but the nodes do not use the compiled ones on this card yet" if m["off"] else "") + " (" + ", ".join(f"{n} {v:.2g}" for n, v in off.items()) + ")"

    @part("Two steps with an empty model")
    def _():
        """The real nodes' engine from the file check to the finished latent. The file has the form of the real one, 318 GB, and takes no space."""
        head = lzma.open(os.path.join(here, "empty_model.xz")).read(); extra = json.loads(head)["__metadata__"]; block, size = int(extra["block"]), int(extra["size"]); end = block + size
        with open(hollow, "wb") as f:
            if WINDOWS:                                                       # Python's own truncate() would write all the zeros
                import msvcrt
                k, done = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.c_uint32(); handle = msvcrt.get_osfhandle(f.fileno())
                k.DeviceIoControl.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
                k.SetFilePointerEx.argtypes, k.SetEndOfFile.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32], [ctypes.c_void_p]
                if not k.DeviceIoControl(handle, 0x900C4, None, 0, None, 0, ctypes.byref(done), None):      # the file may have holes
                    return True, f"NOT TESTED: this disk ({m.get('disk', '?')}) cannot hold a file without its data. Use --folder with a folder on an NTFS disk."
                if not (k.SetFilePointerEx(handle, end, None, 0) and k.SetEndOfFile(handle) and k.SetFilePointerEx(handle, 0, None, 0)):
                    return False, f"the empty file could not be made: Windows error {ctypes.get_last_error()}"
            else: f.truncate(end)
            f.write(struct.pack("<Q", len(head)) + head)
            f.seek(block); f.write(struct.pack("<f", .01) * (size // 4))           # all scales share this block; a scale must be above 0
        if WINDOWS:
            k.GetCompressedFileSizeW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]; k.GetCompressedFileSizeW.restype = ctypes.c_uint32; high = ctypes.c_uint32(); low = k.GetCompressedFileSizeW(hollow, ctypes.byref(high))
            if (high.value << 32 | low) > 2 * GIB: return False, "the empty file takes real space on this disk"
        run, lines = m["session"].Session(), []
        try:
            text = torch.randn(26, 5120, generator=torch.Generator().manual_seed(1))
            video, sound = run.run(text, [hollow] * 3, hollow, 448, 256, 2., 1, opt.ram if opt.ram < 1e9 else None, levels=m["steps"].schedule(2), device=torch.device("cuda", torch.cuda.current_device()), say=lambda line: (lines.append(line), print("   ", line, flush=True)))
            good = bool(torch.isfinite(video).all() and torch.isfinite(sound).all()) and video.shape[0] == 48
        finally:
            run.close()
        return good, f"{'finished' if good else 'the result is not made of numbers'}, card peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB. {next((l for l in reversed(lines) if l.startswith('Step')), '')}"


if __name__ == "__main__":
    threading.Thread(target=watch, daemon=True).start()
    try:
        main()
    except BaseException as e:
        traceback.print_exc(); report.append("FAILED  " + clean(f"{type(e).__name__}: {e}")); failed.append("start")
    finish(); sys.stdout.flush(); os._exit(bool(failed))
