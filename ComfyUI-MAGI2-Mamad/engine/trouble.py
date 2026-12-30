"""When a node of ours fails, the console gets one block to copy into a report on GitHub: this PC, the settings, the warnings, the step and
the traceback. No prompt, no user name, no host name, no folders. Nothing is sent anywhere."""
import collections
import functools
import getpass
import hashlib
import inspect
import linecache
import logging
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import traceback

ASK = "Please report it with the block from the console: https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues"
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
log = logging.getLogger("MAGI-2 Home")
_lines = collections.deque(maxlen=40)                                # (time, level, text) of our own log


class _Listener(logging.Handler):
    def emit(self, record):
        if record.levelno < logging.ERROR:
            try:
                _lines.append((record.created, record.levelno, record.getMessage()))
            except Exception:                                        # a line for a report must never stop a clip
                pass


# ---- nothing private

def _folders():
    found = [PACK, os.path.dirname(PACK), os.path.expanduser("~"), tempfile.gettempdir(), os.getcwd()]
    paths = sys.modules.get("folder_paths")
    if paths is not None:
        found += [paths.base_path, paths.models_dir, *(folder for entry in paths.folder_names_and_paths.values() for folder in entry[0])]
    return sorted({str(f).rstrip("/\\") for f in found if len(str(f)) > 3}, key=len, reverse=True)


def _names():
    """The names of the user and of this PC."""
    found = {os.path.basename(os.path.expanduser("~").rstrip("/\\"))}
    for ask in (getpass.getuser, socket.gethostname, platform.node):
        try:
            found |= {ask(), ask().split(".")[0]}
        except Exception:
            pass
    return sorted((n for n in found if len(n) > 1 and n.lower() not in ("root", "user", "admin", "home", "comfy", "comfyui", "localhost", "python")), key=len, reverse=True)


def _frame(match):
    """A file of the traceback: from custom_nodes or site-packages on, or only its name."""
    path, own = match[1].replace("\\", "/"), os.path.dirname(PACK).replace("\\", "/") + "/"
    if path.startswith(own):
        return f'File "{path[len(own):]}"'
    for mark in ("/custom_nodes/", "/site-packages/", "/dist-packages/"):
        if mark in path:
            return f'File "{path.rsplit(mark, 1)[1]}"'
    base = str(getattr(sys.modules.get("folder_paths"), "base_path", "") or "\0").replace("\\", "/").rstrip("/") + "/"
    return f'File "{path[len(base):] if path.lower().startswith(base.lower()) else path.rsplit("/", 1)[-1]}"'


def clean(text):
    """Without folders, user name and host name."""
    text = re.sub(r'File "([^"\n]+)"', _frame, str(text))
    for folder in _folders():
        for form in {folder, folder.replace("\\", "/"), folder.replace("\\", "\\\\")}:
            text = re.sub(re.escape(form) + r"(?:[/\\]+|(?![\w.-]))", "", text, flags=re.I if os.name == "nt" else 0)
    text = re.sub(r"(?<!\w)[A-Za-z]:[\\/]+(?:[^\\/:*?\"<>|\n]+[\\/]+)*", "", text)                             # C:\Users\...\
    text = re.sub(r"\\\\(?:[^\\/:*?\"<>|\n]+\\+)+", "", text)                                              # \\server\share\
    text = re.sub(r"(?<![\w.:/~])~?/(?:[^/\s\"']+/)+", "", text)                                              # /media/.../
    for name in _names():
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "(name)", text, flags=re.I)
    return text


def _short(name, value, depth=0):
    """A setting as text. Words that the user wrote are only counted."""
    if isinstance(value, os.PathLike):
        value = str(value)
    if isinstance(value, str):
        if (re.search("prompt|text|words|caption", name.lower()) and name != "text_encoder") or "\n" in value or len(value) > 160:
            return f"({len(value.split())} words)"
        return repr(re.split(r"[/\\]", value)[-1])
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if hasattr(value, "shape"):
        return f"tensor {tuple(value.shape)}"
    if isinstance(value, dict) and depth < 4:
        return "{" + ", ".join(f"{k}: {_short(str(k), v, depth + 1)}" for k, v in list(value.items())[:40]) + "}"
    if isinstance(value, (list, tuple)) and depth < 4:
        return "[" + ", ".join(_short(name, v, depth + 1) for v in value[:40]) + (", ..." if len(value) > 40 else "") + "]"
    return type(value).__name__


# ---- the block

def _code():
    """The same for the same files, also when Git changed the ends of the lines."""
    code = hashlib.sha256()
    for folder, folders, files in os.walk(PACK):
        folders[:] = sorted(f for f in folders if not f.startswith((".", "__")) and f not in ("tests", "licenses", "docs"))
        for name in sorted(files):
            if name.endswith((".py", ".js", ".cu", ".c", ".zip", ".cubin")):
                with open(os.path.join(folder, name), "rb") as f:
                    data = f.read()
                code.update(name.encode() + (data if name.endswith((".zip", ".cubin")) else data.replace(b"\r\n", b"\n")))
    return code.hexdigest()[:12]


def _versions():
    from .report import VERSION
    return f"{VERSION}, code {_code()}"


def _comfy():
    import comfyui_version
    return comfyui_version.__version__


def _system():
    kind = platform.system()
    if kind == "Windows":
        return f"Windows {platform.version()}, Python {platform.python_version()}"
    if "microsoft" in platform.release().lower():
        kind = "Windows with WSL"
    try:
        kind += ", " + platform.freedesktop_os_release()["PRETTY_NAME"]
    except (OSError, KeyError, AttributeError):
        pass
    return f"{kind}, kernel {platform.release()}, Python {platform.python_version()}"


def _driver():
    try:
        with open("/proc/driver/nvidia/version") as f:
            return re.search(r"\s(\d+\.\d[\d.]*)\s", f.read())[1]
    except (OSError, TypeError):
        done = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=5,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return ", ".join(dict.fromkeys(done.stdout.split())) or "not found"


def _card():
    import torch
    if not torch.cuda.is_available():
        return "PyTorch finds no NVIDIA card"
    free, total = torch.cuda.mem_get_info()
    return f"{torch.cuda.get_device_name()}, {total / 1e9:.1f} GB, {free / 1e9:.1f} GB free now, {torch.cuda.memory_reserved() / 1e9:.1f} GB held by PyTorch"


def _torch():
    import torch
    return f"{torch.__version__}, CUDA {torch.version.cuda}"


def _ram():
    import psutil
    from . import settings as S
    whole, container = S.whole_ram_gb()[:2]
    return f"{psutil.virtual_memory().total / 1e9:.1f} GB, {S.free_ram_gb():.1f} GB free now" + (f", limit of this container {whole:.1f} GB" if container else "")


def _session():
    module = sys.modules.get((__package__ or "") + ".session")
    return module and module._holder()


def _ssd():
    speeds = getattr(sys.modules.get((__package__ or "") + ".settings"), "_speeds", {})
    return ", ".join(f"{speed:.2f} GB/s measured with {os.path.basename(path)}" for path, speed in speeds.items()) or "not measured yet"


def _weights():
    c = getattr(_session(), "setup", None)
    if c is None:
        return "not opened yet"
    names = ", ".join(dict.fromkeys(os.path.basename(str(f)) for f in c.index["files"] if f))
    return f"{names} ({c.index['bits']:g} bits for every expert)" if "bits" in c.index else f"{names} ({', '.join(map(str, c.index['levels']))} bits)"


def _chosen():
    c = getattr(_session(), "setup", None)
    return "nothing yet" if c is None else (f"{c.tokens} tokens, bits {c.chosen}, SSD {c.disk:.2f} GB/s, experts {c.stay:.1f} GB in RAM and {c.card_gb:g} GB on the card, "
                                            f"{len(c.away)} trunk layers in RAM, {c.together} clip(s) at once")


def _step():
    session = _session()
    c, step = getattr(session, "setup", None), getattr(session, "step", None)
    if c is None or step is None:
        return "before the first step"
    return f"{step + 1} of {len(c.budget)}" if step < len(c.budget) else f"after the last of {len(c.budget)}"


def block(node, inputs, error):
    """The text for the console. A part that cannot be found out says so and takes nothing else with it."""
    def line(name, ask):
        try:
            return f"{name}: {ask()}"
        except Exception as e:
            return f"{name}: not found out ({type(e).__name__})"
    settings = [line(f"  {name}", lambda: _short(name, value)) for name, value in inputs.items() if name not in ("node_id", "graph", "extra_pnginfo")]
    said = [(level, text) for at, level, text in list(_lines) if time.time() - at < 6 * 3600]
    warnings = list(dict.fromkeys(f"  {text}" for level, text in said if level >= logging.WARNING))
    text = "\n".join([
        *(line(*x) for x in (("ComfyUI-MAGI2-Mamad", _versions), ("ComfyUI", _comfy), ("System", _system), ("Card", _card), ("NVIDIA driver", _driver), ("PyTorch", _torch),
                             ("RAM", _ram), ("SSD", _ssd), ("Weights", _weights), ("Chosen for the last clip", _chosen), ("Step of the last clip", _step))),
        f"Node: {node}", *settings, "Warnings:", *(warnings or ["  none"]), "Last lines of our log:", *([f"  {text}" for level, text in said if level < logging.WARNING][-6:] or ["  none"]),
        "", "".join(traceback.format_exception(type(error), error, error.__traceback__)).rstrip()])
    return "\n".join(["-------- MAGI-2 Home: copy from here --------", clean(text), "-------- MAGI-2 Home: to here --------"])


# ---- around the nodes

def cancelled(error):
    while error is not None:
        if any(t.__name__ == "InterruptProcessingException" for t in type(error).__mro__):
            return True
        error = error.__cause__
    return False


def simple(error):
    """Our own advice, such as a missing file or a size that does not match: nobody needs a report about it."""
    text = str(error)
    if "ran out of memory" in text or "self-test failed" in text or (error.__cause__ is not None and not simple(error.__cause__)):
        return False
    if isinstance(error, FileNotFoundError) or "ownload" in text or any(t.__name__ in ("SetupError", "TextError", "BadReference") for t in type(error).__mro__):
        return True
    last = traceback.extract_tb(error.__traceback__)[-1:]            # a ValueError that we raise ourselves is advice, any other is a fault
    return isinstance(error, ValueError) and bool(last) and os.path.abspath(last[0].filename).startswith(PACK) and "raise " in linecache.getline(last[0].filename, last[0].lineno)


def _tell(node, names, args, inputs, error):
    if cancelled(error) or getattr(error, "_magi2_told", False):     # one node may call another
        return
    error._magi2_told = True
    given = {name: value for name, value in [*zip(names, args), *inputs.items()] if name not in ("self", "cls")}
    log.error("%s", "\n" + block(node, given, error) + ("" if simple(error) else "\n" + ASK))
    if not simple(error):
        from server import PromptServer                              # web/messages.js adds this line to the notice about the error
        PromptServer.instance.send_sync("magi2home.ask", {"text": ASK})


def tells(node, call):
    """call, with the block for the console when it fails. The error goes on to ComfyUI as it is."""
    names = list(inspect.signature(call).parameters)

    @functools.wraps(call)
    def run(*args, **inputs):
        try:
            return call(*args, **inputs)
        except Exception as e:
            try:
                _tell(node, names, args, inputs, e)
            except Exception:                                        # the user's own error is worth more than this block
                pass
            raise
    run._magi2_tells = True
    return run


def watch(nodes):
    """Puts tells() around what ComfyUI calls in each of our nodes, of both kinds."""
    if not any(type(h).__name__ == "_Listener" for h in log.handlers):
        log.addHandler(_Listener())
    for name, node in nodes.items():
        for part in ("execute",) if hasattr(node, "define_schema") else (getattr(node, "FUNCTION", ""), "check_lazy_status"):
            call = inspect.getattr_static(node, part, None)
            inner = getattr(call, "__func__", call)                  # new nodes have a classmethod
            if hasattr(inner, "_magi2_tells"):
                if part in node.__dict__:
                    continue
                inner = inner.__wrapped__                            # from another node of ours: the block must name this one
            if inspect.isfunction(inner) and not inspect.iscoroutinefunction(inner):
                setattr(node, part, type(call)(tells(name, inner)) if isinstance(call, (classmethod, staticmethod)) else tells(name, inner))
