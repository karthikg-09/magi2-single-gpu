# Copyright (c) 2026 SandAI / DAGroup-PKU. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Execution engine and media I/O bridge between ComfyUI and RBA-MAGI-2.

Supports two execution paths selected automatically (or via ``execution_mode``):
  1. ``in_process`` (default for 1-GPU): builds the pipeline once via
     ``inference.backends.build_pipeline`` and optionally keeps it resident
     across ComfyUI prompts.
  2. ``torchrun_subprocess`` (default for multi-GPU 2/4/8×): invokes
     ``torchrun --nproc_per_node=<num_gpus> inference/pipeline/entry.py`` with
     all backend flags and loads the resulting synchronized MP4 frames + 44.1 kHz
     stereo audio back into native ComfyUI ``IMAGE`` and ``AUDIO`` tensors.

No heavy CUDA/PyTorch imports happen at module import time.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

# Mirror inference/backends/__init__.py and inference/pipeline/pipeline.py so
# ComfyUI node schemas can be inspected without importing torch.
KERNEL_BACKENDS = ("auto", "pro6000", "hopper", "b300", "upstream")
DRAM_MODES = ("auto", "in_memory", "nvme_64g")
QUANT_MODES = ("auto", "nvfp4", "fp8", "w4", "bf16")
HOPPER_TIERS = ("auto", "fp8_8g", "fp8_4g", "w4_2g", "extreme_1g", "bf16_8g", "bf16_native")
B300_STEP_CACHES = ("agy_hybrid", "agy_hybrid_v070", "agy_hybrid_f1b1", "s8_legacy", "dense")
SPARSE_MODES = ("auto", "protect", "late384", "last2", "off")
FA4_REBALANCE_MODES = ("v5", "v4", "off")
VIDEO_DECODERS = ("turbo", "wan")
RESOLUTIONS = ("720p", "540p")
ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
FRAME_RATE_STRINGS = ("25.0", "12.5")
EXECUTION_MODES = ("auto", "in_process", "torchrun_subprocess")
AUDIO_SAMPLE_RATE = 44100

_PIPELINE_LOCK = threading.Lock()
_CACHED_KEY: tuple[Any, ...] | None = None
_CACHED_PIPELINE: Any = None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe:
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


def resolve_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def resolve_output_dir(custom_dir: str = "") -> Path:
    if custom_dir and custom_dir.strip():
        out = Path(os.path.expanduser(custom_dir.strip()))
        out.mkdir(parents=True, exist_ok=True)
        return out
    try:
        import folder_paths  # type: ignore

        out = Path(folder_paths.get_output_directory()) / "rba_magi2"
        out.mkdir(parents=True, exist_ok=True)
        return out
    except Exception:
        out = repo_root() / "output" / "comfyui"
        out.mkdir(parents=True, exist_ok=True)
        return out


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def sanitize_filename_prefix(prefix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (prefix or "rba_magi2").strip()).strip("._-")
    return cleaned or "rba_magi2"


def normalize_sparse_mode(kernel_backend: str, sparse_mode: str, has_image_or_refs: bool) -> str:
    """Avoid incompatible B300 Protect104 mode when I2V or R2V inputs are present."""
    if has_image_or_refs and sparse_mode == "protect":
        return "off"
    if has_image_or_refs and sparse_mode == "auto" and kernel_backend == "b300":
        return "off"
    return sparse_mode


def resolve_execution_mode(config: dict[str, Any]) -> str:
    mode = str(config.get("execution_mode", "auto"))
    num_gpus = int(config.get("num_gpus", 1))
    if mode == "in_process":
        if num_gpus > 1:
            raise ValueError(
                f"in_process execution only supports num_gpus=1 (got num_gpus={num_gpus}). "
                "Use execution_mode='torchrun_subprocess' or 'auto' for multi-GPU."
            )
        return "in_process"
    if mode == "torchrun_subprocess":
        return "torchrun_subprocess"
    # auto: multi-GPU always uses torchrun; 1-GPU runs directly in-process
    return "in_process" if num_gpus <= 1 else "torchrun_subprocess"


def _to_numpy(array_or_tensor: Any):
    import numpy as np

    if hasattr(array_or_tensor, "detach"):
        return array_or_tensor.detach().cpu().numpy()
    return np.asarray(array_or_tensor)


def save_comfy_image_to_png(image: Any, dst_path: Path) -> str:
    """Write the first frame of a ComfyUI IMAGE ([B, H, W, C] float32 0..1) to PNG."""
    import numpy as np
    from PIL import Image

    arr = _to_numpy(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected ComfyUI IMAGE of shape [B,H,W,C] or [H,W,C], got {arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0 + 0.5).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(str(dst_path), format="PNG")
    return str(dst_path)


def save_comfy_audio_to_wav(audio: dict[str, Any], dst_path: Path) -> str:
    """Write a ComfyUI AUDIO dict {'waveform': [B, C, S], 'sample_rate': int} to PCM16 WAV."""
    import numpy as np

    if not isinstance(audio, dict) or "waveform" not in audio:
        raise ValueError("Expected ComfyUI AUDIO dict with 'waveform' and 'sample_rate' keys")

    sr = int(audio.get("sample_rate", AUDIO_SAMPLE_RATE))
    wav = _to_numpy(audio["waveform"]).astype(np.float32, copy=False)
    if wav.ndim == 3:
        wav = wav[0]  # [C, S]
    elif wav.ndim == 1:
        wav = wav[None, :]
    if wav.ndim != 2:
        raise ValueError(f"Expected waveform shape [B, C, S] or [C, S], got {wav.shape}")

    # Transpose to interleaved [S, C]
    channels = int(wav.shape[0])
    interleaved = np.clip(wav.T, -1.0, 1.0)
    pcm16 = (interleaved * 32767.0).astype("<i2")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return str(dst_path)


def frames_and_audio_to_comfy(
    frames_u8: Any,
    waveform_f32: Any,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> tuple[Any, dict[str, Any]]:
    """Convert MAGI-2 (frames [T,H,W,3] uint8, waveform [S,2] float32) to ComfyUI IMAGE + AUDIO."""
    import numpy as np
    import torch

    frames_np = np.ascontiguousarray(frames_u8)
    if frames_np.ndim != 4 or frames_np.shape[-1] != 3:
        raise ValueError(f"Expected frames [T, H, W, 3], got {frames_np.shape}")
    if np.issubdtype(frames_np.dtype, np.floating):
        images_tensor = torch.from_numpy(frames_np.astype(np.float32, copy=False)).clamp_(0.0, 1.0)
    else:
        images_tensor = torch.from_numpy(frames_np).to(torch.float32).div_(255.0)

    if waveform_f32 is None or np.asarray(waveform_f32).size == 0:
        wav_tensor = torch.zeros((1, 2, max(1, sample_rate // 10)), dtype=torch.float32)
    else:
        wav_np = np.asarray(waveform_f32, dtype=np.float32)
        if wav_np.ndim == 1:
            wav_np = np.stack([wav_np, wav_np], axis=-1)  # [S, 2]
        elif wav_np.ndim == 2 and wav_np.shape[0] <= 2 and wav_np.shape[1] > wav_np.shape[0]:
            # Already [C, S]
            wav_np = wav_np.T
        if wav_np.shape[-1] == 1:
            wav_np = np.repeat(wav_np, 2, axis=-1)
        wav_tensor = torch.from_numpy(np.ascontiguousarray(wav_np.T)).unsqueeze(0).to(torch.float32)

    audio_dict = {"waveform": wav_tensor, "sample_rate": int(sample_rate)}
    return images_tensor, audio_dict


def probe_video_dimensions(mp4_path: str) -> tuple[int, int]:
    """Return (width, height) of an MP4 video via ffprobe or ffmpeg stderr."""
    ffprobe = resolve_ffprobe()
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=s=x:p=0",
                mp4_path,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and "x" in proc.stdout.strip():
            w_str, h_str = proc.stdout.strip().splitlines()[0].split("x", 1)
            return int(w_str), int(h_str)

    ffmpeg = resolve_ffmpeg()
    proc = subprocess.run([ffmpeg, "-i", mp4_path], capture_output=True, text=True)
    match = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:\s|,|\[)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not determine video dimensions for {mp4_path}:\n{proc.stderr}")
    return int(match.group(1)), int(match.group(2))


def read_mp4_to_comfy(mp4_path: str, sample_rate: int = AUDIO_SAMPLE_RATE) -> tuple[Any, dict[str, Any]]:
    """Decode an MP4 file into native ComfyUI (IMAGE, AUDIO) tensors using ffmpeg."""
    import numpy as np

    if not os.path.isfile(mp4_path):
        raise FileNotFoundError(f"Expected generated MP4 not found: {mp4_path}")

    width, height = probe_video_dimensions(mp4_path)
    ffmpeg = resolve_ffmpeg()

    vid_proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            mp4_path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
    )
    if vid_proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed decoding video frames from {mp4_path}: {vid_proc.stderr.decode(errors='replace')}")

    frame_bytes = width * height * 3
    raw = vid_proc.stdout
    num_frames = len(raw) // frame_bytes
    if num_frames == 0:
        raise RuntimeError(f"Decoded 0 video frames from {mp4_path}")
    frames_u8 = np.frombuffer(raw[: num_frames * frame_bytes], dtype=np.uint8).reshape(num_frames, height, width, 3).copy()

    aud_proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            mp4_path,
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    )
    if aud_proc.returncode == 0 and len(aud_proc.stdout) >= 8:
        num_samples = len(aud_proc.stdout) // 8  # 2 channels * 4 bytes/float32
        waveform_f32 = np.frombuffer(aud_proc.stdout[: num_samples * 8], dtype="<f4").reshape(num_samples, 2).copy()
    else:
        waveform_f32 = np.zeros((max(1, sample_rate // 10), 2), dtype=np.float32)

    return frames_and_audio_to_comfy(frames_u8, waveform_f32, sample_rate=sample_rate)


def build_entry_command(
    config: dict[str, Any],
    samples_json_path: str,
    output_dir: str,
    *,
    has_image_or_refs: bool = False,
    enhance_prompt: bool = True,
    master_port: int | None = None,
    python_exe: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build the torchrun command and environment for ``inference/pipeline/entry.py``."""
    root = repo_root()
    entry_py = str(root / "inference" / "pipeline" / "entry.py")
    num_gpus = max(1, int(config.get("num_gpus", 1)))
    port = int(master_port) if master_port is not None else find_free_port()

    torchrun_exe = shutil.which("torchrun")
    if torchrun_exe:
        cmd = [
            torchrun_exe,
            "--nnodes=1",
            f"--nproc_per_node={num_gpus}",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=127.0.0.1:{port}",
            entry_py,
        ]
    else:
        py = python_exe or sys.executable
        cmd = [
            py,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            f"--nproc_per_node={num_gpus}",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=127.0.0.1:{port}",
            entry_py,
        ]

    config_path = str(config.get("config_path") or "").strip()
    if config_path:
        cmd.extend(["--config", os.path.expanduser(config_path)])

    kernel_backend = str(config.get("kernel_backend", "auto"))
    sparse_mode = normalize_sparse_mode(
        kernel_backend,
        str(config.get("sparse_mode", "auto")),
        has_image_or_refs=has_image_or_refs,
    )

    cmd.extend(
        [
            "--samples",
            samples_json_path,
            "--output",
            output_dir,
            "--kernel-backend",
            kernel_backend,
            "--dram-mode",
            str(config.get("dram_mode", "auto")),
            "--quant",
            str(config.get("quant_mode", "auto")),
            "--hopper-tier",
            str(config.get("hopper_tier", "auto")),
            "--sparse",
            sparse_mode,
            "--b300-step-cache",
            str(config.get("b300_step_cache", "agy_hybrid")),
            "--b300-fa4-rebalance",
            str(config.get("b300_fa4_rebalance", "v5")),
            "--video-decoder",
            str(config.get("video_decoder", "turbo")),
        ]
    )

    if not enhance_prompt:
        cmd.append("--no-enhance")

    if num_gpus == 1 and kernel_backend in ("pro6000", "hopper", "auto"):
        cmd.append("--single-gpu")

    nvfp4_path = str(config.get("nvfp4_model_path") or "").strip()
    if nvfp4_path:
        cmd.extend(["--nvfp4-model-path", os.path.expanduser(nvfp4_path)])

    nvme_cache = str(config.get("nvme_cache_dir") or "").strip()
    if nvme_cache:
        cmd.extend(["--nvme-cache-dir", os.path.expanduser(nvme_cache)])

    resident_moe = config.get("resident_moe_layers", -1)
    if resident_moe is not None and int(resident_moe) >= 0:
        cmd.extend(["--resident-moe-layers", str(int(resident_moe))])

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    root_str = str(root)
    if root_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("NCCL_NVLS_ENABLE", "0")

    ckpt_root = str(config.get("ckpt_root") or "").strip()
    if ckpt_root:
        env["MAGI2_CKPT_ROOT"] = os.path.expanduser(ckpt_root)

    cuda_devs = str(config.get("cuda_visible_devices") or "").strip()
    if cuda_devs:
        env["CUDA_VISIBLE_DEVICES"] = cuda_devs

    return cmd, env


def clear_pipeline_cache() -> None:
    """Release any cached in-process single-GPU pipeline and free GPU VRAM."""
    global _CACHED_KEY, _CACHED_PIPELINE
    with _PIPELINE_LOCK:
        _CACHED_PIPELINE = None
        _CACHED_KEY = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _pipeline_cache_key(config: dict[str, Any], sparse_mode: str) -> tuple[Any, ...]:
    return (
        str(config.get("config_path") or ""),
        str(config.get("ckpt_root") or os.environ.get("MAGI2_CKPT_ROOT", "")),
        str(config.get("kernel_backend", "auto")),
        str(config.get("dram_mode", "auto")),
        str(config.get("quant_mode", "auto")),
        str(config.get("hopper_tier", "auto")),
        sparse_mode,
        str(config.get("b300_step_cache", "agy_hybrid")),
        str(config.get("b300_fa4_rebalance", "v5")),
        str(config.get("video_decoder", "turbo")),
        str(config.get("nvfp4_model_path") or ""),
        str(config.get("nvme_cache_dir") or ""),
        int(config.get("resident_moe_layers", -1)),
    )


def _run_in_process(
    config: dict[str, Any],
    *,
    prompt: str,
    first_frame_path: str | None,
    reference_groups: list[dict[str, str]],
    resolution: str,
    aspect_ratio: str,
    fps: float,
    seconds: float,
    seed: int,
    enhance_prompt: bool,
    output_mp4: Path,
) -> tuple[Any, dict[str, Any], str]:
    global _CACHED_KEY, _CACHED_PIPELINE

    root_str = str(repo_root())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    ckpt_root = str(config.get("ckpt_root") or "").strip()
    if ckpt_root:
        os.environ["MAGI2_CKPT_ROOT"] = os.path.expanduser(ckpt_root)

    import torch

    from inference.backends import BackendOptions, build_pipeline
    from inference.common.magi2_config import load_config
    from inference.infra import parallel
    from inference.pipeline.pipeline import Request
    from inference.utils import save_video

    has_image_or_refs = bool(first_frame_path or reference_groups)
    kernel_backend = str(config.get("kernel_backend", "auto"))
    sparse_mode = normalize_sparse_mode(kernel_backend, str(config.get("sparse_mode", "auto")), has_image_or_refs)

    device = parallel.init_distributed() if torch.cuda.is_available() else torch.device("cpu")
    key = _pipeline_cache_key(config, sparse_mode)

    with _PIPELINE_LOCK:
        if _CACHED_PIPELINE is not None and _CACHED_KEY == key:
            pipeline = _CACHED_PIPELINE
        else:
            _CACHED_PIPELINE = None
            _CACHED_KEY = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            cfg_path = str(config.get("config_path") or "").strip() or str(repo_root() / "configs" / "magi2.json")
            magi_cfg = load_config(os.path.expanduser(cfg_path))
            magi_cfg.evaluation_config.video_decoder = str(config.get("video_decoder", "turbo"))

            resident_moe = int(config.get("resident_moe_layers", -1))
            backend_opts = BackendOptions(
                kernel_backend=kernel_backend,
                dram_mode=str(config.get("dram_mode", "auto")),
                quant_mode=str(config.get("quant_mode", "auto")),
                sparse_mode=sparse_mode,
                b300_step_cache=str(config.get("b300_step_cache", "agy_hybrid")),
                b300_fa4_rebalance=str(config.get("b300_fa4_rebalance", "v5")),
                hopper_tier=str(config.get("hopper_tier", "auto")),
                nvfp4_model_path=str(config.get("nvfp4_model_path") or "").strip() or None,
                nvme_cache_dir=str(config.get("nvme_cache_dir") or "").strip() or None,
                resident_moe_layers=resident_moe if resident_moe >= 0 else None,
                single_gpu=True,
            )
            pipeline = build_pipeline(magi_cfg, device, backend_opts)
            if config.get("keep_model_loaded", True):
                _CACHED_PIPELINE = pipeline
                _CACHED_KEY = key

    req = Request(
        prompt=prompt,
        image=first_frame_path,
        reference_groups=reference_groups,
        seconds=float(seconds),
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        fps=float(fps),
        seed=int(seed),
        enhance_prompt=bool(enhance_prompt),
    )

    frames, waveform = pipeline.generate(req)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    save_video(frames, waveform, str(output_mp4), fps=float(fps), sample_rate=AUDIO_SAMPLE_RATE)

    if not config.get("keep_model_loaded", True):
        clear_pipeline_cache()

    images_tensor, audio_dict = frames_and_audio_to_comfy(frames, waveform, sample_rate=AUDIO_SAMPLE_RATE)
    return images_tensor, audio_dict, str(output_mp4)


def _run_torchrun_subprocess(
    config: dict[str, Any],
    *,
    prompt: str,
    first_frame_path: str | None,
    reference_groups: list[dict[str, str]],
    resolution: str,
    aspect_ratio: str,
    fps: float,
    seconds: float,
    seed: int,
    enhance_prompt: bool,
    output_dir: Path,
    sample_name: str,
    workdir: Path,
) -> tuple[Any, dict[str, Any], str]:
    sample: dict[str, Any] = {
        "name": sample_name,
        "prompt": prompt,
        "seconds": float(seconds),
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "fps": float(fps),
        "seed": int(seed),
    }
    if first_frame_path:
        sample["image"] = first_frame_path
    if reference_groups:
        sample["reference_groups"] = reference_groups

    samples_json = workdir / "samples.json"
    samples_json.write_text(json.dumps([sample], ensure_ascii=False, indent=2), encoding="utf-8")

    cmd, env = build_entry_command(
        config=config,
        samples_json_path=str(samples_json),
        output_dir=str(output_dir),
        has_image_or_refs=bool(first_frame_path or reference_groups),
        enhance_prompt=enhance_prompt,
    )

    print(f"[RBA-MAGI-2 ComfyUI] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd=str(repo_root()))
    if proc.returncode != 0:
        raise RuntimeError(
            f"RBA-MAGI-2 subprocess exited with code {proc.returncode}. "
            "Check the ComfyUI terminal logs above for details."
        )

    output_mp4 = output_dir / f"{sample_name}.mp4"
    images_tensor, audio_dict = read_mp4_to_comfy(str(output_mp4), sample_rate=AUDIO_SAMPLE_RATE)
    return images_tensor, audio_dict, str(output_mp4)


def materialize_reference_groups(
    *,
    references: list[dict[str, Any]] | None,
    reference_image: Any,
    reference_audio: dict[str, Any] | None,
    reference_groups_json: str,
    workdir: Path,
) -> list[dict[str, str]]:
    """Convert mixed tensor/path reference inputs into MAGI-2 reference_groups list."""
    groups: list[dict[str, str]] = []
    idx = 0

    def _save_img(img_tensor: Any) -> str:
        nonlocal idx
        idx += 1
        return save_comfy_image_to_png(img_tensor, workdir / f"ref_img_{idx:03d}.png")

    def _save_aud(aud_dict: dict[str, Any]) -> str:
        nonlocal idx
        idx += 1
        return save_comfy_audio_to_wav(aud_dict, workdir / f"ref_aud_{idx:03d}.wav")

    for item in references or []:
        if item.get("image_tensor") is not None:
            groups.append({"image_path": _save_img(item["image_tensor"])})
        if item.get("image_path"):
            groups.append({"image_path": os.path.expanduser(str(item["image_path"]).strip())})

        video_path = str(item.get("video_path") or "").strip()
        audio_path = str(item.get("audio_path") or "").strip()
        audio_tensor = item.get("audio_tensor")

        if video_path:
            entry: dict[str, str] = {"video_path": os.path.expanduser(video_path)}
            if audio_tensor is not None:
                entry["audio_path"] = _save_aud(audio_tensor)
            elif audio_path:
                entry["audio_path"] = os.path.expanduser(audio_path)
            groups.append(entry)
        else:
            if audio_tensor is not None:
                groups.append({"audio_path": _save_aud(audio_tensor)})
            if audio_path:
                groups.append({"audio_path": os.path.expanduser(audio_path)})

    if reference_image is not None:
        groups.append({"image_path": _save_img(reference_image)})
    if reference_audio is not None:
        groups.append({"audio_path": _save_aud(reference_audio)})

    if reference_groups_json and reference_groups_json.strip():
        raw_text = reference_groups_json.strip()
        if os.path.isfile(os.path.expanduser(raw_text)):
            parsed = json.loads(Path(os.path.expanduser(raw_text)).read_text(encoding="utf-8"))
        else:
            parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError("reference_groups_json must be a JSON list of reference group objects")
        groups.extend(parsed)

    return groups


def generate_av(
    *,
    config: dict[str, Any],
    prompt: str,
    resolution: str,
    aspect_ratio: str,
    fps: float,
    seconds: float,
    seed: int,
    enhance_prompt: bool,
    filename_prefix: str = "rba_magi2",
    first_frame: Any = None,
    reference_image: Any = None,
    reference_audio: dict[str, Any] | None = None,
    references: list[dict[str, Any]] | None = None,
    reference_groups_json: str = "",
) -> tuple[Any, dict[str, Any], float, str]:
    """Run RBA-MAGI-2 generation and return (IMAGE, AUDIO, fps, mp4_path)."""
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    output_dir = resolve_output_dir()
    prefix = sanitize_filename_prefix(filename_prefix)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    sample_name = f"{prefix}_{seed}_{stamp}"
    output_mp4 = output_dir / f"{sample_name}.mp4"

    exec_mode = resolve_execution_mode(config)
    with tempfile.TemporaryDirectory(prefix="rba_magi2_comfy_") as tmp_dir:
        workdir = Path(tmp_dir)
        first_frame_path = save_comfy_image_to_png(first_frame, workdir / "first_frame.png") if first_frame is not None else None
        ref_groups = materialize_reference_groups(
            references=references,
            reference_image=reference_image,
            reference_audio=reference_audio,
            reference_groups_json=reference_groups_json,
            workdir=workdir,
        )

        if exec_mode == "in_process":
            images, audio, mp4_path = _run_in_process(
                config,
                prompt=prompt.strip(),
                first_frame_path=first_frame_path,
                reference_groups=ref_groups,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                fps=float(fps),
                seconds=float(seconds),
                seed=int(seed),
                enhance_prompt=bool(enhance_prompt),
                output_mp4=output_mp4,
            )
        else:
            images, audio, mp4_path = _run_torchrun_subprocess(
                config,
                prompt=prompt.strip(),
                first_frame_path=first_frame_path,
                reference_groups=ref_groups,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                fps=float(fps),
                seconds=float(seconds),
                seed=int(seed),
                enhance_prompt=bool(enhance_prompt),
                output_dir=output_dir,
                sample_name=sample_name,
                workdir=workdir,
            )

    return images, audio, float(fps), mp4_path
