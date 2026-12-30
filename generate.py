"""Makes one MAGI-2 clip with headless ComfyUI.

python generate.py --comfy /path/to/ComfyUI --prompt prompts/rain_duel.txt --out duel.mp4
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# 10 of the 16 steps of MAGI-2's own schedule (shift 7): the first six, then 9, 12, 15 and 16.
KEPT = (0, 1, 2, 3, 4, 5, 8, 11, 14, 15)


def sigmas():
    even = [1 - i / 16 for i in KEPT]
    return [7 * u / (1 + 6 * u) for u in even] + [0.0]


def graph(prompt, width, height, seconds, fps, seed, steps, bits, ram_gb):
    """The ComfyUI workflow in API form."""
    sampler = dict(model=["1", 0], add_noise="enable", noise_seed=seed, steps=steps, cfg=1.0, sampler_name="euler", scheduler="simple", positive=["2", 0],
                   latent_image=["3", 0], start_at_step=0, end_at_step=10000, return_with_leftover_noise="disable", quality="best", bits=f"{bits:g}*{steps}",
                   video_shift=7.0, audio_shift=3.0)
    nodes = {
        "1": ("MAGI2HomeLoadModel", dict(experts="magi2_experts_1bit.safetensors", trunk="auto", ram_gb=ram_gb, trunk_layers=-1, card_gb=-1.0, ssd_gb_s=0.0,
                                         read_ahead="auto", retries=3, unload_models=True, self_test=False, keep_timings=False, keep_free_gb=1.0, min_bits="auto",
                                         piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto")),
        "2": ("MAGI2HomeTextEncode", dict(text_encoder="qwen3.5_27b_w4a8_int.safetensors", prompt=prompt)),
        "3": ("MAGI2HomeEmptyLatent", dict(width=width, height=height, seconds=seconds, fps=fps, frame_fit="crop", batch_size=1)),
        "4": ("VAELoader", dict(vae_name="wan2.2_vae.safetensors")),
        "6": ("MAGI2HomeKSamplerAdvanced", sampler),
        "7": ("PreviewAny", dict(source=["6", 2])),
        "8": ("MAGI2HomeDecode", dict(samples=["6", 0], vae=["4", 0], video="all", drop_last_frames=True)),
        "9": ("CreateVideo", {"images": ["8", 0], "fps": ["8", 2], "audio": ["8", 1], "bit_depth": "auto", "color_space": "sRGB", "chroma_subsampling": "auto", "codec": "none"}),
        "10": ("SaveVideo", {"video": ["9", 0], "filename_prefix": "video/magi2", "format": "mp4", "codec": "auto", "format.codec": "auto"}),
    }
    if steps == 10:
        nodes["5"] = ("ManualSigmas", dict(sigmas=", ".join(f"{v:.7f}" for v in sigmas())))
        sampler["sigmas"] = ["5", 0]
    return {k: {"class_type": kind, "inputs": inputs} for k, (kind, inputs) in nodes.items()}


def call(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.loads(reply.read())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comfy", type=Path, required=True, help="ComfyUI folder")
    p.add_argument("--prompt", type=Path, required=True, help="text file with the prompt")
    p.add_argument("--out", type=Path, default=Path("out.mp4"))
    p.add_argument("--steps", type=int, choices=(10, 16), default=10)
    p.add_argument("--width", type=int, default=896)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--fps", type=float, choices=(12.5, 25), default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bits", type=float, default=4, help="bits per expert weight, 1 to 4")
    p.add_argument("--ram-gb", type=int, default=0, help="RAM for the experts, 0: automatic")
    p.add_argument("--port", type=int, default=8188)
    a = p.parse_args()
    prompt = a.prompt.read_text(encoding="utf-8")
    steps_py = a.comfy / "custom_nodes/ComfyUI-MAGI2-Mamad/engine/steps.py"
    if a.steps == 10 and (not steps_py.is_file() or "MAGI2_SECOND_ORDER" not in steps_py.read_text(encoding="utf-8")):
        p.error("copy ComfyUI-MAGI2-Mamad from this repository into ComfyUI/custom_nodes, see README.md")

    log_path = a.out.with_suffix(".log")
    with open(log_path, "w") as log:
        server = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(a.port), "--disable-auto-launch"], cwd=a.comfy, stdout=log,
                                  stderr=subprocess.STDOUT, env={**os.environ, "MAGI2_SECOND_ORDER": "1" if a.steps == 10 else "0"})
        try:
            for _ in range(180):
                if server.poll() is not None:
                    sys.exit(f"ComfyUI ended, see {log_path}")
                try:
                    call(a.port, "/system_stats")
                    break
                except (urllib.error.URLError, OSError):
                    time.sleep(1)
            else:
                sys.exit(f"ComfyUI did not start, see {log_path}")
            start = time.time()
            try:
                job = call(a.port, "/prompt", {"prompt": graph(prompt, a.width, a.height, a.seconds, a.fps, a.seed, a.steps, a.bits, a.ram_gb)})["prompt_id"]
            except urllib.error.HTTPError as e:
                sys.exit("ComfyUI refused the workflow: " + e.read().decode()[:2000])
            while job not in (history := call(a.port, f"/history/{job}")):
                if server.poll() is not None:
                    sys.exit(f"ComfyUI ended, see {log_path}")
                time.sleep(1)
            result = history[job]
            if result["status"]["status_str"] != "success":
                errors = [m for m in result["status"]["messages"] if "error" in m[0]]
                sys.exit(json.dumps(errors)[:2000])
            saved = result["outputs"]["10"]
            file = next(item for items in saved.values() if isinstance(items, list) for item in items if isinstance(item, dict) and "filename" in item)
            shutil.copy(a.comfy / "output" / file.get("subfolder", "") / file["filename"], a.out)
            print(f"{a.out}: {time.time() - start:.0f} s, model loading included")
        finally:
            server.terminate()


if __name__ == "__main__":
    main()
