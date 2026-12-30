"""Downloads the model files into a ComfyUI folder: python download.py --comfy /path/to/ComfyUI"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy", type=Path, required=True, help="ComfyUI folder")
    models = p.parse_args().comfy / "models"
    if not models.is_dir():
        p.error(f"{models} does not exist")
    # the folders in the repository are those of ComfyUI/models; finished files are skipped
    snapshot_download("kg-09/magi2-single-gpu", allow_patterns=["*.safetensors", "*.pyt"], local_dir=models)


if __name__ == "__main__":
    main()
