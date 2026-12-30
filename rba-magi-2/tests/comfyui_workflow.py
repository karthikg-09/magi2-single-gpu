# Copyright (c) 2026 SandAI / DAGroup-PKU. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Offline CPU verification for RBA-MAGI-2 ComfyUI custom nodes and workflows.

Run:
    PYTHONPATH=. python tests/comfyui_workflow.py
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = REPO_ROOT / "comfyui" / "workflows"


def _expected_widget_slots(node_cls) -> list[tuple[str, object]]:
    """Return ordered ComfyUI widget (name, spec) entries for a custom node class.

    ComfyUI appends an automatic ``control_after_generate`` widget immediately
    after any INT widget named ``seed`` or ``noise_seed``.
    """
    specs = node_cls.INPUT_TYPES()
    widgets: list[tuple[str, object]] = []
    for section in ("required", "optional"):
        for name, spec in specs.get(section, {}).items():
            kind = spec[0]
            is_widget = isinstance(kind, list) or kind in ("INT", "FLOAT", "STRING", "BOOLEAN")
            if not is_widget:
                continue
            widgets.append((name, spec))
            if kind == "INT" and name in ("seed", "noise_seed"):
                widgets.append(("control_after_generate", (["fixed", "increment", "decrement", "randomize"],)))
    return widgets


def _entry_cli_flags() -> set[str]:
    """Extract all --flag option strings defined in inference/pipeline/entry.py via AST."""
    src = (REPO_ROOT / "inference" / "pipeline" / "entry.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-"):
                    flags.add(arg.value)
    return flags


class TestComfyUINodesAndWorkflows(unittest.TestCase):
    def test_lightweight_import_without_torch(self):
        """Top-level __init__.py and comfyui must import cleanly without pulling in torch."""
        before_torch = "torch" in sys.modules
        pkg = importlib.import_module("comfyui")
        self.assertIn("RBAMagi2Config", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RBAMagi2Reference", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RBAMagi2Generate", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("RBAMagi2Unload", pkg.NODE_CLASS_MAPPINGS)
        self.assertEqual(set(pkg.NODE_CLASS_MAPPINGS), set(pkg.NODE_DISPLAY_NAME_MAPPINGS))
        if not before_torch:
            self.assertNotIn("torch", sys.modules, "comfyui import should stay lazy and not import torch")

        # Also validate root __init__.py exposes identical mappings via package import.
        root_init = (REPO_ROOT / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("NODE_CLASS_MAPPINGS", root_init)
        self.assertIn("NODE_DISPLAY_NAME_MAPPINGS", root_init)

    def test_node_contracts(self):
        from comfyui.nodes import NODE_CLASS_MAPPINGS

        for key, cls in NODE_CLASS_MAPPINGS.items():
            inp = cls.INPUT_TYPES()
            self.assertIsInstance(inp, dict, key)
            self.assertIn("required", inp, key)
            self.assertTrue(hasattr(cls, "RETURN_TYPES"), key)
            self.assertTrue(hasattr(cls, "RETURN_NAMES"), key)
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES), key)
            fn_name = cls.FUNCTION
            self.assertTrue(callable(getattr(cls, fn_name)), f"{key}.{fn_name}")
            self.assertEqual(cls.CATEGORY, "RBA-MAGI-2")

    def test_config_and_reference_nodes_execute(self):
        from comfyui.nodes import RBAMagi2ConfigNode, RBAMagi2ReferenceNode

        cfg_node = RBAMagi2ConfigNode()
        (cfg,) = cfg_node.build_config(
            kernel_backend="pro6000",
            num_gpus=1,
            dram_mode="nvme_64g",
            quant_mode="nvfp4",
            hopper_tier="auto",
            b300_step_cache="dense",
            sparse_mode="off",
            b300_fa4_rebalance="off",
            video_decoder="turbo",
            execution_mode="auto",
            keep_model_loaded=True,
            ckpt_root="/tmp/ckpt",
        )
        self.assertEqual(cfg["kernel_backend"], "pro6000")
        self.assertEqual(cfg["dram_mode"], "nvme_64g")
        self.assertEqual(cfg["ckpt_root"], "/tmp/ckpt")

        ref_node = RBAMagi2ReferenceNode()
        (refs1,) = ref_node.append_reference(image_path="a.png")
        (refs2,) = ref_node.append_reference(previous_refs=refs1, video_path="b.mp4", audio_path="b.mp4")
        self.assertEqual(len(refs1), 1)  # previous list not mutated
        self.assertEqual(len(refs2), 2)
        self.assertEqual(refs2[0]["image_path"], "a.png")
        self.assertEqual(refs2[1]["video_path"], "b.mp4")

    def test_entry_command_builder_matches_entry_cli(self):
        from comfyui.runner import build_entry_command, normalize_sparse_mode, resolve_execution_mode

        valid_flags = _entry_cli_flags()
        self.assertIn("--kernel-backend", valid_flags)
        self.assertIn("--hopper-tier", valid_flags)
        self.assertIn("--b300-step-cache", valid_flags)

        cases = [
            ("b300", 8, "auto", "auto", "auto", "agy_hybrid", "protect", "v5", False),
            ("b300", 8, "auto", "auto", "auto", "dense", "protect", "v5", True),
            ("pro6000", 1, "nvme_64g", "nvfp4", "auto", "dense", "off", "off", False),
            ("hopper", 2, "auto", "w4", "w4_2g", "dense", "off", "off", True),
            ("hopper", 1, "auto", "w4", "extreme_1g", "dense", "off", "off", False),
        ]
        for backend, gpus, dram, quant, tier, cache, sparse, fa4, has_media in cases:
            cfg = {
                "kernel_backend": backend,
                "num_gpus": gpus,
                "dram_mode": dram,
                "quant_mode": quant,
                "hopper_tier": tier,
                "b300_step_cache": cache,
                "sparse_mode": sparse,
                "b300_fa4_rebalance": fa4,
                "video_decoder": "turbo",
                "execution_mode": "auto",
                "resident_moe_layers": 2 if backend == "pro6000" else -1,
                "ckpt_root": "/tmp/magi2_ckpt",
                "cuda_visible_devices": "0,1" if gpus == 2 else "",
            }
            self.assertEqual(resolve_execution_mode(cfg), "in_process" if gpus == 1 else "torchrun_subprocess")
            cmd, env = build_entry_command(
                cfg,
                samples_json_path="/tmp/samples.json",
                output_dir="/tmp/out",
                has_image_or_refs=has_media,
                enhance_prompt=not has_media,
                master_port=29511,
            )
            self.assertIn(f"--nproc_per_node={gpus}", cmd)
            self.assertEqual(env["MAGI2_CKPT_ROOT"], "/tmp/magi2_ckpt")

            entry_idx = next(i for i, tok in enumerate(cmd) if tok.endswith("entry.py"))
            entry_args = cmd[entry_idx + 1 :]
            for tok in entry_args:
                if tok.startswith("--"):
                    self.assertIn(tok, valid_flags, f"Unknown entry.py flag: {tok}")

            sparse_idx = entry_args.index("--sparse")
            self.assertEqual(entry_args[sparse_idx + 1], normalize_sparse_mode(backend, sparse, has_media))
            if has_media:
                self.assertEqual(entry_args[sparse_idx + 1], "off")
                self.assertIn("--no-enhance", entry_args)

    def test_media_roundtrip_and_ffmpeg_decode(self):
        from comfyui.runner import (
            materialize_reference_groups,
            probe_video_dimensions,
            read_mp4_to_comfy,
            resolve_ffmpeg,
            save_comfy_audio_to_wav,
            save_comfy_image_to_png,
        )

        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest("numpy/PIL not installed")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Image tensor/array -> PNG
            img_arr = np.zeros((1, 16, 24, 3), dtype=np.float32)
            img_arr[0, :, :, 0] = 1.0
            png_path = save_comfy_image_to_png(img_arr, tmp_path / "frame.png")
            loaded = Image.open(png_path)
            self.assertEqual(loaded.size, (24, 16))
            self.assertEqual(loaded.getpixel((0, 0)), (255, 0, 0))

            # 2. Audio dict -> WAV
            wav_arr = np.zeros((1, 2, 4410), dtype=np.float32)
            wav_arr[0, 0, :] = 0.25
            wav_path = save_comfy_audio_to_wav({"waveform": wav_arr, "sample_rate": 44100}, tmp_path / "ref.wav")
            self.assertTrue(os.path.isfile(wav_path))
            self.assertGreater(os.path.getsize(wav_path), 1000)

            # 3. Reference materialization obeys MAGI-2 group rules (image & audio stay separate; video+audio pair)
            groups = materialize_reference_groups(
                references=[
                    {"image_tensor": img_arr, "audio_tensor": {"waveform": wav_arr, "sample_rate": 44100}},
                    {"video_path": "clip.mp4", "audio_path": "clip.mp4"},
                ],
                reference_image=None,
                reference_audio=None,
                reference_groups_json='[{"image_path": "extra.png"}]',
                workdir=tmp_path,
            )
            self.assertEqual(len(groups), 4)
            self.assertEqual(set(groups[0].keys()), {"image_path"})
            self.assertEqual(set(groups[1].keys()), {"audio_path"})
            self.assertEqual(set(groups[2].keys()), {"video_path", "audio_path"})
            self.assertEqual(groups[3], {"image_path": "extra.png"})

            # 4. Synthetic MP4 -> read_mp4_to_comfy (when ffmpeg + torch available)
            ffmpeg = resolve_ffmpeg()
            mp4 = tmp_path / "tiny.mp4"
            gen = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=64x48:d=0.4:r=25",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=44100:duration=0.4",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(mp4),
                ],
                capture_output=True,
            )
            if gen.returncode == 0:
                self.assertEqual(probe_video_dimensions(str(mp4)), (64, 48))
                try:
                    import torch  # noqa: F401
                except ImportError:
                    return
                images, audio = read_mp4_to_comfy(str(mp4))
                self.assertEqual(tuple(images.shape[1:]), (48, 64, 3))
                self.assertGreaterEqual(images.shape[0], 8)
                self.assertEqual(audio["sample_rate"], 44100)
                self.assertEqual(audio["waveform"].shape[:2], (1, 2))
                self.assertGreater(audio["waveform"].shape[2], 4000)

    def test_all_workflow_jsons_valid(self):
        from comfyui.nodes import NODE_CLASS_MAPPINGS

        expected_files = {
            "rba_magi2_t2v.json",
            "rba_magi2_i2v.json",
            "rba_magi2_r2v.json",
            "rba_magi2_single_gpu_pro6000_nvfp4.json",
            "rba_magi2_hopper_lowgpu_30s.json",
        }
        actual_files = {p.name for p in WORKFLOW_DIR.glob("*.json")}
        self.assertEqual(actual_files, expected_files)

        native_types = {"Note", "LoadImage", "LoadAudio", "CreateVideo", "SaveVideo"}

        for path in sorted(WORKFLOW_DIR.glob("*.json")):
            with self.subTest(workflow=path.name):
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertIn("nodes", data)
                self.assertIn("links", data)
                self.assertEqual(data.get("version"), 0.4)

                nodes_by_id = {n["id"]: n for n in data["nodes"]}
                self.assertEqual(len(nodes_by_id), len(data["nodes"]), "Duplicate node IDs")
                self.assertGreaterEqual(data["last_node_id"], max(nodes_by_id))

                links_by_id = {}
                for link in data["links"]:
                    link_id, src_id, src_slot, dst_id, dst_slot, link_type = link
                    self.assertNotIn(link_id, links_by_id)
                    links_by_id[link_id] = link
                    self.assertIn(src_id, nodes_by_id)
                    self.assertIn(dst_id, nodes_by_id)

                    src_out = nodes_by_id[src_id]["outputs"][src_slot]
                    dst_in = nodes_by_id[dst_id]["inputs"][dst_slot]
                    self.assertEqual(src_out["type"], link_type)
                    self.assertEqual(dst_in["type"], link_type)
                    self.assertIn(link_id, src_out["links"])
                    self.assertEqual(dst_in["link"], link_id)

                self.assertGreaterEqual(data["last_link_id"], max(links_by_id))

                for node in data["nodes"]:
                    ntype = node["type"]
                    self.assertTrue(
                        ntype in NODE_CLASS_MAPPINGS or ntype in native_types,
                        f"Unexpected third-party node type {ntype} in {path.name}",
                    )
                    if ntype in NODE_CLASS_MAPPINGS:
                        cls = NODE_CLASS_MAPPINGS[ntype]
                        expected_widgets = _expected_widget_slots(cls)
                        wvals = node.get("widgets_values", [])
                        self.assertEqual(
                            len(wvals),
                            len(expected_widgets),
                            f"{path.name} node {node['id']} ({ntype}) widgets mismatch: "
                            f"got {len(wvals)}, expected {len(expected_widgets)} ({[w[0] for w in expected_widgets]})",
                        )
                        for (wname, wspec), val in zip(expected_widgets, wvals):
                            kind = wspec[0]
                            if isinstance(kind, list):
                                self.assertIn(
                                    val,
                                    kind,
                                    f"{path.name} {ntype}.{wname}={val!r} not in {kind}",
                                )
                            elif kind == "INT":
                                self.assertIsInstance(val, int)
                            elif kind == "FLOAT":
                                self.assertIsInstance(val, (int, float))
                            elif kind == "BOOLEAN":
                                self.assertIsInstance(val, bool)
                            elif kind == "STRING":
                                self.assertIsInstance(val, str)

                        # Validate declared output slots match RETURN_TYPES / RETURN_NAMES
                        self.assertEqual(
                            [o["type"] for o in node["outputs"]],
                            list(cls.RETURN_TYPES),
                        )
                        self.assertEqual(
                            [o["name"] for o in node["outputs"]],
                            list(cls.RETURN_NAMES),
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
