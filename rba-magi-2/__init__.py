# Copyright (c) 2026 SandAI / DAGroup-PKU. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""ComfyUI custom node entry point for RBA-MAGI-2.

Kept strictly lightweight (no torch/CUDA imports at module load time) so importing
this repository as a ComfyUI custom node package never slows down startup or
affects standard ``torchrun inference/pipeline/entry.py`` execution.
"""

from .comfyui.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
