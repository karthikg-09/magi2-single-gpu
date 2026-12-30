"""An hour of computing must not be lost because decoding fails: video and sound go into a file in ComfyUI's output folder, which 'MAGI-2 Home Load Latent' reads.
ComfyUI's own 'Load Latent' reads the picture part of it as well."""
import json
import logging
import os

import torch

log = logging.getLogger("MAGI-2 Home")
FOLDER = "latents"
NODE = "MAGI-2 Home Load Latent"


def _names():
    import folder_paths
    folder = os.path.join(folder_paths.get_output_directory(), FOLDER)
    return folder, sorted((f for f in (os.listdir(folder) if os.path.isdir(folder) else ()) if f.startswith("MAGI-2") and f.endswith(".latent")), reverse=True)


def save(samples):
    """Samples -> path of the file."""
    import folder_paths
    from comfy.latent_formats import Wan22
    from safetensors.torch import save_file
    video, sound, fps, _ = samples
    folder, name, count, _, _ = folder_paths.get_save_image_path(FOLDER + "/MAGI-2", folder_paths.get_output_directory())
    path = os.path.join(folder, f"{name}_{count:05}_.latent")
    tensors = {"latent_tensor": Wan22().process_out(video.float().cpu()[None]).contiguous(), "latent_format_version_0": torch.tensor([]), "magi2_sound": sound.float().cpu().contiguous()}
    save_file(tensors, path, metadata={"magi2": json.dumps(dict(fps=float(fps), still=getattr(samples, "still", 0), lead=getattr(samples, "lead", 0)))})
    return path


def load(name):
    """Name in the output folder -> Samples."""
    from comfy.latent_formats import Wan22
    from safetensors import safe_open
    from .alisson import Samples
    folder, names = _names()
    if name not in names:
        raise FileNotFoundError(f"{name} is not in {folder}.")
    with safe_open(os.path.join(folder, name), "pt") as f:
        about = json.loads(f.metadata()["magi2"])
        return Samples.of(Wan22().process_in(f.get_tensor("latent_tensor"))[0], f.get_tensor("magi2_sound"), about["fps"], still=about["still"], lead=about["lead"])


class Rescue:
    """with Rescue(samples, risky): decoding. An error saves the clip and says how to go on. risky: the RAM is so short that the system may end ComfyUI without
    an error, so the clip is saved before and the file removed afterwards."""
    def __init__(self, samples, risky=False):
        self.samples, self.risky, self.path = samples, risky, None

    def _save(self):
        try:
            self.path = save(self.samples)
        except Exception as e:                                         # the first error matters more
            log.warning("The clip could not be saved: %s", e)

    def __enter__(self):
        if self.risky:
            self._save()
            if self.path:
                log.info("Little RAM is free, so the clip was saved before decoding: %s. The file is removed when decoding has worked.", self.path)
        return self

    def __exit__(self, kind, error, trace):
        from comfy.model_management import InterruptProcessingException
        if error is None:
            if self.path:
                os.remove(self.path)
            return False
        if isinstance(error, Exception) and not isinstance(error, InterruptProcessingException):
            if self.path is None:
                self._save()
            if self.path:
                raise RuntimeError(f"Decoding failed: {error}\nThe clip is not lost. It was saved as {self.path}. To decode it later, connect '{NODE}' to 'MAGI-2 Home Decode'.") from error
        return False


class MAGI2HomeLoadLatent:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    OUTPUT_TOOLTIPS = ("Video and sound. Connect to 'MAGI-2 Home Decode'.",)
    FUNCTION = "load"
    DESCRIPTION = "Loads a clip that was saved because decoding failed."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file": (_names()[1], {"tooltip": f"From the folder output/{FOLDER}. The newest comes first."})}}

    @classmethod
    def IS_CHANGED(cls, file):
        path = os.path.join(_names()[0], file)
        return os.path.getmtime(path) if os.path.isfile(path) else ""

    def load(self, file):
        return (load(file),)
