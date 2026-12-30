"""The moving picture in a sampling node while it denoises. After every step the clean latents become a short film, and a thread plays it in the node until the next step is done.
It goes through ComfyUI's own preview channel, so it needs no other pack and no setting. ComfyUI's setting 'Live preview method' decides: none shows nothing, latent2rgb always takes the
latents, everything else takes the tiny decoder if models/vae_approx holds one. A fault here never stops a clip."""
import io, logging, os, threading, time
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

log = logging.getLogger("MAGI-2 Home")
TINY = "lighttaew2_2"                                                # the tiny decoder for Wan 2.2, by the name that ComfyUI knows
FASTEST = 12.5                                                       # pictures per second that are sent at most; the film still runs in real time
FRAMES = 160                                                         # pictures that one film keeps in RAM at most
MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preview.safetensors")      # without the tiny decoder: latents to small pictures, fitted on finished clips


class Small(torch.nn.Module):
    """After the tiny decoder: its output as small pictures."""
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        x = torch.nn.functional.pixel_shuffle(x, 2).clamp(0, 1)
        return torch.nn.functional.interpolate(x.float(), self.size, mode="area").mul(255).round().byte()


class Once(Image.Image):
    """A picture that is encoded only the first time. The film goes round until the next step is done, and ComfyUI saves every picture that it sends."""
    data = None

    def save(self, file, format=None, **how):
        if self.data is None:
            here = io.BytesIO()
            super().save(here, format=format, **how)
            self.data = here.getvalue()
        file.write(self.data)


class Player:
    """with Player(node_id) as player: player.show(clean latents, fps) after every step. own: the node is ours; if not, ComfyUI's own preview runs beside it. many: clips in the picture."""
    def __init__(self, node_id, own=True, many=1):
        self.films, self.many, self.mode, self.file, self.model, self.previewer, self.map, self.drawn = {}, many, None, None, None, None, None, ([], {})
        self.over, self.thread, self.steps, self.seconds = threading.Event(), None, 0, 0.
        try:
            self._choose(node_id, own)
        except Exception as e:
            log.info("No preview: %s", e)

    def _choose(self, node_id, own):
        import folder_paths
        import latent_preview
        from comfy.cli_args import LatentPreviewMethod as Method, args
        from server import PromptServer
        try:
            from comfy_execution.progress import get_progress_state
            self.registry = get_progress_state()
        except ImportError:                                          # an older ComfyUI
            self.registry = None
        self.server, self.node_id, self.edge = PromptServer.instance, node_id, max(64, int(getattr(args, "preview_size", 512)))
        prompt = getattr(self.registry, "prompt_id", None) or getattr(self.server, "last_prompt_id", None)
        extra = next((job[3] for job in list(self.server.prompt_queue.currently_running.values()) if job[1] == prompt), {})
        if extra.get("preview_method") == "none":                    # chosen by the user: ComfyUI's own standard is called 'default'
            return
        shared = ((extra.get("extra_pnginfo") or {}).get("workflow") or {}).get("extra") or {}
        if shared.get("VHS_latentpreview") and hasattr(latent_preview.get_previewer, "__wrapped__") and args.preview_method != Method.NoPreviews and self.many == 1:
            self.mode = "theirs" if own else None                    # VideoHelperSuite plays it. In ComfyUI's samplers it is already called
            return
        if args.preview_method != Method.Latent2RGB and torch.cuda.is_available():
            names = folder_paths.get_filename_list("vae_approx")
            self.file = next((folder_paths.get_full_path("vae_approx", n) for n in names if n.replace("\\", "/").rsplit("/", 1)[-1].startswith(TINY)), None)
        self.mode = "own"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        """Nothing is sent any more after this."""
        self.over.set()
        if self.thread is not None:
            self.thread.join()
        self.films, self.model, self.drawn = {}, None, ([], {})
        if self.steps:
            log.info("Preview: %s, %.2f s per step", "tiny decoder" if self.file else "from the latents", self.seconds / self.steps)

    def _stop(self, e):
        log.warning("The preview stopped. The clip goes on. %s: %s", type(e).__name__, e)
        self.mode = None

    def show(self, clips, fps, place=0):
        """clips: clean latents [48, T, H, W], normalised. place: where in the picture, if several generations run together."""
        if self.mode is None:
            return
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                if self.mode == "theirs" and len(clips) == 1:
                    try:
                        self._theirs(clips[0])
                    except Exception as e:
                        log.warning("VideoHelperSuite's animated preview does not work here, so this pack plays its own. %s: %s", type(e).__name__, e)
                        self.mode = "own"
                if self.mode == "own" or len(clips) > 1:
                    n = max(self.many, len(clips))
                    self.films[place] = [self._film(x, fps, self._cell(n)) for x in clips]
                    if self.thread is None:
                        self.thread = threading.Thread(target=self._play, name="MAGI-2 Home preview", daemon=True)
                        self.thread.start()
        except Exception as e:
            self._stop(e)
        self.steps, self.seconds = self.steps + 1, self.seconds + time.perf_counter() - start

    # ---- the pictures

    @staticmethod
    def _columns(n):
        return -(-n // round(n ** .5))

    def _cell(self, n):
        return self.edge if n == 1 else min(self.edge, 2 * self.edge // self._columns(n))

    def _film(self, x, fps, edge):
        """(pictures [N, height, width, 3], pictures per second)"""
        h, w = x.shape[2:]
        size = max(1, round(edge * h / max(h, w))), max(1, round(edge * w / max(h, w)))
        frames, rate = None, fps
        if self.file:
            try:
                frames = self._decoded(x, size)
            except torch.cuda.OutOfMemoryError:
                pass
            except Exception as e:                                   # another file than expected
                log.warning("The tiny decoder %s does not work here, so the preview comes from the latents. %s: %s", self.file, type(e).__name__, e)
                self.file = None
        if frames is None:
            every = -(-(4 * x.shape[1] - 3) // FRAMES)
            frames = self._sketched(x, size, every)
            if frames is not None:
                return frames, fps / every
            frames, rate = self._coloured(x, size), fps / 4
        every = -(-len(frames) // FRAMES)
        return frames[::every], rate / every

    def _sketched(self, x, size, every=1):
        """Every frame, by a linear map: a latent pixel and its neighbours give 4 x 4 pixels in 4 frames. On the processor. None if the map cannot be read."""
        if self.map is None:
            try:
                m = {key: value.float() for key, value in load_file(MAP).items()}
                if {key: tuple(value.shape) for key, value in m.items()} != {"weight": (192, 48, 3, 3), "bias": (192,), "first.weight": (48, 48, 3, 3), "first.bias": (48,)}:
                    raise ValueError("unknown contents")
                self.map = m
            except Exception as e:
                log.warning("The preview is rough, because engine/preview.safetensors cannot be read. Install this pack again. %s: %s", type(e).__name__, e)
                self.map = {}
        if not self.map:
            return None
        f, m, x, pictures, n = torch.nn.functional, self.map, x.movedim(1, 0).float().cpu(), [], 0
        for at in range(0, len(x), 8):                               # a few latent frames at a time, to save RAM
            z, films = f.pad(x[at:at + 8], (1, 1, 1, 1), mode="replicate"), []
            if at == 0:                                              # the first latent frame is a single video frame
                films.append(f.pixel_shuffle(f.conv2d(z[:1], m["first.weight"], m["first.bias"]), 4))
                z = z[1:]
            if len(z):
                films.append(f.pixel_shuffle(f.conv2d(z, m["weight"], m["bias"]).unflatten(1, (4, 48)).flatten(0, 1), 4))
            films = torch.cat(films)
            some = films[-n % every::every].clamp(0, 1).mul(255).round().byte().movedim(1, 3).contiguous().numpy()
            pictures += [np.asarray(Image.fromarray(p).resize(size[::-1], Image.Resampling.BICUBIC)) for p in some]
            n += len(films)
        return np.stack(pictures)

    @staticmethod
    def _coloured(x, size):
        """One picture per latent frame, by ComfyUI's colour table for Wan 2.2. Only if the map cannot be read."""
        from comfy.latent_formats import Wan22
        factors, bias = torch.tensor(Wan22.latent_rgb_factors), torch.tensor(Wan22.latent_rgb_factors_bias)
        rgb = torch.einsum("cthw,cr->thwr", x.float().cpu(), factors) + bias
        rgb = ((rgb + 1) / 2).clamp(0, 1).mul(255).byte().numpy()
        return np.stack([np.asarray(Image.fromarray(p).resize(size[::-1], Image.Resampling.BICUBIC)) for p in rgb])

    def _decoded(self, x, size):
        """Every frame, by the tiny decoder: one latent frame after the other, so that little card memory is enough. It leaves the card again at once."""
        from comfy import model_management as mm, utils
        from comfy.latent_formats import Wan22
        from comfy.taesd.taehv import TAEHV, apply_model_with_memblocks
        device = mm.get_torch_device()
        if torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) < 1e9:
            return None
        if self.model is None:
            whole = TAEHV(latent_channels=48)
            whole.load_state_dict(utils.load_torch_file(self.file, safe_load=True))
            self.model = whole.decoder.half().eval()
        net, x = None, Wan22().process_out(x[None].float().cpu())[0]  # it wants the latents as the VAE has them
        try:
            net = torch.nn.Sequential(*self.model.to(device), Small(size))
            frames = apply_model_with_memblocks(net, x.movedim(1, 0)[None].to(device, torch.float16), False, False, output_device=torch.device("cpu"), decode=True)
            return frames[0, 3:].movedim(1, 3).contiguous().numpy()
        finally:
            del net
            self.model.to("cpu")                                     # its memory stays in PyTorch's pool, where the next step takes it

    # ---- playing them

    def _theirs(self, x):
        import latent_preview
        from comfy import model_management as mm
        from comfy.latent_formats import Wan22
        self.previewer = self.previewer or latent_preview.get_previewer(mm.get_torch_device(), Wan22())
        picture = self.previewer.decode_latent_to_preview_image("JPEG", x[None])
        if picture is not None:
            self._send(picture)

    def _picture(self, now):
        films = sorted(dict(self.films).items())
        at = [(place + i, frames, int(now * rate) % len(frames)) for place, some in films for i, (frames, rate) in enumerate(some)]
        if [id(frames) for _, frames, _ in at] != [id(frames) for frames in self.drawn[0]]:       # a step is done: new films
            self.drawn = [frames for _, frames, _ in at], {}
        key, known = tuple(n for *_, n in at), self.drawn[1]
        if key not in known:
            picture = self._draw([(place, Image.fromarray(frames[n])) for place, frames, n in at])
            picture.__class__ = Once
            if len(known) >= FRAMES:                                 # films of different lengths meet in ever new pairs
                known.clear()
            known[key] = picture
        return known[key]

    def _draw(self, shown):
        n = max(self.many, len(shown))
        if n == 1:
            return shown[0][1]
        columns, w, h = self._columns(n), max(p.width for _, p in shown), max(p.height for _, p in shown)
        whole = Image.new("RGB", (columns * w, -(-n // columns) * h))
        for i, p in shown:
            whole.paste(p, (i % columns * w + (w - p.width) // 2, i // columns * h + (h - p.height) // 2))
        return whole

    def _play(self):
        start = time.monotonic()
        try:
            while not self.over.is_set():
                now = time.monotonic() - start
                if self.server.messages.qsize() < 20:                # a slow connection gets fewer pictures, not late ones
                    self._send(("JPEG", self._picture(now), None))
                tick = 1 / min(FASTEST, max(rate for some in dict(self.films).values() for _, rate in some))
                self.over.wait(tick - (time.monotonic() - start) % tick)
        except Exception as e:
            self._stop(e)

    def _send(self, picture):
        """Not through ProgressBar: that asks whether Cancel was pressed, and whoever asks first takes the answer away from the sampler."""
        if self.registry is not None and self.node_id is not None:
            now = self.registry.nodes.get(self.node_id) or dict(value=0, max=1)
            self.registry.update_progress(self.node_id, now["value"], now["max"], picture)
            from comfy_api import feature_flags
            if feature_flags.supports_feature(self.server.sockets_metadata, self.registry.client_id, "supports_preview_metadata"):
                return
        from protocol import BinaryEventTypes
        self.server.send_sync(BinaryEventTypes.UNENCODED_PREVIEW_IMAGE, picture, self.server.client_id)


class Place:
    """The player of a run, as one of its generations sees it."""
    def __init__(self, player, place):
        self.player, self.place = player, place

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def show(self, clips, fps):
        self.player.show(clips, fps, self.place)
