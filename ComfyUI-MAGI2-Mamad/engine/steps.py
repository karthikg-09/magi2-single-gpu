"""The steps of a clip: the model's own Euler schedule."""
import math
import os

import torch

from .layout import SHIFT, SOUND_SHIFT, STEPS, pace


def schedule(steps=STEPS, shift=SHIFT, sound_shift=SOUND_SHIFT, sigmas=None, short=0):
    """Noise levels of the video and of the sound before every step, and the 0 at the end. 1 is pure noise, 0 the finished clip.
    sigmas: levels of the video from another node. The sound's levels then come from the same place of the schedule.
    short: steps before a LoRA starts, see layout.pace()."""
    if sigmas is None:
        even = pace(steps, short)
        video = [shift * t / (1 + (shift - 1) * t) for t in even]
    else:
        video = [float(v) for v in sigmas]
        if len(video) < 2 or not 0 < video[0] <= 1 or video[-1] != 0 or any(a <= b for a, b in zip(video, video[1:])):
            raise ValueError("sigmas must fall from 1 or less to 0.")
        even = [v / (shift - (shift - 1) * v) for v in video]
    return tuple(video), tuple(sound_shift * t / (1 + (sound_shift - 1) * t) for t in even)


def second_order():
    """Off unless MAGI2_SECOND_ORDER is 1."""
    return os.environ.get("MAGI2_SECOND_ORDER") == "1"


def lead(level, i):
    """How far the clean estimate moves on during step i, as a part of its change over the step before: DPM-Solver++(2M) in log-SNR. 0 for the first step, which starts
    at pure noise, and for the last, which ends at 0. At most 1."""
    if i == 0 or level[i - 1] >= 1 or level[i + 1] <= 0:
        return 0.
    now, before, after = (math.log((1 - level[j]) / level[j]) for j in (i, i - 1, i + 1))
    return min(1., (after - now) / (2 * (now - before)))


def sample(model, loader, plan, clips, levels, tick=lambda: None, after=lambda step, clean: None, begin=None, keep=lambda step, states: None):
    """Clips of one size. Returns the finished video [48, T, H, W] and sound [A, 64] of each. The frames and the sound that a clip was given stay clean,
    at time 0, in every step; all clips have been given the same. `tick` runs after every layer, `after` after every step with the model's current idea
    of the clips. Clean estimates D = x - t v are kept, not velocities. begin: (step, states) to go on from; keep gets the same before every step but the first."""
    x, grid, frames, sound = [[clip.video, clip.audio] for clip in clips], clips[0].grid, clips[0].frames, clips[0].sound
    n = 0 if sound is None else len(sound)

    def hold(states):
        for video, audio in states:
            for i, frame in frames.items():
                video[:, i:i + 1] = frame
            if n:
                audio[:n] = sound

    second, last = second_order(), None                              # last: the clean estimates of the step before
    if begin:
        x = [[a.to(b.device, copy=True) for a, b in zip(state, own)] for state, own in zip(begin[1], x)]
    for i in range(begin[0] if begin else 0, len(levels[0]) - 1):
        t = [level[i] for level in levels]
        times = list(t)
        hold(x)
        if frames:
            times[0] = torch.full((grid[0],), t[0], device=x[0][0].device)
            times[0][list(frames)] = 0
            times[0] = times[0].repeat_interleave(grid[1] * grid[2])
        if n:
            times[1] = torch.full((len(x[0][1]),), t[1], device=x[0][1].device)
            times[1][:n] = 0
        v = model.step(clips, x, *times, plan, loader, tick)
        clean = [[a - b * c for a, b, c in zip(*pair, t)] for pair in zip(x, v)]
        hold(clean)                                                  # so they also stay in the update below
        if not all((torch.isfinite(d[0]).all() & torch.isfinite(d[1]).all()).item() for d in clean):
            raise FloatingPointError(f"Step {i + 1} gave values that are not numbers. Check the model files.")
        for j, level in enumerate(levels):
            r, ahead = level[i + 1] / t[j], lead(level, i) if last else 0.
            for c, (state, d) in enumerate(zip(x, clean)):
                best = d[j] + (d[j] - last[c][j]) * ahead if ahead else d[j]
                state[j] = state[j] * r + best * (1 - r)
        last = clean if second else None
        after(i, [d[0] for d in clean])
        if i + 2 < len(levels[0]):
            keep(i + 1, x)
    return x
