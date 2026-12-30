"""In which steps a LoRA works: first_step and last_step of 'MAGI-2 Home Load LoRA'. A step is a noise level, however often a sampler asks the model there.

A LoRA for few steps makes long steps possible. In the first steps of a clip it also softened cuts and weakened actions, so a clip can start without it. Those steps are as long as in a
clip of 16 steps, which the model is made for; the others share the rest, see layout.pace(). As long as the others, they softened the cuts just the same."""
import os

from .layout import STEPS
from .report import Changed

END, NEAR = 10 ** 9, 5e-6


def span(spec):
    """The first and the last step in which this LoRA works."""
    first, last = spec.get("first"), spec.get("last")
    return 1 if first is None else int(first), END if last is None else int(last)


def ranged(specs):
    """Whether one of them leaves out steps."""
    return any(span(s) != (1, END) for s in specs or ())


def _used(specs):
    return [(i, *span(s)) for i, s in enumerate(specs or ()) if float(s["strength"]) and span(s)[0] <= span(s)[1]]


def sets(specs):
    """[(step, numbers of the LoRAs that work from this step on)], beginning with step 1."""
    some, out = _used(specs), []
    for step in sorted({1, *(x for _, a, b in some for x in (a, b + 1) if 1 < x < END)}):
        now = tuple(i for i, a, b in some if a <= step <= b)
        if not out or out[-1][1] != now:
            out.append((step, now))
    return out


def short_steps(specs):
    """How many steps at the start are as long as in a clip of 16 steps: those before the last LoRA starts. If another LoRA ends there, it hands over, and nothing changes."""
    some = _used(specs)
    return max((a - 1 for i, a, _ in some if not any(b == a - 1 for j, _, b in some if j != i)), default=0)


def length_note(steps, short):
    """What the report says about the length of the steps, or None."""
    if 0 < short < steps < STEPS:
        return f"{'Step 1 is' if short == 1 else f'Steps 1 to {short} are'} as long as in a clip of {STEPS} steps, because a LoRA starts after {'it' if short == 1 else 'them'}. The others share the rest of the clip."


def behind(specs, start):
    """For a sampler that begins at a later step. The node counts the steps of the whole clip, the sampler its own."""
    if not start or not ranged(specs):
        return specs
    return [dict(s, first=max(1, span(s)[0] - start), last=None if s.get("last") is None else int(s["last"]) - start) for s in specs]


def distinct(levels):
    """The different noise levels, from high to low."""
    out = []
    for v in sorted(map(float, levels), reverse=True):
        if not out or out[-1] - v > NEAR:
            out.append(v)
    return out


def for_passes(specs, sigmas, calls):
    """For a sampler that also asks the model between two steps. sigmas: levels of its steps and the end, calls: of all its passes. Returns the LoRAs with their steps counted in levels of the passes."""
    if not ranged(specs):
        return specs
    own, steps = distinct(calls), len(sigmas) - 1
    before = lambda step: sum(v > float(sigmas[step - 1]) + NEAR for v in own)
    out = []
    for s in specs:
        a, b = span(s)
        out.append(dict(s, first=before(a) + 1 if a <= steps else len(own) + 1, last=None if b >= steps else before(b + 1) if b > 0 else 0, typed=(a, b, steps)))
    return out


def working(specs, levels):
    """For every pass, whether a LoRA works in it. levels: of all passes, and the end."""
    own, some = distinct(levels[:-1]), _used(specs)
    return [any(a <= sum(x >= float(v) - NEAR for x in own) <= b for _, a, b in some) for v in levels[:-1]]


def timed(stages, levels):
    """[(noise level from which on they work, LoRAs)] for a clip with these levels, or None if nothing changes on the way. stages: from lora.stages()."""
    own = distinct(levels[:-1])
    return [(own[step - 1] + 2 * NEAR if step <= len(own) else -1., some) for step, some in stages] if len(stages) > 1 else None


def lines(specs, levels):
    """What the report says about LoRAs that leave out steps."""
    count, out = len(distinct(levels[:-1])), []
    for s in specs or ():
        (a, b), n, name = span(s), count, os.path.basename(str(s["path"]))
        if "typed" in s:
            a, b, n = s["typed"]
        if not float(s["strength"]) or a <= 1 and b >= n:
            continue
        if a <= min(b, n):
            out.append(f"{name}: " + (f"only step {a}" if a == min(b, n) else f"steps {a} to {min(b, n)}") + f" of {n}.")
        else:
            why = "it ends before this sampler starts" if b < 1 else f"last_step {b} comes before first_step {a}" if b < a else f"it starts at step {a}, and this sampler makes {n}"
            out.append(Changed(f"{name}: not used, because {why}."))
    return out
