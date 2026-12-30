"""A step that is broken off anywhere and begun again gets exactly the bits that it would have got. Without a card: python tests/test_repeat.py"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L

N, STEPS, LATE = 36, 6, 7
g = torch.Generator().manual_seed(3)
energy = torch.rand(STEPS, N, 16, 3, 256, generator=g) ** 4
new = lambda: L.Plan([1., 2., 4.], torch.tensor([[.28] * 576, [.115] * 576, [.04] * 576]), torch.ones(N, 3), [1., 2., 1.58, 1.58, 2.5, 1.2], least=[1, 1, 1, 2, 1, 1])


def go(plan, first, stop=None):
    """The card's work and the reader, which begins the next step before the last layers of this one are done. Returns {(step, layer): levels}."""
    got, plan.late = {}, LATE
    plan.begin(0)
    for r in range(first, STEPS):
        for i in range(N):
            plan.layer(i)
            got[r, i] = plan.level[i].clone()
            if (r, i) == stop:
                return got
            plan.saw(i, energy[r, i])
        if r + 1 < STEPS:
            plan.begin(r + 1 - first)
    return got


want = go(new(), 0)
same = lambda got, r: len(got) == (STEPS - r) * N and all(torch.equal(got[k], want[k]) for k in got)
for r in range(1, STEPS):
    for i in (0, 1, 17, N - LATE, N - 1):
        plan = new()
        go(plan, 0, (r, i))
        if i >= N - LATE and r + 1 < STEPS:
            plan.begin(r + 1)                                      # the reader was already at the next step
        assert same(go(plan.again(r), r), r), (r, i)
        second = plan.again(r)                                     # broken off a second time: in the same step
        go(second, r, (r, 5))
        assert same(go(plan.again(r), r), r), (r, i, "the same step twice")
        if r + 1 < STEPS:                                          # or in the next one
            second = plan.again(r)
            go(second, r, (r + 1, 5))
            assert same(go(second.again(1), r + 1), r + 1), (r, i, "the next step too")
print("a step that is begun again gets the same bits, wherever it was broken off")
