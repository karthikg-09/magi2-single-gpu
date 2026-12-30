"""The length of a clip that ends on a given picture, for the sampler and for the time estimate. python tests/test_last.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import estimate as E
from engine.layout import with_last

for frames in range(1, 800):
    for asked in (frames, frames - .5):
        video, still, lead = with_last(asked, False)
        made = 4 * video - 3
        assert made - still - lead == frames and 5 <= lead <= 11 and still == 4, (asked, video, lead)      # exactly as long as asked, rounded up
        video, still, lead = with_last(asked, True)
        assert video >= 2 and lead == 0 and (asked < 4 or abs(4 * video - 3 - still - asked) <= 2), (asked, video)
plain, last, both = (E._tokens(E.read_clip(dict(width=896, height=512, seconds=5., **more))) for more in ({}, dict(last_frame=True), dict(first_frame=True, last_frame=True)))
assert last.video - plain.video == 2 * 56 * 32 and both.video == plain.video, (plain.video, last.video, both.video)
print("clips with a last picture have the right length, in the time estimate too")
