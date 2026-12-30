"""The film of the preview: every picture is drawn and encoded once, a new step brings new pictures, and the bytes are those that Pillow writes.
python tests/test_preview.py"""
import io, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine.preview import Player, Once

encoded, real = [0], Image.Image.save


def save(self, *a, **k):
    encoded[0] += 1
    return real(self, *a, **k)


Image.Image.save = save


def sent(picture):
    """As ComfyUI's server does it."""
    file = io.BytesIO()
    picture.save(file, format="JPEG", quality=95, compress_level=1)
    return file.getvalue()


rng = np.random.default_rng(1)
film = lambda n, h=96, w=160: rng.integers(0, 255, (n, h, w, 3), dtype=np.uint8)
p = Player(None)
a = film(12)
p.films = {0: [(a, 12.)]}
first = [sent(p._picture(i / 12 + .01)) for i in range(12)]
assert encoded[0] == 12 and all(sent(p._picture(i / 12 + .01)) == first[i % 12] for i in range(60)) and encoded[0] == 12, encoded
plain = io.BytesIO()
real(Image.fromarray(a[3]), plain, format="JPEG", quality=95)
assert first[3] == plain.getvalue()
p.films = {0: [(film(12), 12.)]}
assert sent(p._picture(.01)) != first[0] and encoded[0] == 13                  # the next step
p.films, p.many = {0: [(film(12), 12.)], 1: [(film(7, 60, 100), 12.)]}, 2      # two generations of different length: drawn into one picture
pictures = {sent(p._picture(i / 12 + .01)) for i in range(84 * 3)}
assert len(pictures) == 84 and encoded[0] == 13 + 84 and p._picture(0).size == (320, 96) and isinstance(p._picture(0), Once), (len(pictures), encoded)
p.films = {0: [(film(150), 12.)], 1: [(film(149), 12.)]}
for i in range(400):
    p._picture(i / 12 + .01)
    assert len(p.drawn[1]) <= 160
with p:
    pass
assert p.drawn == ([], {})
print("every picture is encoded once; new films, two clips and the end are right")
