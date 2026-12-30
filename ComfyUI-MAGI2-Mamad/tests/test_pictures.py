"""Large reference pictures: the text encoder sees them at about 1 megapixel, small ones as before, and attention without a mask gives the same.
python tests/test_pictures.py"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import references as R, text as T

QWEN = 65536, 16777216                                           # Qwen's own limits
for w, h in (*R.SIZES, (640, 480), (100, 80), (1000, 1000), (896, 1152), (1024, 1024), (1254, 836), (1182, 887)):
    assert T._size(1, w, h, *T.IMAGE) == T._size(1, w, h, *QWEN), (w, h)
for w, h in ((3000, 2000), (3840, 2160), (4000, 3000), (2160, 3840), (1920, 1080), (12000, 700)):
    a, b = T._size(1, w, h, *T.IMAGE)
    assert 900000 < a * b <= 1100000 and abs(a / b / (w / h) - 1) < .15, (w, h, a, b)
    assert a * b // 1024 * 8 < T.MASKED                         # 8 pictures keep the mask

torch.manual_seed(1)
q, k, v = torch.randn(1, 8, 300, 32), torch.randn(1, 2, 300, 32), torch.randn(1, 2, 300, 32)
mask = torch.full((300, 300), torch.finfo(torch.bfloat16).min / 4).triu_(1)
full = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), attn_mask=mask).transpose(1, 2).reshape(1, 300, 256)
ours = T.causal(q, k, v, 8, mask=None, skip_reshape=True, preferred_attention=None, enable_gqa=True)
assert ours.shape == full.shape and (ours - full).abs().max() < 1e-5, (ours - full).abs().max()
print("large pictures are shown at about 1 megapixel, small ones as before; attention without a mask gives the same")
