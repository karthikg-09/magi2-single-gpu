"""Use FA4 packed grouped queries with the original LSE and FP32 sink path."""
from . import at_heads


def install(m):
    at_heads.install(m, pack_gqa=True)
