"""Use a per-1024-assignment histogram, keeping the live gate projection."""
from . import neon_live


def install(m):
    neon_live.install(m, dict(ev=True, block=1024, ec=8, bw=2))
