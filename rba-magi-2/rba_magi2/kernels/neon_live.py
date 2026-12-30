"""Install after ap_gatedirect. Standalone label for the validated D2/R1 live tile schedule."""
from . import neon_shared
def install(m, cfg=None):
    options = dict(disp=2,ret=1,gm=2)
    if cfg is not None:
        options.update(cfg)
    neon_shared.install(m,options)
