"""Request-local attention-only overlay on existing packed KV. Never changes cache policy."""
from contextlib import contextmanager
import math
import torch
from .layout import V,A
from .routing import Route
from .centroid import corrected
from rba_magi2.kernels.attnopt import _finish

@contextmanager
def activate(model,seq,spec=None,*,max_error=None):
    """Use inside cached(). A None spec leaves attention unchanged.

    Diagnostic max_error evaluates both routes and restores local dense results
    on relative error above the threshold. Exclude it from speed benchmarks.
    """
    if max_error is not None and not 0 <= max_error < float("inf"):
        raise ValueError("expected finite nonnegative max_error")
    stats=dict(sparse_calls=0, local_fallbacks=0)
    if spec is None:
        yield stats
        return
    if len(spec)!=4 or not all(type(spec[j]) is int for j in (0,1,3)) or not math.isfinite(spec[2]):
        raise ValueError("expected (first_step, budget, alpha, trim)")
    N=seq.valid
    ROWS=seq.total//8
    # Fixed latent grid, audio and SP. Preserve all suffix blocks and every mixed Q.
    if (seq.V!=V or seq.A!=A or tuple(seq.grid)!=(26,45,80) or seq.total!=ROWS*8
            or not 0<=seq.total-N<8 or N<=V+A or N-V>8192 or N-V>ROWS
            or not 0<=spec[0]<16 or spec[2]<=0 or spec[2]>4
            or not 1<=spec[1]<(N+127)//128
            or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0]!=10):
        yield stats
        return
    middle=[x for x in model.block.layers if hasattr(x,'kv')]
    if len(middle)!=1:
        yield stats
        return
    mid=middle[0]
    kv=mid.kv
    original=kv.attend
    assert kv.world==8 and 'attend' not in vars(kv)
    start,budget,alpha,trim=spec
    if not 0<=trim<kv.num_layers//2:
        raise ValueError("invalid protected layer count")
    # Common conservative bound across all ranks, including mixed frame edges.
    if budget<200+(N-V+127)//128:
        yield stats
        return
    route=Route(kv.rank,seq.device,ROWS,N)
    assert budget>=route.max_keep
    def forward(q,kvdata,g,ctx,sinks):
        if (q.size(0)!=ROWS or kv._reuse or kv._current<start or
              not trim<=kv._seen<kv.num_layers-trim):
            return original(q,kvdata,g,ctx,sinks)
        assert ctx.valid==N and kvdata.shape==(N,16,128)
        k,v=kvdata[None].split((8,8),2)
        o,l=corrected(q[None],k,v,route,budget,alpha)
        y=q.new_empty((ROWS,8192))
        _finish[(ROWS,8)](o,l.contiguous(),sinks,g,ctx.perm,y,ROWS,N-ROWS*kv.rank,o.stride(2),o.stride(1))
        if max_error is not None:
            ref=original(q,kvdata,g,ctx,sinks)
            d=(y.float()-ref.float()).norm()
            if not bool(d <= max_error*ref.float().norm().clamp_min(1.e-12)):
                stats["local_fallbacks"]+=1
                y=ref
        stats['sparse_calls']+=1
        return y
    kv.attend=forward
    try:
        yield stats
        expected=sum(i>=start for i in kv.full_steps)*(kv.num_layers-2*trim)
        assert stats['sparse_calls']==expected
    finally:
        del kv.attend
