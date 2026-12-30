import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _activate(gates, ups, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < count
    gate = tl.minimum(tl.load(gates + offsets, valid, 0).to(tl.float32), 7.0)
    linear = tl.clamp(tl.load(ups + offsets, valid, 0).to(tl.float32), -7.0, 7.0)
    sigmoid = tl.div_rn(tl.full((BLOCK,), 1.0, tl.float32), 1.0 + libdevice.exp(-1.702 * gate))
    tl.store(gates + offsets, gate * sigmoid * (linear + 1.0), valid)


def activate_inplace(gates, ups):
    count = gates.numel()
    if count:
        _activate[(triton.cdiv(count, 1024),)](gates, ups, count, 1024)
    return gates
