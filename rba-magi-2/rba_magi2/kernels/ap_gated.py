"""TMA grouped BF16 gate+up GEMM with fused clamped SwiGLU.
Input weights are packed once as adjacent gate/up output channels.
"""
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _rows(Ends, Blocks, Map, BM:tl.constexpr):
    e=tl.program_id(0)
    lo=tl.load(Ends+e-1,e>0,0)
    hi=tl.load(Ends+e)
    count=tl.cdiv(hi-lo,BM)
    offset=tl.load(Blocks+e)-count
    for i in range(0,count,64):
        j=i+tl.arange(0,64)
        dst=(offset+j)*2
        tl.store(Map+dst,e,j<count)
        tl.store(Map+dst+1,lo+j*BM,j<count)


@triton.jit
def _gated(X, W, Ends, Map, Out, BM:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr,
           GM:tl.constexpr):
    block=tl.program_id(0)
    group=block // (GM*(4096//BN))
    pos=block % (GM*(4096//BN))
    tile=group*GM+pos%GM
    col=(pos//GM)*BN
    e=tl.load(Map+tile*2)
    if e < 0:
        return
    start=tl.load(Map+tile*2+1)
    end=tl.load(Ends+e)
    acc=tl.full((BM, BN),0.,tl.float32)
    for j in range(512//BK):
        a=X.load([start,j*BK])
        b=W.load([e*4096+col,j*BK])
        acc=tl.dot(a,tl.trans(b),acc)
    gate,up=tl.split(tl.reshape(acc.to(tl.bfloat16),(BM,BN//2,2)))
    g=tl.minimum(gate.to(tl.float32),7.)
    u=tl.maximum(-7.,tl.minimum(up.to(tl.float32),7.))
    z=g*tl.sigmoid(1.702*g)*(1.+u)
    r=start+tl.arange(0,BM)
    c=col//2+tl.arange(0,BN//2)
    tl.store(Out+r.to(tl.int64)[:,None]*2048+c[None,:],z,r[:,None]<end)


def pack(w):
    e=w.shape[0]
    assert tuple(w.shape)==(e,4096,512) and w.dtype==torch.bfloat16
    return w.view(e,2,2048,512).transpose(1,2).contiguous().view(-1,512)


def gated(x,w,ends,bm=128,bn=256,bk=64,gm=4,warps=4,stages=3):
    n=x.size(0)
    e=ends.numel()
    counts=torch.diff(ends,prepend=ends.new_zeros(1))
    blocks=((counts+bm-1)//bm).cumsum(0,dtype=torch.int32)
    cap=triton.cdiv(triton.cdiv(n,bm)+e,gm)*gm
    mapping=torch.full((cap,2),-1,device=x.device,dtype=torch.int32)
    _rows[(e,)](ends,blocks,mapping,bm,num_warps=1)
    xd=TensorDescriptor.from_tensor(x,[bm,bk])
    wd=TensorDescriptor.from_tensor(w,[bn,bk])
    y=x.new_empty((n,2048))
    _gated[(cap*(4096//bn),)](xd,wd,ends,mapping,y,bm,bn,bk,gm,num_warps=warps,num_stages=stages)
    return y
