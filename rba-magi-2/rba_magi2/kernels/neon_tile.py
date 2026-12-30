"""Exact BF16 grouped expert tile map shared between the two projections.
For the final GM group mask only the unassigned rows. The persistent
schedule stops at the device count rather than the allocation bound.
"""
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor
from .ap_gated import _rows
import torch

@triton.jit
def _tile_ends(Ends, Blocks):
    j=tl.arange(0,512)
    hi=tl.load(Ends+j)
    lo=tl.load(Ends+j-1,j>0,0)
    count=tl.cdiv(hi-lo,128)
    tl.store(Blocks+j,tl.cumsum(count,0))

@triton.jit
def _project(X,W,Ends,Blocks,Map,Y,
             N:tl.constexpr, K:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr,
             GM:tl.constexpr, SM:tl.constexpr, GATE:tl.constexpr, WS:tl.constexpr):
    total=tl.load(Blocks+511)
    padded=tl.cdiv(total,GM)*GM
    pid=tl.program_id(0)
    for block in tl.range(pid,padded*(N//BN),SM,flatten=True,warp_specialize=WS):
        group=block//(GM*(N//BN))
        sub=block%(GM*(N//BN))
        tile=group*GM+sub%GM
        col=(sub//GM)*BN
        idx=tl.minimum(tile,total-1)
        expert=tl.load(Map+idx*2)
        start=tl.load(Map+idx*2+1)
        end=tl.where(tile<total,tl.load(Ends+expert),0)
        acc=tl.full((128,BN),0.,tl.float32)
        for j in range(K//BK):
            a=X.load([start,j*BK])
            if GATE:
                b=tl.reshape(W.load([expert*2,col//2,j*BK]),(BN,BK))
            else:
                b=W.load([expert*512+col,j*BK])
            acc=tl.dot(a,tl.trans(b),acc)
        r=start+tl.arange(0,128)
        if GATE:
            gate,up=tl.split(tl.permute(tl.reshape(acc,(128,2,BN//2)),(0,2,1)))
            g=tl.minimum(gate.to(tl.bfloat16).to(tl.float32),7.)
            u=tl.maximum(-7.,tl.minimum(up.to(tl.bfloat16).to(tl.float32),7.))
            out=g*tl.sigmoid(1.702*g)*(1.+u)
            c=col//2+tl.arange(0,BN//2)
            tl.store(Y+r.to(tl.int64)[:,None]*2048+c[None,:],out,r[:,None]<end)
        else:
            c=col+tl.arange(0,BN)
            tl.store(Y+r[:,None]*512+c[None,:],acc,r[:,None]<end)

def make_map(ends,n):
    assert ends.numel()==512 and ends.dtype==torch.int32
    blocks=torch.empty_like(ends)
    _tile_ends[(1,)](ends,blocks,num_warps=4)
    table=ends.new_empty((triton.cdiv(n,128)+512,2))
    _rows[(512,)](ends,blocks,table,128,num_warps=1)
    return blocks,table

def project(x,w,ends,layout,gate,bn,bk,gm,warps,stages,ws=True):
    n,k=x.shape
    assert (k==512 if gate else k==2048) and x.is_contiguous() and w.is_contiguous()
    width=4096 if gate else 512
    a=TensorDescriptor.from_tensor(x,[128,bk])
    if gate:
        b=TensorDescriptor.from_tensor(w.view(-1,2048,k),[2,bn//2,bk])
    else:
        b=TensorDescriptor.from_tensor(w.view(-1,k),[bn,bk])
    out=x.new_empty((n,2048 if gate else 512))
    sm=torch.cuda.get_device_properties(x.device).multi_processor_count
    _project[(sm,)](a,b,ends,*layout,out,width,k,bn,bk,gm,sm,gate,ws,num_warps=warps,num_stages=stages)
    return out
