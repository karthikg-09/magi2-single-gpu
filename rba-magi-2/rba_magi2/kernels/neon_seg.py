"""Two-level GPU histogram dispatch. A private segment per token group
avoids a device-wide atomic cursor for each of the hot experts."""
import torch
import triton
import triton.language as tl
from .ev_stream import _scatter

@triton.jit
def _local_ids(Ids, Counts, N:tl.constexpr, NB:tl.constexpr, B:tl.constexpr):
    h=tl.program_id(1)
    b=tl.program_id(0)
    i=b*B+tl.arange(0,B)
    x=tl.load(Ids+h*N+i,i<N,0)
    e=tl.arange(0,256)
    hist=tl.histogram(x,256)
    padding=tl.maximum((b+1)*B-N,0)
    tl.store(Counts+(h*NB+b)*256+e,hist-tl.where(e==0,padding,0))

@triton.jit
def _tile_scan(Counts, Totals, NB:tl.constexpr, BN:tl.constexpr, E:tl.constexpr):
    h=tl.program_id(1)
    col=tl.program_id(0)*E+tl.arange(0,E)
    b=tl.arange(0,BN)
    p=Counts+(h*NB+b[:,None])*256+col[None,:]
    hist=tl.load(p,b[:,None]<NB,0)
    prefix=tl.cumsum(hist,axis=0)
    tl.store(p,prefix-hist,b[:,None]<NB)
    tl.store(Totals+h*256+col,tl.sum(hist,axis=0))

@triton.jit
def _global(Totals,Ends):
    i=tl.arange(0,512)
    hist=tl.load(Totals+i)
    end=tl.cumsum(hist,0)
    tl.store(Ends+i,end)
    tl.store(Totals+i,end-hist)

@triton.jit
def _positions(Ids,Starts,Counts,Inv,N:tl.constexpr,NB:tl.constexpr,B:tl.constexpr):
    b=tl.program_id(0)
    h=tl.program_id(1)
    i=b*B+tl.arange(0,B)
    idx=h*N+i
    e=tl.load(Ids+idx,i<N,0)
    base=tl.load(Starts+h*256+e)
    r=tl.atomic_add(Counts+(h*NB+b)*256+e,1,i<N,sem='relaxed')
    tl.store(Inv+idx,base+r,i<N)

def bucket(x,ids,warps=2,B=1024,E=8):
    s=x.shape[0]
    n=s*8
    assert ids.is_contiguous() and ids.dtype==torch.int32 and ids.shape==(2,s,8)
    nb=triton.cdiv(n,B)
    counts=ids.new_empty((2,nb,256))
    totals=ids.new_empty((512,))
    ends=torch.empty_like(totals)
    inv=torch.empty_like(ids)
    _local_ids[(nb,2)](ids,counts,n,nb,B,num_warps=4)
    _tile_scan[(256//E,2)](counts,totals,nb,triton.next_power_of_2(nb),E,num_warps=4)
    _global[(1,)](totals,ends,num_warps=4)
    _positions[(nb,2)](ids,totals,counts,inv,n,nb,B,num_warps=4)
    inputs=x.new_empty((2*n,512))
    _scatter[(s,2)](x,inv,inputs,s,num_warps=warps)
    return inputs,ends,inv
