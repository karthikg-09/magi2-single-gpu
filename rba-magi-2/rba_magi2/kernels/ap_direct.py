"""Persistent BF16 gate/up with a 3D TMA descriptor reading original expert weights."""
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor
from .ap_gated import _rows

@triton.jit
def _fused(X,W,Ends,Map,Y,
           BM:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr, GM:tl.constexpr,
           CAP:tl.constexpr, SM:tl.constexpr, WS:tl.constexpr):
    pid=tl.program_id(0)
    for block in tl.range(pid,CAP*(4096//BN),SM,flatten=True,warp_specialize=WS):
        group=block // (GM*(4096//BN))
        pos=block % (GM*(4096//BN))
        tile=group*GM+pos%GM
        col=(pos//GM)*BN
        group_id=tl.load(Map+tile*2)
        e=tl.maximum(group_id,0)
        start=tl.maximum(tl.load(Map+tile*2+1),0)
        end=tl.where(group_id<0,0,tl.load(Ends+e))
        acc=tl.full((BM,BN),0.,tl.float32)
        for j in range(512//BK):
            a=X.load([start,j*BK])
            b=tl.reshape(W.load([e*2,col//2,j*BK]),(BN,BK))
            acc=tl.dot(a,tl.trans(b),acc)
        gate,up=tl.split(tl.permute(tl.reshape(acc,(BM,2,BN//2)),(0,2,1)))
        g=tl.minimum(gate.to(tl.bfloat16).to(tl.float32),7.)
        u=tl.maximum(-7.,tl.minimum(up.to(tl.bfloat16).to(tl.float32),7.))
        z=g*tl.sigmoid(1.702*g)*(1.+u)
        r=start+tl.arange(0,BM)
        c=col//2+tl.arange(0,BN//2)
        tl.store(Y+r.to(tl.int64)[:,None]*2048+c[None,:],z,r[:,None]<end)

def gated(x,w,ends,bm,bn,bk,gm,warps,stages,ws):
    n=x.size(0)
    e=ends.numel()
    counts=torch.diff(ends,prepend=ends.new_zeros(1))
    blocks=((counts+bm-1)//bm).cumsum(0,dtype=torch.int32)
    cap=triton.cdiv(triton.cdiv(n,bm)+e,gm)*gm
    mapping=torch.full((cap,2),-1,device=x.device,dtype=torch.int32)
    _rows[(e,)](ends,blocks,mapping,bm,num_warps=1)
    xd=TensorDescriptor.from_tensor(x,[bm,bk])
    wd=TensorDescriptor.from_tensor(w.view(-1,2048,512),[2,bn//2,bk])
    y=x.new_empty((n,2048))
    sm=torch.cuda.get_device_properties(x.device).multi_processor_count
    _fused[(sm,)](xd,wd,ends,mapping,y,bm,bn,bk,gm,cap,sm,ws,num_warps=warps,num_stages=stages)
    return y
