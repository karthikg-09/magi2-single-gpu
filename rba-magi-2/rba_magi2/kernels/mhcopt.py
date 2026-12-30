"""Inference-only MAGI-2 mHC pre-projection, four residual streams.

Decompose each FP32 weight into three BF16 summands (verified on packing).
Compute three full BF16 x BF16 dots with independent FP32 accumulators. The
input is already BF16. Both the squared-norm sum and the projection use the
same split-K tiles. Apply the RMS scale to the 24-channel FP32 projection.
Like other split reductions this changes rounding versus the eager SGEMM.
"""
import torch
import triton
import triton.language as tl
from .mhc import _sinkhorn, _mix


@triton.jit
def _partial(X,W,Y,SK:tl.constexpr,D:tl.constexpr):
    block = tl.program_id(0)
    rows = (block // SK) * 32 + tl.arange(0,32)
    sl = block % SK
    cols = tl.arange(0,32)
    hi = tl.full((32,32),0.,tl.float32)
    mid = tl.full((32,32),0.,tl.float32)
    lo = tl.full((32,32),0.,tl.float32)
    squares = tl.full((32,32),0.,tl.float32)
    for i in range(D//(SK*32)):
        k = sl*(D//SK)+i*32+tl.arange(0,32)
        x = tl.load(X+rows[:,None]*D+k[None,:])
        woff = cols[None,:]*D+k[:,None]
        a = tl.load(W+woff,cols[None,:]<24,0.)
        b = tl.load(W+24*D+woff,cols[None,:]<24,0.)
        c = tl.load(W+48*D+woff,cols[None,:]<24,0.)
        xf = x.to(tl.float32)
        squares = tl.fma(xf,xf,squares)
        hi = tl.dot(x,a,hi)
        mid = tl.dot(x,b,mid)
        lo = tl.dot(x,c,lo)
    sums = tl.sum(squares,1)
    result = hi + (mid + lo)
    tl.store(Y+(rows*SK+sl)*32+24,sums)
    tl.store(Y+(rows[:,None]*SK+sl)*32+cols[None,:],result,cols[None,:]<24)


@triton.jit
def _finish(Y,OUT,Bias,SK:tl.constexpr,D:tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0,SK)
    j = tl.arange(0,32)
    vals = tl.load(Y+row*SK*32+i[:,None]*32+j[None,:],j[None,:]<24,0.)
    sums = tl.load(Y+row*SK*32+i*32+24)
    scale = tl.rsqrt(tl.sum(sums,0)/D+1e-6)
    bias = tl.load(Bias+j,j<24,0.)
    tl.store(OUT+row*24+j,tl.sum(vals,0)*scale+bias,j<24)


def _packed(proj):
    w=proj.weight
    key=(w.data_ptr(),None if w.is_inference() else w._version)
    if getattr(proj,'_rba_mhc_fp32_key',None)!=key:
        if torch.cuda.is_current_stream_capturing():
            return None
        a=w.bfloat16()
        rem=w-a.float()
        b=rem.bfloat16()
        c=(rem-b.float()).bfloat16()
        ok=torch.equal((a.float()+b.float())+c.float(),w)
        proj._rba_mhc_terms=torch.cat([a,b,c]) if ok else None
        proj._rba_mhc_fp32_key=key
    return proj._rba_mhc_terms


def project(s,w,bias):
    t=s.shape[0]
    sk=64
    y=s.new_empty((t,sk,32),dtype=torch.float32)
    out=s.new_empty((t,24),dtype=torch.float32)
    _partial[(t//32*sk,)](s,w,y,sk,24576,num_warps=1,num_stages=3)
    _finish[(t,)](y,out,bias,sk,24576,num_warps=1)
    return out


def install(m):
    cls=m.HyperConnection
    original=cls.pre
    if getattr(original,'_rba_mhcopt',False):
        return

    def pre(self,s,ctx):
        if (torch.is_grad_enabled() or not s.is_cuda or s.shape[0]==0 or s.shape[0]%32
            or s.shape[1:]!=(4,6144) or s.dtype!=torch.bfloat16 or not s.is_contiguous()
            or self.proj.weight.shape!=(24,24576) or self.proj.weight.dtype!=torch.float32
            or self.bias.dtype!=torch.float32):
            return original(self,s,ctx)
        w=_packed(self.proj)
        if w is None:
            return original(self,s,ctx)
        t=s.size(0)
        a,b,r=project(s,w,self.bias).split([4,4,16],-1)
        mat=torch.softmax(r.view(t,4,4),-1)+self.EPS
        res=torch.empty_like(mat,dtype=s.dtype)
        _sinkhorn[(t//32,)](mat,res,t,self.EPS,self.SINKHORN_ITERS,32,num_warps=1)
        p=a.sigmoid().to(s.dtype).contiguous()
        mixed=s.new_empty((t,6144))
        _mix[(t*12,)](s,None,p,None,mixed,6144,False,512,enable_fp_fusion=False)
        return (2*b.sigmoid()).to(s.dtype),res,mixed
    pre._rba_mhcopt=True
    cls.pre=pre
