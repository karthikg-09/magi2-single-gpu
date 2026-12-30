import torch
import triton
import triton.language as tl

@triton.jit
def _rms(X,W,Y,T0,T1,N:tl.constexpr,B:tl.constexpr,EPS:tl.constexpr,MULTI:tl.constexpr):
    i=tl.program_id(0)
    a=tl.arange(0,B)
    j=i*N+a
    x=tl.load(X+j,a<N,0.).to(tl.float32)
    inv=tl.rsqrt(tl.sum(x*x,0)/N+EPS)
    y=x*inv
    if W is not None:
        if MULTI:
            a2=((i>=T0).to(tl.int32)+(i>=T1).to(tl.int32))*N+a
        else:
            a2=a
        y=y*tl.load(W+a2,a<N,0.).to(tl.float32)
    tl.store(Y+j,y,a<N)

def install(m):
    f=m.rms_norm
    def norm(x,weight,sizes,eps,out_dtype):
        if x.ndim!=2 or x.size(-1) not in (6144,24576) or not x.is_contiguous() or x.size(0)==0:
            return f(x,weight,sizes,eps,out_dtype)
        y=torch.empty_like(x,dtype=out_dtype)
        n=x.shape[1]
        multi=weight is not None and weight.numel()>n
        _rms[(x.size(0),)](x,weight,y,sizes[0] if multi else 0,sum(sizes[:2]) if multi else 0,n,triton.next_power_of_2(n),eps,multi,num_warps=16 if n>8192 else 8)
        return y
    m.rms_norm=norm
