"""Compute equivalent FP32 router outputs without materializing triplicated activations."""
import torch
import triton
import triton.language as tl
from .router import components, _select


@triton.jit
def _scores(X,W,S,N:tl.constexpr,H:tl.constexpr,M:tl.constexpr,B:tl.constexpr,K:tl.constexpr):
    r=tl.program_id(0)*M+tl.arange(0,M)
    h=tl.program_id(1)
    c=tl.program_id(2)*B+tl.arange(0,B)
    acc=tl.zeros((M,B),tl.float32)
    for i in range(1536//K):
        k=i*K+tl.arange(0,K)
        x=tl.load(X+(r[:,None]*H+h)*512+(k[None,:]%512),r[:,None]<N,0.)
        w=tl.load(W+(h*256+c[:,None])*1536+k[None,:])
        acc=tl.dot(x,tl.trans(w),acc)
    tl.store(S+(h*N+r[:,None])*256+c[None,:],acc,r[:,None]<N)


def scores(x,w,m=128,b=128,k=64,warps=4,stages=3):
    n,h,d=x.shape
    assert d==512 and x.is_contiguous() and w.is_contiguous()
    s=x.new_empty((h,n,256),dtype=torch.float32)
    _scores[(triton.cdiv(n,m),h,256//b)](x,w,s,n,h,m,b,k,num_warps=warps,num_stages=stages)
    return s



def install(m):
    orig=m.MultiHeadMoE._route
    def route(self,x):
        n,h,d=x.shape
        if (torch.is_grad_enabled() or not x.is_cuda or x.dtype!=torch.bfloat16
                or not x.is_contiguous() or n==0 or h!=2 or d!=512 or n*h*512>=2**31
                or self.top_k!=8 or self.num_experts!=256
                or torch.cuda.get_device_capability(x.device)!=(10,3)):
            return orig(self,x)
        rows=slice(self.head_start*256,(self.head_start+h)*256)
        gate=self.router.weight[rows].view(h,256,d)
        bias=self.router.expert_bias[rows].view(h,256)
        # Retain the pre-existing router decomposition, omitting only the repeated inputs.
        if not hasattr(self,'_rba_gate'):
            self._rba_gate=components(gate)
        logits=scores(x,self._rba_gate,m=128,b=128,k=64,warps=4,stages=3)
        prob=logits.new_empty(h,n,8)
        ids=logits.new_empty((h,n,8),dtype=torch.int32)
        _select[(h*n,)](logits,bias,prob,ids,n,self.route_scale,num_warps=1)
        return prob,ids
    m.MultiHeadMoE._route=route
