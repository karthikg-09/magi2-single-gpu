"""MAGI-2 expert parallel BF16 fast path. Router and distributed layout are unchanged."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _act(X,Y,N:tl.constexpr,B:tl.constexpr):
    pid = tl.program_id(0)
    r = (pid // (N//B)).to(tl.int64)
    col = (pid % (N//B))*B + tl.arange(0,B)
    a = tl.load(X+r*(2*N)+col).to(tl.float32)
    b = tl.load(X+r*(2*N)+N+col).to(tl.float32)
    a = tl.minimum(a,7.)
    b = tl.maximum(tl.minimum(b,7.),-7.)
    tl.store(Y+r*N+col,a*tl.sigmoid(1.702*a)*(1.+b))

def activation(x):
    n=x.shape[-1]//2
    y=x.new_empty((x.size(0),n))
    _act[(y.numel()//1024,)](x,y,n,1024)
    return y

def experts(self,x,probs,ids):
    s,h,d=x.shape
    e,k=self.num_experts,self.top_k
    flat=(ids+torch.arange(h, device=x.device)[:,None,None]*e).int().flatten()
    sort,order=torch.sort(flat,stable=True)
    offsets=torch.searchsorted(sort,torch.arange(1,h*e+1,device=x.device,dtype=torch.int32),right=False,out_int32=True)
    tokens=order//k
    inputs=x.transpose(0,1).reshape(-1,d).index_select(0,tokens)
    a=F.grouped_mm(inputs,self.W_gate_up.mT,offs=offsets)
    hidden=activation(a)
    del inputs,a
    out=F.grouped_mm(hidden,self.W_down.mT,offs=offsets)
    result=torch.zeros(h*s,d,dtype=torch.float32,device=x.device)
    result.index_add_(0,tokens,out.float()*probs.flatten()[order,None])
    return result.view(h,s,d).transpose(0,1).contiguous().to(x.dtype)

def install(m):
    m.MultiHeadMoE._experts=experts
