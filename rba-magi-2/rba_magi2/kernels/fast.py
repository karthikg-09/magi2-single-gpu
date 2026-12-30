"""BF16 grouped experts with fused FP32 top-8 combination in rank-local order."""
import torch
import triton
import triton.language as tl
from torch.nn.functional import grouped_mm
from .moe import activation

@triton.jit
def _combine(X,Inv,P,Y,S,K:tl.constexpr,H:tl.constexpr,D:tl.constexpr):
    t = tl.program_id(0)
    j = tl.arange(0,D)
    acc = tl.full((D,),0.,tl.float32)
    for k in tl.static_range(K):
        row = tl.load(Inv+t*K+k)
        p = tl.load(P+t*K+k)
        x = tl.load(X+row*D+j).to(tl.float32)
        acc = acc + x*p
    tl.store(Y+((t%S)*H+t//S)*D+j,acc)

def experts(self,x,probs,ids):
    s,h,d=x.shape
    k,e=self.top_k,self.num_experts
    flat=(ids+torch.arange(h,device=x.device)[:,None,None]*e).int().flatten()
    vals,order=torch.sort(flat,stable=True)
    offsets=torch.searchsorted(vals,torch.arange(1,h*e+1,device=x.device,dtype=torch.int32),out_int32=True)
    inv=torch.empty_like(flat)
    inv.scatter_(0,order,torch.arange(flat.numel(),device=x.device,dtype=torch.int32))
    inputs=x.transpose(0,1).reshape(-1,d).index_select(0,order//k)
    gate=grouped_mm(inputs,self.W_gate_up.mT,offs=offsets)
    hidden=activation(gate)
    del inputs,gate
    out=grouped_mm(hidden,self.W_down.mT,offs=offsets)
    y=torch.empty_like(x,memory_format=torch.contiguous_format)
    _combine[(s*h,)](out,inv,probs.contiguous(),y,s,k,h,d,enable_fp_fusion=False)
    return y

def install(m):
    m.MultiHeadMoE._experts=experts
    def forward(self,x,ctx):
        x=self.pre_norm(x,ctx.sizes)
        routed=self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared=self.shared_down_proj(activation(self.shared_gate_up_proj(x)))
        specific=activation(self.modality_gate_up_proj(x,ctx.sizes))
        return routed+(shared+self.modality_down_proj(specific,ctx.sizes))
    m.MoELayer.forward=forward
    def dense(self,x,ctx):
        x=self.pre_norm(x,ctx.sizes)
        return self.down_proj(activation(self.gate_up_proj(x,ctx.sizes)),ctx.sizes)
    m.MLP.forward=dense
