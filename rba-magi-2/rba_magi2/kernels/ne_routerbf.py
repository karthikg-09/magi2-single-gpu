"""Keep reference routing, activation and reduction. Change only bucketing + gather."""
from . import router
from . import neon
from .fast import _combine
from .moe import activation
import torch
from torch.nn.functional import grouped_mm

def experts(self,x,probs,ids):
    s,h,d=x.shape
    e,k=self.num_experts,self.top_k
    inputs,offsets,inv=neon._bucket_and_gather(x,ids,e,k)
    gate=grouped_mm(inputs,self.W_gate_up.mT,offs=offsets)
    del inputs
    hidden=activation(gate)
    del gate
    out=grouped_mm(hidden,self.W_down.mT,offs=offsets)
    del hidden
    y=torch.empty_like(x,memory_format=torch.contiguous_format)
    _combine[(s*h,)](out,inv,probs.contiguous(),y,s,k,h,d,enable_fp_fusion=False)
    return y

def install(m):
    router.install(m)
    m.MultiHeadMoE._experts=experts
