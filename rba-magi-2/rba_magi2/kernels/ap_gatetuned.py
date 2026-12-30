"""Inference-only MAGI-2 BF16 gated expert projection on SM103.

Tuned for 94,032 synthetic input rows on SM103 and checked at kernel scope.
Only MultiHeadMoE._experts is replaced. The original weight tensor is read
directly by TMA. No copies, cache entries or model buffers are added.
"""
import torch
from torch.nn.functional import grouped_mm
from .neon import _bucket_and_gather
from .fast import _combine
from .ap_direct import gated


def install(m):
    orig=m.MultiHeadMoE._experts
    def experts(self,x,probs,ids):
        s,h,d=x.shape
        w=self.W_gate_up
        if (torch.is_grad_enabled() or not x.is_cuda or x.dtype!=torch.bfloat16
            or s==0 or h!=2 or d!=512 or s*h*8>=2**31 or self.num_experts!=256 or self.top_k!=8
            or w.shape!=(512,4096,512) or w.dtype!=torch.bfloat16 or not w.is_contiguous()
            or torch.cuda.get_device_capability(x.device)!=(10,3)
            or torch.cuda.is_current_stream_capturing()):
            return orig(self,x,probs,ids)
        inputs,ends,inv=_bucket_and_gather(x,ids,256,8)
        hidden=gated(inputs,w,ends,128,256,128,2,8,2,True)
        del inputs
        out=grouped_mm(hidden,self.W_down.mT,offs=ends)
        del hidden
        y=torch.empty_like(x,memory_format=torch.contiguous_format)
        _combine[(s*h,)](out,inv,probs.contiguous(),y,s,8,h,d,enable_fp_fusion=False)
        return y
    m.MultiHeadMoE._experts=experts
