"""BF16 scores, stable tie-break and compact ascending ids."""
import triton
import triton.language as tl
import torch

@triton.jit
def _pack(S,Protect,Out,Count,Chosen,Width:tl.constexpr,Rows:tl.constexpr,Keep,Video):
    row=tl.program_id(0)
    i=tl.arange(0,1024)
    valid=i<Width
    raw=tl.load(S+row*Width+i,valid,0.).to(tl.float32)
    protected=tl.load(Protect+(row%Rows)*Width+i,valid,False)
    # Clamp non-finite logits into the unprotected range before ranking.
    safe=tl.minimum(tl.maximum(raw,-1.e8),1.e8)
    bits=tl.where(protected,float("inf"),safe).to(tl.bfloat16).to(tl.int16,bitcast=True).to(tl.int32)
    key=tl.where(bits<0,-32769-bits,bits)
    key=tl.where(valid,key*1024+i,-100000000)
    sorted_key=tl.sort(key,descending=True)
    cutoff=tl.max(tl.where(i==Keep-1,sorted_key,-100000000),axis=0)
    accepted=valid & ((key>=cutoff)|(row%Rows>=Video))
    tl.store(Chosen+row*Width+i,accepted,valid)
    num=tl.sum(accepted.to(tl.int32),axis=0)
    tl.store(Count+row,num)
    off=tl.cumsum(accepted.to(tl.int32),0)-1
    tl.store(Out+row*Width+off,i,accepted)

def pack(scores,keep,budget,video,return_mask=False):
    h,m,n=scores.shape
    assert n<=1024 and scores.is_contiguous()
    out=torch.empty((1,h,m,n),device=scores.device,dtype=torch.int32)
    cnt=torch.empty((1,h,m),device=scores.device,dtype=torch.int32)
    chosen=torch.empty_like(scores,dtype=torch.uint8)
    _pack[(h*m,)](scores,keep,out,cnt,chosen,n,m,budget,video,num_warps=4)
    return (cnt,out,chosen) if return_mask else (cnt,out)
