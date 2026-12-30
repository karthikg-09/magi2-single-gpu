"""Merge exact BSA with a log-mass estimate over omitted video blocks."""
import triton
import triton.language as tl
import torch
from .routing import means
from .blocks import attend
from .select_fast import pack

@triton.jit
def _merge(Q,Km,Vm,Chosen,Out,LSE,Y,NewLSE,Strength,
           SQ:tl.constexpr,SH:tl.constexpr,SL:tl.constexpr,LSH:tl.constexpr,
           L:tl.constexpr,M:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    i=tl.program_id(0)
    h=tl.program_id(1)
    r=i*BM+tl.arange(0,BM)
    d=tl.arange(0,128)
    qpos=(r[:,None]*64+h)*128+d[None,:]
    q=tl.load(Q+qpos,r[:,None]<L,0.)
    lse=tl.load(LSE+h*LSH+r*SL,r<L,0.).to(tl.float32)
    sm=tl.zeros((BM,),tl.float32)
    acc=tl.zeros((BM,128),tl.float32)
    for j in range(0,tl.cdiv(N,BN)):
        col=j*BN+tl.arange(0,BN)
        z=((h//8)*N+col[:,None])*128+d[None,:]
        k=tl.load(Km+z,col[:,None]<N,0.)
        v=tl.load(Vm+z,col[:,None]<N,0.)
        sel=tl.load(Chosen+(h*M+i//(256//BM))*N+col,col<N,1)
        score=tl.dot(q,tl.trans(k))*0.08838834764831845
        w=tl.where(sel[None,:]==0,tl.exp(tl.minimum(score-lse[:,None],8.)),0.)
        sm+=tl.sum(w,axis=1)
        acc=tl.dot(w.to(tl.bfloat16),v,acc)
    orig=tl.load(Out+r[:,None]*SQ+h*SH+d[None,:],r[:,None]<L,0.).to(tl.float32)
    scale=Strength*128.
    den=1.+sm*scale
    tl.store(Y+qpos,(orig+acc*scale)/den[:,None],r[:,None]<L)
    tl.store(NewLSE+h*L+r,lse+tl.log(den),r<L)

def corrected(q,k,v,route,budget,strength):
    ROWS=q.size(1)
    M,K=route.keep.shape
    qm=means(q,256).view(8,8*M,128)
    km=means(k,128)
    vm=means(v,128)
    scores=torch.bmm(qm,km.transpose(1,2)).view(64,M,K)
    cnt,idx,chosen=pack(scores,route.keep,budget,route.video,True)
    o,lse=attend(q,k,v,cnt,idx)
    y=torch.empty_like(q)
    new=torch.empty_like(lse,memory_format=torch.contiguous_format)
    _merge[(triton.cdiv(ROWS,64),64)](q,km,vm,chosen,o,lse,y,new,strength,o.stride(1),o.stride(2),
              lse.stride(2),lse.stride(1),ROWS,M,K,64,64,num_warps=4,num_stages=3)
    return y,new
