import torch
import triton
import triton.language as tl
from .layout import protected

@triton.jit
def _mean(X,Y,L:tl.constexpr,H:tl.constexpr,S:tl.constexpr,B:tl.constexpr):
    i,h=tl.program_id(0),tl.program_id(1)
    r=i*B+tl.arange(0,B)
    c=tl.arange(0,128)
    a=tl.load(X+r[:,None]*S+h*128+c[None,:],r[:,None]<L,0.).to(tl.float32)
    tl.store(Y+(h*tl.cdiv(L,B)+i)*128+c,tl.sum(a,axis=0)/tl.minimum(B,L-i*B))

def means(x,b):
    _,n,h,d=x.shape
    y=x.new_empty(h,(n+b-1)//b,d)
    _mean[(y.shape[1],h)](x,y,n,h,x.stride(1),b,num_warps=8)
    return y

class Route:
    def __init__(self,rank,device,nq,nk):
        M,K=(nq+255)//256,(nk+127)//128
        rows=protected(rank,nq,K)
        self.max_keep=max(len(x) for x in rows if len(x)<K)
        self.video=sum(len(x)<K for x in rows)
        keep=torch.zeros(M,K,dtype=torch.bool)
        for i,b in enumerate(rows): keep[i,b]=True
        self.keep=keep.to(device)
