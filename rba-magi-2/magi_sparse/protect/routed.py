"""SM103 offline route. SP local Q x 8 KV heads, global K/V. GQA always stays 8:1."""
import torch, triton
import triton.language as tl
from .se.lib.partition.covariance import cov_aligned_kmeans
from .stable_cov import fixed_cov as compute_cov_metric
from .se.lib.selection.prototypes import query_prototypes
from .se.lib.selection.scoring import fp8_row_quant
from .se.lib.core.layout import permute_rows
from magi_sparse.blocks import attend
from flash_attn.cute.interface import flash_attn_func
from rba_magi2.kernels.attnopt import _finish
from .runtime_kkt import choose
import math

@triton.jit
def _moments(K,V,KM,VM,VAR,N:tl.constexpr):
    b=tl.program_id(0)
    h=tl.program_id(1)
    d=tl.arange(0,128)
    z=(h*N+b)*128+d
    a=tl.zeros((128,),tl.float32)
    a2=tl.zeros((128,),tl.float32)
    u=tl.zeros((128,),tl.float32)
    for j in tl.static_range(4):
        i=b*128+j*32+tl.arange(0,32)
        p=(i[:,None]*8+h)*128+d[None,:]
        x=tl.load(K+p).to(tl.float32)
        y=tl.load(V+p).to(tl.float32)
        a+=tl.sum(x,0)
        a2+=tl.sum(x*x,0)
        u+=tl.sum(y,0)
    tl.store(KM+z,a/128.)
    tl.store(VM+z,u/128.)
    tl.store(VAR+z,tl.maximum(0.,a2/128.-(a/128.)*(a/128.)))

@triton.jit
def _merge(Q,KM,VM,Chosen,Corr,Out,LSE,Y,Sink,Gate,Perm,
           SQ:tl.constexpr,SH:tl.constexpr,SL:tl.constexpr,LSH:tl.constexpr,
           L:tl.constexpr,M:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,TN:tl.constexpr):
    i=tl.program_id(0)
    h=tl.program_id(1)
    r=i*BM+tl.arange(0,BM)
    d=tl.arange(0,128)
    q=tl.load(Q+(r[:,None]*64+h)*128+d[None,:])
    lse=tl.load(LSE+h*LSH+r*SL).to(tl.float32)
    sm=tl.zeros((BM,),tl.float32)
    acc=tl.zeros((BM,128),tl.float32)
    for j in range(0,tl.cdiv(N,BN)):
        col=j*BN+tl.arange(0,BN)
        z=((h//8)*N+col[:,None])*128+d[None,:]
        k=tl.load(KM+z,col[:,None]<N,0.)
        v=tl.load(VM+z,col[:,None]<N,0.)
        off=(h*M+i//(256//BM))*N+col
        sel=tl.load(Chosen+off,col<N,1)
        score=tl.dot(q,tl.trans(k))*0.08838834764831845
        if TN:
            shift=tl.load(Corr+off,col<N,0.).to(tl.float32)
            score+=shift[None,:]
        w=tl.where(sel[None,:]==0,tl.exp(tl.minimum(score-lse[:,None],12.)),0.)
        sm+=tl.sum(w,axis=1)
        acc=tl.dot(w.to(tl.bfloat16),v,acc)
    orig=tl.load(Out+r[:,None]*SQ+h*SH+d[None,:]).to(tl.float32)
    den=1.+sm*128.
    perm=tl.load(Perm+h*M*256+r)
    sink=tl.load(Sink+h)
    gate=tl.sigmoid(tl.load(Gate+perm*64+h,perm>=0,0.).to(tl.float32))
    factor=tl.sigmoid(lse+tl.log(den)-sink)
    val=((orig+acc*128.)/den[:,None]*factor[:,None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+(perm[:,None]*64+h)*128+d[None,:],val*gate[:,None],perm[:,None]>=0)

def fp8_scores(q,k):
    # Shapes [8,P,128], [8,K,128]. Quantize scoring inputs only.
    h,m,c=q.shape
    n=k.shape[1]
    k=torch.nn.functional.pad(k,(0,0,0,-n%16))
    qf,qs=fp8_row_quant(q)
    kf,ks=fp8_row_quant(k)
    one=q.new_ones((),dtype=torch.float32)
    raw=torch.stack([torch._scaled_mm(qf[i],kf[i].t(),scale_a=one,scale_b=one,out_dtype=torch.float32) for i in range(h)])
    return raw[:,:,:n]*(qs.unsqueeze(-1)*ks[:,:n].unsqueeze(-2))*(128**-.5)

class Predictor:
    def __init__(self):
        self.state={}
    def prepare(self,q,kv,vq,vk,step,layer,cluster,*,reuse=True):
        nv=vk//128
        m=math.ceil(vq/256)
        qv=q[None,:vq]
        k,v=kv[None].split((8,8),2)
        if cluster:
            prev=self.state.get(layer,None) if reuse else None
            age=step-prev[0] if prev else -1
            warm=age==1
            if warm:
                mq,mk=prev[3:5]
            else:
                mq=compute_cov_metric(k[:,:vk],stride=16).repeat_interleave(8,0)
                mk=compute_cov_metric(qv,stride=8).reshape(8,8,128,128).mean(1)
            sq,cq=cov_aligned_kmeans(qv,max(4,m),1 if warm else 3,prev[1] if warm else None,M=mq,block=256,pin_first=0,init_stride=8,tour=False)
            sk,ck=cov_aligned_kmeans(k[:,:nv*128],min(160,max(48,nv//6)),1 if warm else 3,prev[2] if warm else None,M=mk,block=128,pin_first=0,init_stride=24,tour=False)
            if reuse:self.state[layer]=(step,cq,ck,mq,mk)
            perm=sq.perm
            suffix=torch.arange(nv*128,len(kv),device=q.device,dtype=torch.int32)
            kp=torch.cat((sk.perm,suffix[None,None].expand(1,8,-1)),2)
            k,v=permute_rows(k,kp),permute_rows(v,kp)
        else:
            perm=torch.arange(vq,device=q.device,dtype=torch.int32)[None,None].expand(1,64,-1)
            k,v=k.contiguous(),v.contiguous()
        perm=torch.nn.functional.pad(perm,(0,m*256-vq),value=-1)
        valid=torch.arange(m*256,device=q.device)<vq
        qp,mu,ex,lo,hi,_=query_prototypes(qv,perm,valid,1.,subq_mode='pc')
        km=k.new_empty(8,nv,128)
        vm=torch.empty_like(km)
        var=torch.empty_like(km)
        _moments[(nv,8)](k,v,km,vm,var,nv)
        return (qp,k,v,km,vm,var,mu,ex,lo,hi,perm)

def route(p,d,fp8=False,tn=False,group=False,mode="cal"):
    qp,k,v,km,vm,var,mu,ex,lo,hi,perm=p
    m=qp.size(1)//256
    n=km.size(1)
    # Two 128-row PC pairs for a 256-row Blackwell query tile.
    a=torch.stack((lo,hi),-2).reshape(8,8*m*4,128)
    s=(fp8_scores(a,km) if fp8 else torch.bmm(a,km.transpose(1,2)).float()*(128**-.5)).reshape(64,m,4,n)
    s=s-torch.logsumexp(s,dim=3,keepdim=True)
    x=torch.logsumexp(s,dim=2)-math.log(4.)
    if group:x=x.view(8,8,m,n).mean(1).repeat_interleave(8,dim=0)
    vf=vm.float()
    bias=.75*(vf-vf.mean(1,keepdim=True)).norm(dim=-1).clamp_min(1e-6).log()
    bias=bias-bias.mean(1,keepdim=True)+vf.square().sum(2).mean(1,keepdim=True).clamp_min(1e-8).log()*.5
    if mode=='spread':
        # Compare across heads on probabilities normalized to the same mass.
        bias=.20*bias
        sigma=torch.bmm(ex.view(8,8*m,2,128).mean(2).bfloat16(),var.transpose(1,2))
        x=x+(sigma.float().view(64,m,n)*(.5/128)).clamp(0,3)
        x=x-torch.logsumexp(x,dim=-1,keepdim=True)
    elif mode=='prob':
        bias=.2*(bias-bias.mean(1,keepdim=True))
    cnt,idx,mask=choose(x.contiguous(),bias.contiguous(),math.ceil(k.size(1)/128),d)
    if tn:
        js=torch.bmm(ex.view(8,8*m,2,128).mean(2).bfloat16(),var.transpose(1,2))
        # For an entirely omitted 128-key block p(unselected)=1. The
        # truncated-normal log-CDF term vanishes. Partial blocks use gather.
        corr=(js*(.5*1.5**2/128)).clamp_(0,3.).contiguous()
    else:corr=mask
    return cnt,idx,mask,corr

def full(q,kv,g,sinks,perm,valid):
    o,l=flash_attn_func(q[None],*kv[None].split((8,8),2),return_lse=True,pack_gqa=True)
    y=q.new_empty(len(q),8192)
    _finish[(len(q),8)](o,l.contiguous(),sinks,g,perm,y,len(q),valid,o.stride(2),o.stride(1))
    return y

def apply(p,packed,q,kv,g,sinks,perm,vq,valid,tn):
    qp,k,v,km,vm,var,mu,ex,lo,hi,pp=p
    cnt,idx,mask,corr=packed
    o,l=attend(qp,k,v,cnt,idx)
    m=qp.size(1)//256
    y=q.new_empty(len(q),8192)
    _merge[(m*4,64)](qp,km,vm,mask,corr,o,l,y,sinks,g,pp,o.stride(1),o.stride(2),l.stride(2),l.stride(1),len(q),m,km.size(1),64,64,tn,num_warps=4,num_stages=3)
    if vq<len(q):
        y[vq:]=full(q[vq:],kv,g[vq:],sinks,perm[vq:]-vq,valid-vq)
    return y
