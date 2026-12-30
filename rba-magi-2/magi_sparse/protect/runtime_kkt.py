"""GPU radix order statistic with exact tie accounting, no host data-dependent work."""
import torch,triton
import triton.language as tl

@triton.jit(do_not_specialize=["LO","HI"])
def _bound(X,Bias,Code,NB:tl.constexpr,WIDTH:tl.constexpr,M:tl.constexpr,LO,HI,NT:tl.constexpr):
    r=tl.program_id(0)
    c=tl.arange(0,WIDTH)
    valid=c<NB
    x=tl.load(X+r*NB+c,valid,-1000.).to(tl.float32)
    bias=tl.load(Bias+(r//(8*M))*NB+c,valid,0.)
    # Fixed point 1/256 of a nat, excludes the two bound codes.
    val=tl.minimum(65534,tl.maximum(1,tl.floor((x+bias+200.)*256).to(tl.int32)))
    code=tl.where(valid,val,0)
    key=code*4096+c
    order=tl.sort(key,descending=True)
    floor=tl.max(tl.where(c==LO-1,order,0))
    ceil=tl.max(tl.where(c==HI-1,order,0))
    bounded=tl.where(key>=floor,65535,tl.where(key>=ceil,code,0))
    tl.store(Code+r*NB+c,bounded,valid)

@triton.jit
def _hist(X,T,H,N,LOW:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    p=r*B+tl.arange(0,B)
    code=tl.load(X+p,p<N,0).to(tl.int32)
    if LOW:
        high=tl.load(T)
        v=tl.where((p<N)&((code>>8)==high),code&255,256)
    else:
        v=tl.where(p<N,code>>8,256)
    f=tl.histogram(v,512)
    i=tl.arange(0,512)
    tl.store(H+r*256+i,f,i<256)

@triton.jit(do_not_specialize=["TARGET"])
def _decide(H,T,TARGET,LOW:tl.constexpr):
    idx=tl.arange(0,256)
    v=tl.load(H+idx)
    order=tl.cumsum(v,0,reverse=True)
    wanted=tl.load(T+1) if LOW else TARGET
    chosen=tl.max(tl.where(order>=wanted,idx,0))
    before=tl.sum(tl.where(idx>chosen,v,0))
    if LOW:
        chosen+=tl.load(T)*256
    tl.store(T,chosen)
    tl.store(T+1,wanted-before)

@triton.jit
def _pack(Code,T,Scan,Cnt,Idx,Mask,K:tl.constexpr,NK:tl.constexpr,W:tl.constexpr):
    r=tl.program_id(0)
    t=tl.load(T)
    left=tl.load(T+1)
    prev=tl.load(Scan+r-1,r>0,0)
    c=tl.arange(0,W)
    x=tl.load(Code+r*K+c,c<K,0).to(tl.int32)
    yes=(x>t)|((x==t)&((prev+tl.cumsum((x==t).to(tl.int32),0))<=left))
    yes=tl.where(c>=K,c<NK,yes)
    pos=tl.cumsum(yes.to(tl.int32),0)
    tl.store(Idx+r*NK+pos-1,c,yes)
    tl.store(Cnt+r,tl.sum(yes.to(tl.int32),0))
    tl.store(Mask+r*K+c,yes,c<K)

def choose(x,bias,nk,d,*,variable=True):
    h,m,k=x.shape
    width=triton.next_power_of_2(nk)
    assert h==64 and k<=nk<=2048 and x.is_contiguous()
    target=max(2,round(nk*d)-(nk-k))
    # The 0.15 floor can't be met by an 8 or 12 percent mean.
    lo=max(1,min(round(.15*k),int(.70*target)))
    hi=min(k,max(target+2,round(target*2.2)))
    n=h*m*k
    code=torch.empty_like(x,dtype=torch.int32)
    _bound[(h*m,)](x,bias,code,k,width,m,lo,hi,n,num_warps=4)
    t=torch.empty(2,dtype=torch.int32,device=x.device)
    hist=torch.empty((triton.cdiv(n,4096),256),device=x.device,dtype=torch.int32)
    for low in (False,True):
        _hist[(hist.size(0),)](code,t,hist,n,low,4096,num_warps=4)
        _decide[(1,)](hist.sum(0,dtype=torch.int32),t,target*h*m,low)
    scan=(code.view(-1,k)==t[0]).sum(-1,dtype=torch.int32).cumsum(0,dtype=torch.int32)
    cnt=torch.empty((1,h,m),device=x.device,dtype=torch.int32)
    idx=torch.empty((1,h,m,nk),device=x.device,dtype=torch.int32)
    mask=torch.empty_like(code,dtype=torch.uint8)
    _pack[(h*m,)](code,t,scan,cnt,idx,mask,k,nk,width)
    return cnt,idx,mask
