"""SM103 route, expanded weight components in one FP32-output BF16 GEMM."""
import torch
import triton
import triton.language as tl

@triton.jit
def _select(S,Bias,V,I,N:tl.constexpr,Scale:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,256)
    p=tl.sigmoid(tl.load(S+i*256+j))
    logits=p+tl.load(Bias+(i//N)*256+j)
    acc=tl.full((),0.,tl.float32)
    vs=()
    for k in tl.static_range(8):
        best=tl.max(logits,axis=0)
        idx=tl.max(tl.where(logits==best,j,-1),axis=0)
        flag=j==idx
        w=tl.max(tl.where(flag,p,0.),axis=0)
        acc+=w
        vs+=(w,)
        tl.store(I+i*8+k,idx)
        logits=tl.where(flag,-float("inf"),logits)
    for k in tl.static_range(8):
        tl.store(V+i*8+k,(vs[k]/tl.maximum(acc,1e-12))*Scale)

def components(a):
    b=a.bfloat16()
    left=a-b.float()
    c=left.bfloat16()
    d=(left-c.float()).bfloat16()
    return torch.cat((b,c,d),-1)

def expanded(x,gate):
    xx=x.permute(1,0,2)
    xx=torch.cat((xx,xx,xx),-1)
    return torch.bmm(xx,gate.mT,out_dtype=torch.float32)

def install(m,expand=True):
    def route(self,x):
        s,h,d=x.shape
        e=self.num_experts
        rows=slice(self.head_start*e,(self.head_start+h)*e)
        gate=self.router.weight[rows].view(h,e,d)
        bias=self.router.expert_bias[rows].view(h,e)
        if expand:
            if not hasattr(self,'_rba_gate'):
                self._rba_gate=components(gate)
            scores=expanded(x,self._rba_gate)
        else:
            scores=torch.einsum("shd,hed->hse",x.float(),gate)
        probs=scores.new_empty(h,s,8)
        ids=torch.empty((h,s,8),dtype=torch.int32,device=x.device)
        _select[(h*s,)](scores,bias,probs,ids,s,self.route_scale,num_warps=1)
        return probs,ids
    m.MultiHeadMoE._route=route
