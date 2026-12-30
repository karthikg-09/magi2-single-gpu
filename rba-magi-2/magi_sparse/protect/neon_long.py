"""Opt-in, single-inflight long PE path on 8 local SM103 ranks. No public patches."""
import os
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sym
from torch.nn.functional import grouped_mm
from rba_magi2.kernels import neon_shared as core, neon_seg, neon_tile
from rba_magi2.kernels.moe_gate_up_fast import quack_available
from rba_magi2.kernels.moe_tma_v2 import bucket_aidx, gate_up_tma_gather

def bounds(valid):
    if not 0 < valid <= (32768 - 1) * 8:
        raise ValueError(valid)
    rows=(valid+7)//8
    tokens=rows*8
    slots=tokens*16
    assert slots*512<2**31 and slots*2048<2**63
    assert (tokens*8+1023)//1024<=2048
    assert 0<=tokens-valid<=7 and slots%128==0
    return valid,rows

class LongBuffer:
    def __init__(self,x,s):
        self.device=x.device
        self.rank=dist.get_rank()
        self.stream=torch.cuda.Stream(device=x.device)
        self.buf=sym.empty((2,8*s,1024),device=x.device,dtype=x.dtype)
        self.mem=sym.rendezvous(self.buf,dist.group.WORLD)
        self.views=[self.mem.get_buffer(i,self.buf.shape,self.buf.dtype) for i in range(8)]
        self.ptrs=torch.tensor([v.data_ptr() for v in self.views],device=x.device,dtype=torch.int64)
        self.mem.barrier(channel=0)
        assert self.buf.numel()==16*s*1024
        self.s=s

class OptIn:
    def __init__(self,m,model,valid):
        self.fallback=m.MoELayer.forward
        assert m._rba_variant=='stack9' and self.fallback.__module__==core.__name__
        self.valid,self.rows=bounds(valid)
        self.buffer=None
        self.n=0
        self.probe=None
        self.m=m
        self.device=torch.cuda.current_device()
        layers=[layer.moe_mlp for layer in model.modules() if isinstance(layer,m.MoELayer)]
        ok=(len(layers)==36 and dist.get_world_size()==8 and m.parallel.world_size()==8
            and int(os.getenv('LOCAL_WORLD_SIZE','0'))==8 and torch.cuda.get_device_capability()==(10,3)
            and all((u.local_heads,u.d_head,u.top_k,u.num_experts,u.num_heads,u.padded_heads)==(2,512,8,256,16,16)
             and u.W_gate_up.shape==(512,4096,512) and u.W_down.shape==(512,512,2048)
             and all(w.is_contiguous() and w.device.index==self.device and w.dtype==torch.bfloat16 for w in (u.W_gate_up,u.W_down))
             for u in layers))
        flags=[None]*dist.get_world_size()
        dist.all_gather_object(flags,(ok,self.valid,self.rows))
        self.ready=ok and all(f==flags[0] for f in flags)
        def candidate(layer,x,ctx):
            if (not self.ready or x.size(0)!=self.rows or ctx.valid!=self.valid or
                torch.is_grad_enabled() or not x.is_cuda or x.device.index!=self.device or
                x.dtype!=torch.bfloat16 or torch.cuda.is_current_stream_capturing()):
                return self.fallback(layer,x,ctx)
            if not hasattr(ctx,'_neon_long_ready'):
                good=(tuple(x.shape)==(self.rows,6144) and sum(ctx.sizes)==self.rows and
                      len(ctx.sizes)==3 and min(ctx.sizes)>=0 and ctx.perm.numel()==self.rows)
                t=torch.tensor(int(good),device=x.device)
                dist.all_reduce(t)
                ctx._neon_long_ready=t.item()==8
            if not ctx._neon_long_ready:return self.fallback(layer,x,ctx)
            return self.run(layer,x,ctx)
        self.candidate=candidate
    def run(self,layer,x,ctx):
        s=self.rows
        if self.buffer is None:self.buffer=LongBuffer(x,s)
        ex=self.buffer
        assert ex.s==s and ex.device==x.device
        e=layer.moe_mlp
        cur=torch.cuda.current_stream()
        x=layer.pre_norm(x,ctx.sizes)
        proj=layer.split_linear(x)
        assert proj.shape==(s,8192) and proj.is_contiguous() and proj.dtype==torch.bfloat16
        ex.stream.wait_stream(cur)
        with torch.cuda.stream(ex.stream):
            core._dispatch[(8*s,)](proj,ex.ptrs,ex.rank,s,num_warps=2)
            ex.mem.barrier(channel=0)
        shared=layer.shared_down_proj(core.activation(layer.shared_gate_up_proj(x)))
        cur.wait_stream(ex.stream)
        del proj
        xs=ex.buf[0].view(8*s,2,512)
        if self.probe:self.probe('recv',xs)
        probs,ids=e._route(xs)
        if self.probe is None and quack_available(xs.device):
            ends,cu,inv,a_idx=bucket_aidx(ids,1024,8)
            hidden=gate_up_tma_gather(xs,e.W_gate_up,cu,a_idx,swizzle=8)
        else:
            inputs,ends,inv=neon_seg.bucket(xs,ids,2,1024,8)
            layout=neon_tile.make_map(ends,inputs.size(0))
            if self.probe:self.probe('bucket',xs,ids,inputs,ends,inv,layout)
            hidden=neon_tile.project(inputs,e.W_gate_up,ends,layout,True,256,128,2,8,2)
            del inputs
        out=grouped_mm(hidden,e.W_down.mT,offs=ends)
        del hidden
        probs=probs.contiguous()
        assert inv.shape==probs.shape==(2,8*s,8) and out.shape==(128*s,512)
        assert inv.is_contiguous() and out.is_contiguous() and probs.dtype==torch.float32
        ex.stream.wait_stream(cur)
        with torch.cuda.stream(ex.stream):
            core._reduce_send[(16*s,)](out,inv,probs,ex.ptrs,ex.rank,s,num_warps=1,enable_fp_fusion=False)
            ex.mem.barrier(channel=1)
        specific=core.activation(layer.modality_gate_up_proj(x,ctx.sizes))
        shared=shared+layer.modality_down_proj(specific,ctx.sizes)
        cur.wait_stream(ex.stream)
        del out
        merged=ex.buf[1].view(s,8192)
        if self.probe:self.probe('back',merged)
        self.n+=1
        out_merged=layer.merge_linear(merged)
        return (out_merged,shared) if getattr(self.m.HyperConnection.post,'_branch7',False) else out_merged+shared
