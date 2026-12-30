"""Overlap the two expert-parallel collectives with independent shared projections."""
import torch
import torch.distributed as dist
from .moe import activation

def install(m):
    fallback=m.MoELayer.forward
    def forward(self,x,ctx):
        expert=self.moe_mlp
        ws=m.parallel.world_size()
        if ws==1 or expert.num_heads != expert.padded_heads:
            return fallback(self,x,ctx)
        s=x.size(0)
        h,d=expert.local_heads,expert.d_head
        x=self.pre_norm(x,ctx.sizes)
        send=self.split_linear(x).view(s,ws,h,d).transpose(0,1).contiguous()
        recv=torch.empty_like(send)
        work=dist.all_to_all_single(recv,send,async_op=True)
        shared=self.shared_down_proj(activation(self.shared_gate_up_proj(x)))
        work.wait()
        xs=recv.view(ws*s,h,d)
        dispatched=expert._experts(xs,*expert._route(xs)).view(ws,s,h,d)
        back=torch.empty_like(dispatched)
        work=dist.all_to_all_single(back,dispatched,async_op=True)
        specific=activation(self.modality_gate_up_proj(x,ctx.sizes))
        shared=shared+self.modality_down_proj(specific,ctx.sizes)
        work.wait()
        return self.merge_linear(back.transpose(0,1).reshape(s,-1))+shared
    m.MoELayer.forward=forward
