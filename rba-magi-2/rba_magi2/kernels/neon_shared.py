"""Single-node 8-GPU MAGI-2 inference. Use two alternating NVLink destinations.
The dispatch barrier retires all previous merge reads. The return barrier
retires all current route/gather reads. Each peer owns a disjoint write slice.
"""
import os
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as sym
import triton
import triton.language as tl
from .moe import activation
from .moe_gate_up_fast import gate_up_swiglu_cute_2cta, quack_available
from .neon import _bucket_and_gather
from .neon_tile import make_map, project
from torch.nn.functional import grouped_mm

@triton.jit
def _dispatch(X, Peers, rank, S:tl.constexpr):
    # [local token, target rank, 2*512] -> peer[source rank, local token, 2*512]
    i = tl.program_id(0)
    peer = i % 8
    row = i // 8
    dst = tl.load(Peers + peer).to(tl.pointer_type(tl.bfloat16))
    dst = tl.multiple_of(dst, 16)
    j = tl.arange(0,1024)
    tl.store(dst + (rank*S+row)*1024 + j, tl.load(X + i*1024 + j))

@triton.jit
def _reduce_send(X, Inv, P, Peers, rank, S:tl.constexpr):
    # Interleave destinations, keeping the two heads of each token distinct.
    block = tl.program_id(0)
    peer = (block // 2) % 8
    r = block // 16
    h = block % 2
    t = (h*8 + peer)*S + r
    j = tl.arange(0,512)
    acc = tl.full((512,),0.,tl.float32)
    for k in tl.static_range(8):
        row = tl.load(Inv+t*8+k)
        p = tl.load(P+t*8+k)
        v = tl.load(X+row*512+j).to(tl.float32)
        acc = acc + v*p
    dst = tl.load(Peers + peer).to(tl.pointer_type(tl.bfloat16))
    dst = tl.multiple_of(dst, 16)
    # Directly populate the row-major input of the owner's merge_linear.
    tl.store(dst + 8*S*1024 + ((r*8+rank)*2+h)*512+j, acc)

class Exchange:
    def __init__(self, x, s):
        # Fixed capacity across prompts. Two slots are packed at the active
        # size, so kernels never rely on the capacity as the rank stride.
        self.capacity = 12288
        self.device = x.device
        self.rank = dist.get_rank()
        self.stream = torch.cuda.Stream(device=x.device)
        self.buf = sym.empty((2,8*self.capacity,1024), device=x.device, dtype=x.dtype)
        self.mem = sym.rendezvous(self.buf, dist.group.WORLD)
        self.views = [self.mem.get_buffer(i,self.buf.shape,self.buf.dtype) for i in range(8)]
        self.ptrs = torch.tensor([v.data_ptr() for v in self.views], device=x.device,dtype=torch.int64)
        self.mem.barrier(channel=0)
        if self.rank==0:
            print("Neon NVLink direct dispatch + fused reduce/return",s,self.buf.numel()*2,flush=True)

_arena = None
def install(m,cfg):
    original = m.MoELayer.forward
    if getattr(original, '_rba_direct',False):
        return
    # One process per local rank, only one request per model at a time.
    use_alt = cfg.get("ev",False)
    if use_alt:
        from .neon_seg import bucket
    warps = cfg.get("ret",2)
    dw=cfg.get("disp",4)
    gm=cfg.get("gm",2)
    stages=cfg.get("stages",2)
    down=cfg.get("down")
    bw=cfg.get("bw",2)
    bk=cfg.get("bk",128)
    if warps not in (1,2,4,8):raise ValueError("Invalid RBA_RETURN_WARPS")

    def forward(self, x, ctx):
        global _arena
        exchange = _arena
        expert = self.moe_mlp
        s = x.size(0)
        if (torch.is_grad_enabled() or not x.is_cuda or x.dtype!=torch.bfloat16
            or m.parallel.world_size()!=8 or int(os.getenv("LOCAL_WORLD_SIZE","0"))!=8
            or not (8192<=s<=12288) or torch.cuda.is_current_stream_capturing()
            or (expert.local_heads,expert.d_head,expert.top_k,expert.num_experts)!=(2,512,8,256)
            or not dist.is_initialized() or dist.get_world_size()!=8
            or (exchange is not None and x.device!=exchange.device)
            or expert.num_heads!=expert.padded_heads or not expert.W_gate_up.is_contiguous()
            or torch.cuda.get_device_capability(x.device)!=(10,3)):
            return original(self,x,ctx)
        if exchange is None:
            exchange = _arena = Exchange(x,s)
        ex = exchange
        cur = torch.cuda.current_stream()
        x = self.pre_norm(x,ctx.sizes)
        proj = self.split_linear(x)
        assert proj.is_contiguous() and proj.shape == (s,8192)
        ex.stream.wait_stream(cur)
        with torch.cuda.stream(ex.stream):
            _dispatch[(8*s,)](proj,ex.ptrs,ex.rank,s,num_warps=dw)
            ex.mem.barrier(channel=0)
        shared = self.shared_down_proj(activation(self.shared_gate_up_proj(x)))
        cur.wait_stream(ex.stream)
        del proj
        xs = ex.buf[0,:8*s].view(8*s,2,512)
        probs,ids = expert._route(xs)
        inputs,ends,inv = bucket(xs,ids,bw,cfg.get("block",1024),cfg.get("ec",8)) if use_alt else _bucket_and_gather(xs,ids,256,8)
        use_quack = (not down) and quack_available(xs.device)
        if use_quack:
            hidden = gate_up_swiglu_cute_2cta(inputs, expert.W_gate_up, ends)
            del inputs
            out = grouped_mm(hidden, expert.W_down.mT, offs=ends)
        else:
            layout = make_map(ends,inputs.shape[0])
            hidden = project(inputs,expert.W_gate_up,ends,layout,True,256,bk,gm,8,stages)
            del inputs
            if down:
                out = project(hidden,expert.W_down,ends,layout,False,*down)
            else:
                out = grouped_mm(hidden,expert.W_down.mT,offs=ends)
        del hidden
        probs = probs.contiguous()
        ex.stream.wait_stream(cur)
        with torch.cuda.stream(ex.stream):
            _reduce_send[(16*s,)](out,inv,probs,ex.ptrs,ex.rank,s,num_warps=warps,enable_fp_fusion=False)
            ex.mem.barrier(channel=1)
        specific = activation(self.modality_gate_up_proj(x,ctx.sizes))
        shared = shared + self.modality_down_proj(specific,ctx.sizes)
        cur.wait_stream(ex.stream)
        del out
        merged = self.merge_linear(ex.buf.view(-1,1024)[8*s:16*s].view(s,8192))
        return (merged, shared) if getattr(m.HyperConnection.post, "_branch7", False) else merged + shared
    forward._rba_direct=True
    m.MoELayer.forward = forward
