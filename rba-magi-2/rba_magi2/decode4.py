"""Exact 102-frame T2V decoder trial. Ranks 0-3 split the native 7-frame windows, 4 decodes audio."""
from pathlib import Path
from types import SimpleNamespace
import time,torch,os,json,statistics
import torch.distributed as dist
from inference.infra.parallel import init_distributed
from inference.pipeline.pipeline import Magi2Pipeline
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.ear_vae import AudioVAE
# The local FA2 overlay is BF16-only; EAR casts Q/K/V to FP16.
# Use PyTorch SDPA for EAR only in both arms. The shared install is unmodified.
from inference.model import ear_vae
def audio_attention(q,k,v):
    out=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
    return out.transpose(1,2).contiguous()
@torch.no_grad()
def make_decoder(dev):
    """Build collectively on all ranks. Every rank receives the same denoised latents."""
    ear_vae.flash_attn_func=audio_attention
    assert dist.get_world_size()>=5
    r=dist.get_rank()
    group=dist.new_group([0,1,2,3,4])
    root=Path(os.environ['MAGI2_CKPT_ROOT'])
    net=Magi2Pipeline.__new__(Magi2Pipeline)
    net.device=dev
    net.ec=SimpleNamespace(video_decoder='turbo')
    if r<4:
        turbo=net.turbo_vae=get_turbo_vaed(root/'turbo_vae',dev,torch.bfloat16)
        assert (turbo.first_chunk_size,turbo.step_size,turbo.temporal_compression_ratio)==(7,7,4)
    if r in (0,4):
        net.audio_vae=AudioVAE(root/'ear_vae',root/'base/audio_latent_stats.safetensors',dev)
    def parallel(v,a):
        if r>=5:return None
        assert v.shape==(48,26,45,80) and a.shape==(176,64)
        vc=torch.empty((28,720,1280,3),device=dev,dtype=torch.uint8)
        if r<4:
            z=v[None].to(torch.bfloat16)
            mean,inv=[x.to(dev).view(1,48,1,1,1) for x in turbo.scale]
            z=(z/inv+mean).to(z.dtype)
            z=torch.cat((z,z[:,:,-1:].expand(-1,-1,2,-1,-1)),2)
            lo=max(0,7*r-1)
            hi=min(28,7*r+8)
            win=turbo.decoder(z[:,:,lo:hi],is_first_chunk=(r==0))[0]
            offset=0 if r==0 else 4
            count=(25,28,28,20)[r]
            win=win[:,offset:offset+count]
            pix=win.float().mul(0.5).add(0.5).clamp(0,1).mul(255)
            vc[:count].copy_(pix.permute(1,2,3,0))
            if count<28:vc[count:].zero_()
        else:
            vc.zero_()
        sound=net.audio_vae.decode(a).float().contiguous() if r==4 else torch.empty((2,176*1024),device=dev)
        items=[torch.empty_like(vc) for _ in range(5)] if r==0 else None
        dist.gather(vc,items,dst=0,group=group)
        dist.broadcast(sound,src=4,group=group)
        if r==0:
            frames=torch.cat((items[0][:25],items[1],items[2],items[3][:20],items[3][19:20])).cpu().numpy()
            return frames,sound.T.cpu().numpy()
    return torch.no_grad()(parallel)
