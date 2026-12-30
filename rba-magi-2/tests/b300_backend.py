"""CPU smoke test for the unified B300 entry, without weights or GPU execution."""
import torch
from magi_cache.dit import Plan, Residual
from magi_cache.sharded_hybrid import HybridPlan, LambdaVideoResidual, ShardedPackedKV
from magi_sparse.protect import SKIP
import inference.backends as b
from inference.model import magi2 as m
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch
from inference.common.magi2_config import DataProxyConfig
from magi_cache.dit import PackedKV
from magi_sparse.protect import overlay as ov
from magi_sparse import protect
from torch import nn

def residual_test():
    assert b.B300_AGY_HYBRID_KWARGS["video_coeff"] == 0.80
    assert b.B300_AGY_HYBRID_KWARGS["max_ratio"] == 2.0
    assert b.B300_AGY_HYBRID_KWARGS["feedback"] == 0.70
    assert b.B300_AGY_HYBRID_PRESETS["agy_hybrid_v070"]["video_coeff"] == 0.70
    for n in (0, 32):
        r = LambdaVideoResidual(HybridPlan(SKIP), 16)
        for i in range(16):
            x = torch.ones(n, 3, dtype=torch.bfloat16)
            if r.begin(x):
                assert torch.isfinite(r.predict(x)).all()
            elif i < 14:
                r.update(x, x + i)
        assert r.hits == list(SKIP)
        r.close()
    print("LambdaVideoResidual (AGY-Hybrid-ShardedKV default v080) verified")
    try:
        import cache_dit  # noqa: F401
        has_cache_dit = True
    except ImportError:
        has_cache_dit = False
    if has_cache_dit:
        for n in (0, 32):
            r = Residual(Plan(SKIP, gain=.65, feedback=.7), 16)
            for i in range(16):
                x = torch.ones(n, 3, dtype=torch.bfloat16)
                if r.begin(x):
                    assert torch.isfinite(r.predict(x)).all()
                elif i < 14:
                    r.update(x, x + i)
            assert list(r.manager.get_cached_steps()) == list(SKIP)
            r.close()
        print("Legacy Cache-DiT verified")


def waterfill_test():
    from rba_magi2.kernels.attn_fa4_rebalance_v4 import compute_waterfill_plan
    from rba_magi2.kernels.attn_fa4_rebalance_v5 import compute_waterfill_from_rates

    fa_ms = [520.0, 480.0, 515.0, 475.0, 505.0, 485.0, 495.0, 470.0]
    rows = 28520
    plan4 = compute_waterfill_plan(fa_ms, rows)
    assert plan4
    donors = {d for d, _, _ in plan4}
    receivers = {r for _, r, _ in plan4}
    assert donors.isdisjoint(receivers)
    assert all(amt % 32 == 0 and amt > 0 for _, _, amt in plan4)
    rates = [rows / t for t in fa_ms]
    plan5 = compute_waterfill_from_rates(rates, rows, beta=0.85)
    assert plan5
    assert {d for d, _, _ in plan5}.isdisjoint({r for _, r, _ in plan5})
    print("AGY v4/v5 FA4 water-filling planner verified")


class FakeWork:
    def wait(self):
        return None


def fake_all_gather(dst, src, async_op=False):
    reps = dst.shape[0] // src.shape[0]
    for i in range(reps):
        dst[i * src.shape[0] : (i + 1) * src.shape[0]].copy_(src)
    return FakeWork() if async_op else None


class Attention(nn.Module):
    num_heads_q, num_heads_kv, head_dim, sinks = 64, 8, 128, None
    def forward(self,x,rope,ctx):
        return x
    def pre_norm(self,x,sizes):
        return x
    def linear_proj(self,x,sizes):
        return x

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention=Attention()
    def forward(self,x,rope,ctx):
        return self.attention(x,rope,ctx)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Module()
        self.block.layers=nn.ModuleList([Block() for _ in range(40)])
    def forward(self,x,rope,ctx):
        for layer in self.block.layers:
            x=layer(x,rope,ctx)
        return x

def project(self,attn,x,rope,ctx):
    size=self.active_total if self._reuse else self.total
    return x,x.new_zeros((size,1)),None

def trajectory(model,seq,**kw):
    start,end=m.parallel.row_range(seq.total)
    ctx=m.ForwardContext(seq.modality[start:end],seq.valid)
    x=torch.ones(end-start,1,dtype=torch.bfloat16)
    rope=torch.ones(end-start,96)
    for _ in range(kw['steps']):
        y=model(x,rope,ctx)
        assert y.shape==x.shape and torch.equal(x,y)
    return seq.grid,seq.A

@contextmanager
def no_moe(owner, seq, prealloc_buffer=False):
    yield None

def backend_test():
    # Exercise the entry, real Sequence, AGY-Hybrid-ShardedKV (F0B0) and layer bindings.
    # The toy model has no trained weights. GPU math and collectives are stubbed.
    engine=object.__new__(b.B300AcceleratedPipeline)
    engine.ec=NS(vae_stride=(4,16,16),z_dim=48,num_inference_steps=16,
                 shift=7.,audio_shift=3.,data_proxy_config=DataProxyConfig())
    engine.device=torch.device('cpu')
    engine.model=Model().eval()
    engine._b300_opts=b.BackendOptions()
    engine._decode_video=lambda x,t:x
    engine._decode_audio=lambda x:x
    layers=engine.model.block.layers
    with patch.object(b.parallel,'world_size',return_value=8), patch.object(b.parallel,'broadcast_object',lambda x:x), \
         patch.object(b.parallel,'gather_rows',lambda x:torch.cat([x]*8)), \
         patch.object(torch.distributed,'broadcast',lambda x,**k:x.fill_(1)), \
         patch.object(torch.distributed,'all_gather_into_tensor',fake_all_gather), \
         patch.object(torch.cuda,'get_device_capability',return_value=(10,3)),patch.object(b,'print_mem_info_rank_0',lambda *a:None), \
         patch.object(b,'denoise',trajectory),patch.object(b,'sample_noise',lambda *a,**k: [None]), \
         patch.object(protect,'_neon',no_moe), \
         patch.object(ShardedPackedKV,'project',project), \
         patch.object(ShardedPackedKV,'attend',lambda self,q,*a:q), \
         patch.object(PackedKV,'project',project), \
         patch.object(PackedKV,'attend',lambda self,q,*a:q), \
         patch.object(ov.Predictor,'prepare',lambda *a:None), \
         patch.object(ov,'route',lambda *a:None),patch.object(ov,'apply',lambda p,sel,q,*a:q):
        for seconds,res,aspect,fps,txt in [(4,'720p','16:9',25.,925),(10,'720p','16:9',25.,925),
                                          (6.25,'540p','1:1',12.5,347),(7,'720p','9:16',25.,1024)]:
            engine._encode_conditions=lambda *a:dict(ref_audios=[],ref_videos=[],ref_images=[],audio_parents=[],text=torch.ones(txt,1))
            req=b.Request('test',seconds=seconds,resolution=res,aspect_ratio=aspect,fps=fps)
            grid,audio=engine.generate(req)
            t,a=b.latent_lengths(seconds,fps,4)
            w,h=b.SIZES[res][aspect]
            assert grid==(t,h//16,w//16) and a==audio
            assert engine.model.block.layers is layers
            assert not engine.model._forward_hooks and all('forward' not in vars(x.attention) for x in layers)
    print('Passed four complete 16-step CPU backend flows with AGY-Hybrid-ShardedKV (F0B0) + Protect')

def binding_test():
    # Exercise the actual instance binding and restoration without CUDA.
    from magi_sparse.protect import neon_long
    class MoE(nn.Module):
        def forward(self, x, ctx):
            return x

    class FakeImpl:
        def __init__(self, module, model, valid):
            self.valid,self.rows=neon_long.bounds(valid)
            self.ready=True
            self.buffer=object()
            self.candidate=lambda layer,x,ctx: x+1

    owner=NS(model=nn.ModuleList([MoE() for _ in range(36)]),_b300_long=None)
    with patch.object(m,'MoELayer',MoE),patch.object(neon_long,'OptIn',FakeImpl):
        for valid in (94701,228156,163331,163331,95000,262144):
            seq=NS(total=8*((valid+7)//8),valid=valid)
            active=12288 < seq.total//8 < 32768
            with protect._neon(owner,seq) as impl:
                assert (impl is not None)==active
                if active:
                    assert impl.rows==seq.total//8 and impl.valid==valid
                assert all(layer(1,None)==1+active for layer in owner.model)
            assert all('forward' not in vars(layer) and layer(1,None)==1 for layer in owner.model)
    print('Passed six Neon workspace selection and method restoration cases with mock MoE')


def dynamic_kernels_test():
    import os
    from rba_magi2.kernels.mhc9_exact import PendingMix, _eligible_shape
    from rba_magi2.kernels.moe_gate_up_fast import ends_to_cu_seqlens, quack_available
    from rba_magi2.kernels.attnopt import _get_split_qkv_weights, _grouped_linear_split, install_rope_cache

    # Dynamic mHC shape eligibility across 480p/720p/1080p and 4s/10s/30s
    for rows in (1, 11838, 14400, 28639, 64000, 655360):
        s = torch.empty((rows, 4, 6144), dtype=torch.bfloat16)
        assert _eligible_shape(s)
        pm = PendingMix(s, torch.empty((rows, 4), dtype=torch.bfloat16))
        assert pm.shape == (rows, 6144) and pm.ndim == 2 and len(pm) == rows and pm.size(0) == rows and pm.size() == (rows, 6144)
    assert not _eligible_shape(torch.empty((0, 4, 6144), dtype=torch.bfloat16))
    assert not _eligible_shape(torch.empty((655361, 4, 6144), dtype=torch.bfloat16))
    assert not _eligible_shape(torch.empty((11838, 4, 3072), dtype=torch.bfloat16))

    # Optional quack fallback & ends->cu_seqlens
    assert not quack_available(torch.device("cpu"))
    prev_env = os.environ.get("MAGI2_DISABLE_QUACK")
    os.environ["MAGI2_DISABLE_QUACK"] = "1"
    try:
        assert not quack_available()
    finally:
        if prev_env is None:
            os.environ.pop("MAGI2_DISABLE_QUACK", None)
        else:
            os.environ["MAGI2_DISABLE_QUACK"] = prev_env
    cu = ends_to_cu_seqlens(torch.tensor([3, 7, 10], dtype=torch.int32))
    assert torch.equal(cu, torch.tensor([0, 3, 7, 10], dtype=torch.int32))

    # Split QKV weight & grouped linear exact parity for num_modality=1 and num_modality=3
    torch.manual_seed(0)
    with torch.no_grad():
        for num_mod, sizes in ((1, [12]), (3, [6, 4, 2])):
            lin = m.GroupedLinear(6144, 10240, num_mod, dtype=torch.float32)
            nn.init.normal_(lin.weight, std=0.02)
            x = torch.randn(sum(sizes), 6144, dtype=torch.float32)
            ref = lin(x, sizes)
            w_q, w_kv = _get_split_qkv_weights(lin)
            q_out = _grouped_linear_split(x, sizes, w_q, 8192)
            kv_out = _grouped_linear_split(x, sizes, w_kv, 2048)
            assert torch.allclose(torch.cat([q_out, kv_out], dim=-1), ref, atol=1e-5, rtol=1e-5)

    # Weakref/version-safe FourierRope cache
    class DummyMod:
        class FourierRope:
            def __init__(self):
                self.bands = torch.ones(16)
                self.calls = 0
            def forward(self, coords):
                self.calls += 1
                return coords * 2.0
            def reset_buffers(self):
                pass
    install_rope_cache(DummyMod)
    fr = DummyMod.FourierRope()
    c = torch.ones(8, 3)
    with torch.no_grad():
        y1 = fr.forward(c)
        y2 = fr.forward(c)
        assert fr.calls == 1 and y1 is y2
        c.add_(1.0)
        y3 = fr.forward(c)
        assert fr.calls == 2 and y3 is not y1
        fr.reset_buffers()
        _ = fr.forward(c)
        assert fr.calls == 3
    print("Dynamic mhc9_exact, quack fallback, split-QKV, and FourierRope cache verified")


def dense_wrapper_test():
    # Verify B300AcceleratedPipeline._generate_dense wraps denoise with _neon(..., prealloc_buffer=...)
    # and use_fa4_rebalancer, and restores inference.pipeline.pipeline.denoise cleanly.
    import inference.pipeline.pipeline as pipe_mod
    from inference.pipeline.pipeline import Magi2Pipeline
    from rba_magi2.kernels import attnopt

    seen = {}
    orig_denoise = pipe_mod.denoise

    @contextmanager
    def fake_neon(owner, seq, prealloc_buffer=False):
        seen["neon"] = (seq, prealloc_buffer)
        yield None

    def fake_super_generate(self, req):
        return pipe_mod.denoise(self.model, "FAKE_SEQ")

    engine = object.__new__(b.B300AcceleratedPipeline)
    engine.device = NS(type="cuda")
    engine.model = "FAKE_MODEL"
    engine._b300_opts = b.BackendOptions(b300_step_cache="dense", b300_fa4_rebalance="v5")
    fake_rebal = object()

    with patch.object(engine, "_make_fa4_rebalancer", return_value=fake_rebal), \
         patch.object(b.parallel, "world_size", return_value=8), \
         patch.object(torch.distributed, "is_initialized", return_value=True), \
         patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)), \
         patch.object(protect, "_neon", fake_neon), \
         patch.object(Magi2Pipeline, "generate", fake_super_generate):
        def check_denoise(model, seq):
            seen["rebal"] = attnopt.get_fa4_rebalancer()
            return "OK"
        pipe_mod.denoise = check_denoise
        try:
            out = engine._generate_dense(NS())
            assert out == "OK"
            assert seen["neon"] == ("FAKE_SEQ", True)
            assert seen["rebal"] is fake_rebal
            assert attnopt.get_fa4_rebalancer() is None
            assert pipe_mod.denoise is check_denoise
        finally:
            pipe_mod.denoise = orig_denoise
    print("B300 dense wrapper (_neon prealloc_buffer + FA4Rebalancer) verified")


if __name__=='__main__':
    residual_test()
    waterfill_test()
    dynamic_kernels_test()
    dense_wrapper_test()
    binding_test()
    backend_test()
