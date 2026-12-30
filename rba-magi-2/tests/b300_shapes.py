"""Run from the repo root with B300 dependencies but no GPUs."""
import ast, json, math
from types import SimpleNamespace as NS
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from contextlib import nullcontext
import tempfile
from magi_cache.dit import Middle
from magi_sparse.protect import budget, resolve_mode, KEYS, SKIP
from magi_sparse.protect.neon_long import bounds
from magi_sparse.protect import overlay as ov

def pipeline_grid():
    mod=ast.parse(Path('inference/pipeline/pipeline.py').read_text())
    names={'SIZES','FRAME_RATES','_snap','tail_frames','latent_lengths'}
    subset=[x for x in mod.body if (isinstance(x,ast.FunctionDef) and x.name in names) or
            (isinstance(x,ast.Assign) and getattr(x.targets[0],'id','') in names)]
    ctx={'math':math}
    exec(compile(ast.Module(body=subset,type_ignores=[]),'geometry','exec'),ctx)
    return ctx

def geometry():
    c=pipeline_grid()
    for sizes in c['SIZES'].values():
        for width,height in sizes.values():
            for fps in c['FRAME_RATES']:
                for sec in (1,2,3,4,5,6,7,8,9,10):
                    t,a=c['latent_lengths'](sec,fps,4)
                    for txt in (1,925,2048,4095):
                        grid=(t,height//16,width//16)
                        video=math.prod(grid)
                        valid=video+a+txt
                        yield NS(V=video,A=a,valid=valid,total=8*((valid+7)//8),grid=grid,fps=fps)

def check_policy():
    cases=list(geometry())
    assert len(cases)==960
    for seq in cases:
        for mode in ('protect','auto'):
            assert resolve_mode(mode,seq,seq.fps,16,'stack9',8,(10,3))=='protect'
        table=budget(seq.V)
        assert len(table)==104 and set(table)==KEYS and abs(sum(table.values())/104-.24)<1e-6
        assert bounds(seq.valid)==(seq.valid,seq.total//8)
    for v,n in [(93600,4),(226800,10)]:
        expect=json.loads(Path(f'magi_sparse/protect/protect_{n}.json').read_text())
        assert all(budget(v)[tuple(map(int,k.split('.')))]==val for k,val in expect.items())
    assert resolve_mode('off',seq,25,16,'stack9',8,(10,3))=='off'
    assert resolve_mode('auto',seq,25,16,'stack9',8,(10,0))=='late384'
    seq.valid=262144;seq.total=262144
    assert resolve_mode('auto',seq,25,16,'stack9',8,(10,3))=='protect'
    assert resolve_mode('auto',seq,25,16,'stack9',4,(10,3))=='off'
    assert resolve_mode('auto',seq,25,12,'stack9',8,(10,3))=='off'
    assert resolve_mode('auto',seq,25,16,'stack9',8,(12,0))=='off'
    seq.valid=262145;seq.total=262152
    assert resolve_mode('auto',seq,25,16,'stack9',8,(10,3))=='off'
    try:resolve_mode('protect',seq,25,16,'stack9',8,(10,3))
    except ValueError:pass
    else:raise AssertionError
    print('Passed 960 geometries, frozen tables, explicit and automatic modes',flush=True)

def worker(rank,path):
    dist.init_process_group('gloo',world_size=8,rank=rank,init_method='file://'+path)
    def gather(x):
        parts=[torch.empty_like(x) for _ in range(8)]
        dist.all_gather(parts,x)
        return torch.cat(parts)
    class FakeM:
        TEXT=2
        parallel=NS(gather_rows=gather)
        def ForwardContext(mods,count):return NS(mods=mods,valid=count)
    class Video:
        index=5
        def begin(self,x):return True
        def predict(self,x):return x
    for V,A,T in [(93600,176,925),(226800,431,925),(2025*13,92,925),(2025*7,51,4095),(2025*3,23,4111),
                  (2025*31,218,5),(2025*9,77,1),(2025,8,8000)]:
        valid=V+A+T;total=(valid+7)//8*8;S=total//8
        seq=NS(V=V,total=total,valid=valid,modality=torch.tensor([0]*V+[1]*A+[2]*(total-V-A)))
        kv=NS(world=8,rank=rank,active_valid=A+T,active_total=((A+T+7)//8)*8,step=lambda i:nullcontext(True))
        mid=Middle(FakeM,[],kv,Video(),seq)
        x=torch.arange(total,dtype=torch.int64)[:,None];x[valid:]=0
        sl=slice(rank*S,(rank+1)*S)
        z=x[sl].clone()
        y=mid(z,z,None)
        assert torch.equal(y,z) and y.shape==z.shape
        rope=gather(mid.rope)
        assert torch.equal(rope[:A+T],x[V:valid])
        assert torch.equal(gather(mid.ctx.mods)[:A+T],seq.modality[V:valid])
    dist.destroy_process_group()

def check_overlay():
    # Instrument only the CUDA math. Exercise original dispatch and dense suffix routing.
    from unittest.mock import patch
    class KV:
        world=8
        _reuse=False
        def attend(self,*args):return 'dense'
    class Predictor:
        def __init__(self):self.state={}
        def prepare(self,*a):return None
    class FakeQ:
        def __len__(self):return size
    def route(p,d,*args):
        assert 0<d<=1
        return None
    with patch.object(ov,'Predictor',Predictor),patch.object(ov,'route',route),patch.object(ov,'apply',lambda *a:'sparse'):
        for front in (0, 1, 2):
            for v,a,text in [(93600,176,925),(226800,431,925),(2025*13,92,925),(2025*7,51,4095)]:
                valid=v+a+text;size=(valid+7)//8
                seq=NS(V=v,valid=valid,total=size*8,perm=None)
                for rank in range(8):
                    kv=KV();kv.rank=rank
                    layers=[None]*front + [NS(kv=kv)] + [None]*(2-front)
                    model=NS(block=NS(layers=layers));rec={}
                    with ov.overlay(model,seq,budget(v),rec,'spread',front=front):
                        for step in range(16):
                            kv._current=step;kv._reuse=step in SKIP
                            for layer in range(front, 40 - front):
                                kv._seen=layer - front
                                result=kv.attend(FakeQ(),None,None,seq,None)
                                assert (result=='sparse')==((step,layer) in KEYS and v-rank*size>=4)
                    assert rec['visits']==104 and rec['calls']==104*int(v-rank*size>=4) and 'attend' not in vars(kv)
    print('Passed 96 front(0/1/2) x rank/geometry trajectories with 104 schedule visits',flush=True)

if __name__=='__main__':
    check_policy();check_overlay()
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(worker,args=(d+'/init',),nprocs=8,start_method='fork')
    print('Passed real Gloo collectives on 8 CPU ranks, 8 layouts; compact and full output order and valid RoPE positions verified')
