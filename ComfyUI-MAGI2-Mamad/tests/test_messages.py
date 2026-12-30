"""What a new user reads when something is missing. No card needed. python tests/test_messages.py TRUNK EXPERTS"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import session, settings as S

cuda, GB = torch.cuda, 1e9
name, arch, total, ram, disk = ["NVIDIA GeForce RTX 4090", (8, 9)], ["sm_120"], [15.05], [60.], [7.]
cuda.current_device = lambda: 0
cuda.is_available, cuda.get_device_capability, cuda.get_device_name = lambda: True, lambda d=None: name[1], lambda d: name[0]
cuda.get_arch_list, cuda.mem_get_info = lambda: arch, lambda d: (int(total[0] * GB), int((total[0] + 2.05) * GB))
cuda.get_device_properties = lambda d: type("P", (), {"multi_processor_count": 84, "name": name[0]})()
cuda.memory_reserved = lambda d=None: 0
S.free_ram_gb, S.disk_speed, S.RAM_WAIT = lambda: ram[0], lambda index: disk[0], 0.


def show(what, w=896, h=512, sec=5., ram_gb=47., trunk=sys.argv[1], experts=sys.argv[2], **k):
    said = []
    try:
        session.Session().prepare(experts, trunk, w, h, sec, ram_gb, device=torch.device("cuda"), say=said.append, ahead=False, **k)
        print(f"- {what}: starts.", " | ".join(said))
    except S.SetupError as e:
        print(f"- {what}: {e}")


show("RTX 4090")
name[:] = ["NVIDIA GeForce RTX 5080", (12, 0)]
arch.remove("sm_120"); show("old PyTorch"); arch.append("sm_120")
show("16 GB card, 5 s")
show("16 GB card, 20 s", sec=20.)
for free in (10.75, 6.5):
    total[0] = free
    show(f"card with {free} GB free", sec=10.)
    show(f"card with {free} GB free, 448x256", 448, 256, 5.)
total[0] = 15.05
for r in (58., 40., 28., 15.):
    ram[0] = r; show(f"{r:.0f} GB of RAM free")
ram[0] = 60.
for v in (2., .5, .15):
    disk[0] = v; show(f"SSD with {v} GB/s")
show("trunk missing", trunk="/nowhere/magi2_trunk_int8.safetensors")
