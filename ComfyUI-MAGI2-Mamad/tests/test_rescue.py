"""A clip whose decoding fails is saved, can be loaded again and is decoded to the same numbers.
python tests/test_rescue.py COMFYUI, without a card"""
import os, sys, tempfile
sys.path[:0] = [sys.argv[1], os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import folder_paths, torch
from comfy.latent_formats import Wan22
from comfy.model_management import InterruptProcessingException
from engine import rescue as R
from engine.alisson import Samples

with tempfile.TemporaryDirectory() as out:
    folder_paths.set_output_directory(out)
    clip = Samples.of(torch.randn(48, 5, 6, 8), torch.randn(60, 64), 12.5, still=2, lead=3)
    assert R.MAGI2HomeLoadLatent.INPUT_TYPES()["required"]["file"][0] == []
    try:
        with R.Rescue(clip): raise ValueError("no memory")
    except RuntimeError as e: said = str(e)
    names = R._names()[1]
    assert len(names) == 1 and "no memory" in said and names[0] in said and R.NODE in said, said
    print(said.replace(out, "output"))
    back, = R.MAGI2HomeLoadLatent().load(names[0])
    assert torch.equal(back[1], clip[1]) and (back.still, back.lead, back[2]) == (2, 3, 12.5) and (back[0] - clip[0]).abs().max() < 1e-5
    a, b = (Wan22().process_out(x[0][None]) for x in (clip, back))
    assert (a - b).abs().max() < 1e-5
    import nodes as comfy_nodes                                  # ComfyUI's own node reads the picture
    folder_paths.set_input_directory(os.path.join(out, R.FOLDER))
    assert torch.equal(comfy_nodes.LoadLatent().load(names[0])[0]["samples"], a)
    try:
        with R.Rescue(clip): raise InterruptProcessingException()
    except InterruptProcessingException: pass
    assert R._names()[1] == names                               # nothing is saved when the user stops it
    with R.Rescue(clip, risky=True) as r: assert len(R._names()[1]) == 2 and os.path.isfile(r.path)
    assert R._names()[1] == names
    try:
        with R.Rescue(clip, risky=True): raise ValueError("x")
    except RuntimeError: pass
    assert len(R._names()[1]) == 2 and R._names()[1][0] > names[0]
    folder_paths.get_save_image_path = lambda *a: (_ for _ in ()).throw(OSError("disk full"))
    try:
        with R.Rescue(clip): raise ValueError("the real error")
    except ValueError as e: assert str(e) == "the real error"
print("a failed decoding saves the clip, and it can be loaded again")
