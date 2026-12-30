"""Does this pack work on this graphics card, and how fast? About two minutes on Linux or Windows. It needs no model files, downloads nothing and writes no files of its own.
Close other programs that use the card, then run it with ComfyUI's Python from the ComfyUI folder:
    python custom_nodes/ComfyUI-MAGI2-Mamad/tests/card_check.py
    portable ComfyUI:   python_embeded\\python.exe -s ComfyUI\\custom_nodes\\ComfyUI-MAGI2-Mamad\\tests\\card_check.py
Its last lines are the report: they name the card, the system, the driver and PyTorch, and no paths."""
import os, platform, sys, time, traceback
from types import SimpleNamespace
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(here))
report = []


def part(title):
    def run(f):
        t = time.time()
        try:
            line = f()
        except BaseException as e:
            traceback.print_exc()
            line = f"FAILED: {type(e).__name__}: {str(e).replace(os.path.dirname(here), '...')[:400]}"
        report.append(f"{title}: {line} ({time.time() - t:.0f} s)")
        print(report[-1], flush=True)
    return run


def main():
    import torch
    from engine.cu import driver_version
    torch.set_grad_enabled(False)
    d = torch.device("cuda", 0)

    @part("PC")
    def _():
        p, v = torch.cuda.get_device_properties(d), driver_version()
        free = torch.cuda.mem_get_info(d)[0] / 2**30
        return (f"{p.name}, chip {p.major}.{p.minor}, {p.multi_processor_count} processors, {p.total_memory / 2**30:.1f} GiB, {free:.1f} free, driver interface {v // 1000}.{v % 1000 // 10}, "
                f"{platform.system()} {platform.release()}, Python {platform.python_version()}, PyTorch {torch.__version__}")

    @part("Right results")
    def _():
        from engine import selftest
        off = selftest.errors(d)
        bad = [n for n, limit in selftest.LIMIT.items() if not off[n] <= limit]
        return ("WRONG: " + ", ".join(bad) if bad else "yes") + "; errors " + ", ".join(f"{n} {v:.2g}" for n, v in off.items())

    @part("Both block sizes agree")
    def _():
        from engine import kernels as k, model, selftest
        gen = torch.Generator(d).manual_seed(2); normal = lambda *s: torch.randn(s, device=d, generator=gen)
        sizes = [2700, 250, 51]; T = sum(sizes); angle = normal(T, 48) * 3; clip = SimpleNamespace(sizes=sizes, T=T, rope=torch.cat((angle.sin(), angle.cos()), 1)); x, same = normal(T, 6144).bfloat16(), []
        for moe, mods in ((True, 1), (False, 3)):
            f, out = selftest._layer(gen, moe, mods), []
            for k.ROWS in (256, 128):
                ff, src = model.feed_forward(f, x, sizes); out.append([ff])
                if moe:
                    q, scale = k.quant_blocks(src); out[-1] += [src, k.mm8(q, scale, *f.merge(), out=ff.clone(), bm=256)]
                else:
                    out[-1].append(model.attention(f, x.clone(), clip))
            same += [torch.equal(a, b) for a, b in zip(*out)]
            if moe:                                        # queries are normalised in floats, so their last bit may depend on the size: how much, and which is nearer to the exact result?
                want, (xq, sx) = selftest._attention(f, x, clip), k.quant_in(x, f.norm, sizes)
                call = lambda: k.qkv8(xq, sx, *f.qkv(), f.q_norm[0].contiguous(), f.k_norm[0].contiguous(), clip.rope)
                cut = lambda z: z[:, :T] if len(z) == 64 else z    # past the last token the queries are not used
                k.ROWS = 256; a, a2, wide = call(), call(), selftest._off(model.attention(f, x.clone(), clip), want)
                k.ROWS = 128; b, narrow = call(), selftest._off(model.attention(f, x.clone(), clip), want)
                twice = all(torch.equal(cut(p), cut(q)) for p, q in zip(a, a2)); parts = [torch.equal(cut(p), cut(q)) for p, q in zip(a, b)]
                diff = (cut(a[0]).int() - cut(b[0]).int()).abs(); share, most = float((diff > 0).double().mean()), int(diff.max()); scale = float(((cut(a[1]) - cut(b[1])).abs() / cut(a[1])).max())
                del want, a, a2, b, diff
        k.ROWS = None
        good = all(same) and twice and all(parts[2:]) and most <= 1 and share < 1e-4 and scale < 3e-6 and abs(wide - narrow) < .001 * wide
        return (f"{'yes' if good else 'NO'}; matrices same bits {same}; repeated run same bits {twice}; attention input same bits {dict(zip(('q', 'q scale', 'k', 'k scale', 'v', 'v scale'), parts))}; "
                f"queries that differ {share:.2g}, by at most {most} of 127, scales by {scale:.2g}; attention against the exact result: 256 rows {wide:.6f}, 128 rows {narrow:.6f}; in use {k.most_rows()}")

    @part("Speed at 896x512, 5 s")
    def _():
        from engine import experts, kernels as k, model, selftest
        from engine.layout import EXPERT_LAYERS, HEADS, LAYERS, ROUTE_SCALE, STREAMS, WIDTH
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(d)
        gen = torch.Generator(d).manual_seed(1); normal = lambda *s: torch.randn(s, device=d, generator=gen)
        sizes = [30464, 224, 26]; T = sum(sizes)
        angle = normal(T, 48) * 3; clip = SimpleNamespace(sizes=sizes, T=T, rope=torch.cat((angle.sin(), angle.cos()), 1)); del angle

        def ms(f, seconds=2.5):
            f(); torch.cuda.synchronize(); n, t = 0, time.time()
            while time.time() - t < seconds or n < 3:
                f(); torch.cuda.synchronize(); n += 1
            return 1e3 * (time.time() - t) / n
        took = {}
        s, x = normal(T, STREAMS * WIDTH).bfloat16(), normal(T, WIDTH).bfloat16()
        m = (normal(1, 24, STREAMS * WIDTH) / 150).contiguous(), normal(24)
        _, post, res = k.mix(s, None, m, sizes); one = x, post, res
        took["mixing"] = ms(lambda: k.mix(s, None, m, sizes, one), 1) + ms(lambda: k.mix(s, one, m, sizes, one), 1)
        for name, moe, mods in (("large layer", False, 3), ("layer", True, 1)):
            f = selftest._layer(gen, moe, mods)
            took[f"attention, {name}"] = ms(lambda: model.attention(f, x.clone(), clip))
            took[f"matrices, {name}"] = ms(lambda: model.feed_forward(f, x, sizes))
            if moe:
                src = normal(T, HEADS, 512).bfloat16()
                def merge():
                    q, scale = k.quant_blocks(src.flatten(1)); k.mm8(q, scale, *f.merge(), out=x.clone(), bm=256)
                took[f"matrices, {name}"] += ms(merge, 1)
            del f
        router, bias = (normal(HEADS * 256, 512) / 16).bfloat16(), normal(HEADS * 256) / 10
        took["choosing experts"] = ms(lambda: k.route_all(src, router, bias, ROUTE_SCALE), 1)
        tok, w, n = k.route_all(src, router, bias, ROUTE_SCALE)
        bank = selftest._bank(gen)[0]; bank["level"] = 1 + (torch.arange(256) * 58 % 100 < 58).to(bank["level"].dtype)      # 1.58 bits
        took["experts, one of 16 heads"] = ms(lambda: experts.add_head(experts.decode_planes(bank["data"], bank["where"], bank["level"], bank["side"]), src, 3, tok[3], w[3], n[3], sizes), 4)
        many = len(EXPERT_LAYERS)
        step = (took["mixing"] * LAYERS + (took["attention, layer"] + took["matrices, layer"] + took["choosing experts"] + took["experts, one of 16 heads"] * HEADS) * many
                + (took["attention, large layer"] + took["matrices, large layer"]) * (LAYERS - many)) / 1e3
        return f"{step:.1f} s per step for the card alone, calculated from (ms) " + ", ".join(f"{a} {b:.1f}" for a, b in took.items()) + f"; most memory {torch.cuda.max_memory_reserved(d) / 2**30:.1f} GiB"


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
    print("\n---- please send these lines ----\n" + "\n".join(report))
