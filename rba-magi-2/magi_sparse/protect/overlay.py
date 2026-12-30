from contextlib import contextmanager
from .routed import Predictor, route, apply

@contextmanager
def overlay(model, seq, table, record, mode, front=2):
    if not table:
        yield
        return
    kv = model.block.layers[front].kv
    original = kv.attend
    prev_sparse_keys = getattr(kv, "sparse_keys", None)
    if prev_sparse_keys is not None:
        kv.sparse_keys = set(table.keys())
    history = Predictor()
    seen = []
    dense = 0
    def attention(q, data, g, ctx, sinks):
        nonlocal dense
        key = (kv._current, kv._seen + front)
        if key not in table:
            return original(q, data, g, ctx, sinks)
        assert not kv._reuse and ctx.valid == seq.valid and len(q) * kv.world == seq.total
        vq = max(0, min(len(q), seq.V - kv.rank * len(q)))
        if vq < 4:
            # A suffix-only rank still needs full audio/text attention.
            dense += 1
            seen.append(key)
            return original(q, data, g, ctx, sinks)
        valid = min(len(q), seq.valid - kv.rank * len(q))
        d = table[key]
        preceding = (seq.V - 1) // len(q)
        vi = seq.V - preceding * len(q)
        rest = seq.valid - seq.V
        last = max(.055, (d * (rest + vi) - rest) / vi)
        d = last if kv.rank == preceding else (d * seq.valid - last * vi - rest) / (preceding * len(q))
        d = max(.055, min(1., d))
        p = history.prepare(q, data, vq, seq.V, *key, True)
        sel = route(p, d, False, False, False, mode)
        out = apply(p, sel, q, data, g, sinks, ctx.perm, vq, valid, False)
        seen.append(key)
        return out
    kv.attend = attention
    try:
        yield
        if seen != sorted(table):
            raise RuntimeError("Protect trajectory does not match its schedule")
        record.update(visits=len(seen), calls=len(seen) - dense, local_fallbacks=dense,
                      mean_d=sum(table.values()) / len(table), min_d=min(table.values()), max_d=max(table.values()))
    finally:
        del kv.attend
        if prev_sparse_keys is not None:
            kv.sparse_keys = prev_sparse_keys
        history.state.clear()
