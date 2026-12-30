"""The kernels that are written in Triton. build_triton.py compiles them into engine/triton.zip."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _route_k(X, R, B, Ids, Wt, T, H, scale, BM: tl.constexpr, BK: tl.constexpr):
    h = tl.program_id(1)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    c, k, j8 = tl.arange(0, 256), tl.arange(0, BK), tl.arange(0, 8)
    m = row < T
    xp = X + (row[:, None].to(tl.int64) * H + h) * 512 + k[None, :]
    rp = R + (h * 256 + c[:, None]) * 512 + k[None, :]
    acc = tl.zeros((BM, 256), tl.float32)
    for t in range(0, 512, BK):
        acc = tl.dot(tl.load(xp + t, mask=m[:, None], other=0.0), tl.trans(tl.load(rp + t)), acc)
    s = tl.sigmoid(acc)
    key = s + tl.load(B + h * 256 + c)[None, :]
    ids = tl.zeros((BM, 8), tl.int32)
    ws = tl.zeros((BM, 8), tl.float32)
    for j in tl.static_range(0, 8):
        i = tl.argmax(key, axis=1).to(tl.int32)
        hit = c[None, :] == i[:, None]
        w = tl.sum(tl.where(hit, s, 0.0), axis=1)
        key = tl.where(hit, float("-inf"), key)
        ids = tl.where(j8[None, :] == j, i[:, None], ids)
        ws = tl.where(j8[None, :] == j, w[:, None], ws)
    ws = ws / tl.maximum(tl.sum(ws, axis=1), 1e-12)[:, None] * scale
    at = (h * T + row[:, None]) * 8 + j8[None, :]
    tl.store(Ids + at, ids.to(tl.uint8), mask=m[:, None])
    tl.store(Wt + at, ws, mask=m[:, None])


@triton.jit
def _hist_k(Ids, C, T, nb, B: tl.constexpr):
    b, h = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, B * 8)
    m = b * B + i // 8 < T
    n = tl.histogram(tl.load(Ids + (h * T + b * B) * 8 + i, mask=m, other=0).to(tl.int32), 256, mask=m)
    tl.store(C + (h * 256 + tl.arange(0, 256)) * nb + b, n)


@triton.jit
def _scatter_k(Ids, Wt, Off, Tok, W, T, nb, B: tl.constexpr):
    b, h = tl.program_id(0), tl.program_id(1)
    N: tl.constexpr = B * 8
    i = tl.arange(0, N)
    m = b * B + i // 8 < T
    at = (h * T + b * B) * 8 + i
    e = tl.load(Ids + at, mask=m, other=0).to(tl.int32)
    off = tl.load(Off + (h * 256 + e) * nb + b, mask=m, other=0)
    before = (e[:, None] == e[None, :]) & (i[:, None] // 8 > i[None, :] // 8)
    pos = h * T * 8 + off + tl.sum(before.to(tl.int32), axis=1)
    tl.store(Tok + pos, (b * B + i // 8).to(tl.int64), mask=m)
    tl.store(W + pos, tl.load(Wt + at, mask=m, other=0.0), mask=m)


@triton.jit
def _had(x, R: tl.constexpr):
    """x [R, 256] times the file's orthogonal matrix, (ones - 2 * antidiagonal of size 4) four times over, / 16."""
    y = tl.reshape(x, (R, 4, 64))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 4, 4, 16))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 16, 4, 4))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 64, 4))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    return tl.reshape(y, (R, 256)) * 0.0625


@triton.jit
def _quant_in_k(X, Norm, XQ, SX, V, VA, D: tl.constexpr, NORM: tl.constexpr, KINDS: tl.constexpr):
    """One token: optional RMS norm with learned weights, rotation, INT8 with one scale per token."""
    row = tl.program_id(0).to(tl.int64)
    at = tl.arange(0, 8)[:, None] * 256 + tl.arange(0, 256)[None, :]
    kind = 0
    if KINDS:
        kind = (row >= V).to(tl.int32) + (row >= VA).to(tl.int32)
    xp, wp = X + row * D + at, Norm + kind * D + at
    s, ss = 1e-30, 0.0
    for i in range(0, D, 2048):  # the norm only scales the row, so its largest value is known after one pass
        x = tl.load(xp + i).to(tl.float32)
        if NORM:
            ss += tl.sum(tl.sum(x * x, axis=1), axis=0)
            x *= tl.load(wp + i)
        s = tl.maximum(s, tl.max(tl.max(tl.abs(_had(x, 8)), axis=1), axis=0))
    s = s / 127.0
    inv = 1.0 / s
    for i in range(0, D, 2048):
        x = tl.load(xp + i).to(tl.float32)
        if NORM:
            x *= tl.load(wp + i)
        tl.store(XQ + row * D + i + at, libdevice.rint(_had(x, 8) * inv).to(tl.int8))
    if NORM:
        s = s / tl.sqrt(ss / D + 1e-6)
    tl.store(SX + row, s)


@triton.jit
def _quant_blocks_k(X, XQ, SX, D: tl.constexpr, G: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    at = tl.arange(0, 8)[:, None] * 256 + tl.arange(0, 256)[None, :]
    for i in range(0, D, 2048):
        h = _had(tl.load(X + row * D + i + at).to(tl.float32), 8)
        h = tl.reshape(h, (2048 // G, G))
        s = tl.maximum(tl.max(tl.abs(h), axis=1), 1e-30) / 127.0
        tl.store(SX + row * (D // G) + i // G + tl.arange(0, 2048 // G), s)
        tl.store(XQ + row * D + i + tl.reshape(at, (2048 // G, G)), libdevice.rint(h * (1.0 / s)[:, None]).to(tl.int8))


@triton.jit
def _tile(pid, nr, nc, CN: tl.constexpr):
    """Program number -> row tile, column tile. All rows meet CN column tiles before the next CN: these weights stay in L2."""
    band = pid // (nr * CN)
    width = tl.minimum(nc - band * CN, CN)
    pid = pid - band * nr * CN
    return pid // width, band * CN + pid % width


@triton.jit
def _mm_k(XQ, SX, W, SW, Out, T, N, nr, CN: tl.constexpr, K: tl.constexpr, G: tl.constexpr, ADD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pr, pc = _tile(tl.program_id(0), nr, N // BN, CN)
    r = pr.to(tl.int64) * BM + tl.arange(0, BM)
    c = pc.to(tl.int64) * BN + tl.arange(0, BN)
    k, m = tl.arange(0, BK), r < T
    y = tl.zeros((BM, BN), tl.float32)
    xp, wp = XQ + r[:, None] * K + k[None, :], W + c[None, :] * K + k[:, None]
    for g in range(0, K // G):  # G input features share a scale
        acc = tl.zeros((BM, BN), tl.int32)
        for t in range(0, G, BK):
            acc = tl.dot(tl.load(xp + g * G + t, mask=m[:, None], other=0), tl.load(wp + g * G + t), acc, out_dtype=tl.int32)
        y += acc.to(tl.float32) * tl.load(SX + r * (K // G) + g, mask=m, other=0.0)[:, None]
    y *= tl.load(SW + c)[None, :]
    at = Out + r[:, None] * N + c[None, :]
    if ADD:
        y += tl.load(at, mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(at, y.to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _up_k(XQ, SX, W, SW, Hid, SH, T, nr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """Both halves of a gated projection, SwiGLU, the next matrix's rotation, INT8 with one scale per row and 256 features."""
    H: tl.constexpr = N // 2
    pid = tl.program_id(0)
    r = (pid // (H // 256)).to(tl.int64) * BM + tl.arange(0, BM)
    blk = (pid % (H // 256)).to(tl.int64)
    c, k, m = tl.arange(0, 256), tl.arange(0, BK), r < T
    xp, wp = XQ + r[:, None] * K + k[None, :], W + (blk * 256 + c[None, :]) * K + k[:, None]
    g, u = tl.zeros((BM, 256), tl.int32), tl.zeros((BM, 256), tl.int32)
    for t in range(0, K, BK):
        a = tl.load(xp + t, mask=m[:, None], other=0)
        g = tl.dot(a, tl.load(wp + t), g, out_dtype=tl.int32)
        u = tl.dot(a, tl.load(wp + H * K + t), u, out_dtype=tl.int32)
    sx, sp = tl.load(SX + r, mask=m, other=0.0)[:, None], SW + blk * 256 + c
    gf = tl.minimum(g.to(tl.float32) * sx * tl.load(sp)[None, :], 7.0)
    uf = tl.clamp(u.to(tl.float32) * sx * tl.load(sp + H)[None, :], -7.0, 7.0)
    h = _had(gf * tl.sigmoid(1.702 * gf) * (uf + 1.0), BM)
    s = tl.maximum(tl.max(tl.abs(h), axis=1), 1e-30) / 127.0
    tl.store(SH + r * (H // 256) + blk, s, mask=m)
    tl.store(Hid + r[:, None] * H + blk * 256 + c[None, :], libdevice.rint(h * (1.0 / s)[:, None]).to(tl.int8), mask=m[:, None])


@triton.jit
def _up2_k(XQ, SX, W, SW, Hid, SH, T, nr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BAND: tl.constexpr):
    """_up_k with the 256 outputs of a block found in two halves, so that twice the rows fit in the registers."""
    H: tl.constexpr = N // 2
    pr, blk = _tile(tl.program_id(0), nr, H // 256, BAND)
    r = pr.to(tl.int64) * BM + tl.arange(0, BM)
    blk = blk.to(tl.int64)
    c, k, m = tl.arange(0, 128), tl.arange(0, BK), r < T
    xp, sx = XQ + r[:, None] * K + k[None, :], tl.load(SX + r, mask=m, other=0.0)[:, None]
    lo = tl.zeros((BM, 128), tl.float32)
    hi = tl.zeros((BM, 128), tl.float32)
    for half in tl.static_range(2):
        sp = SW + blk * 256 + half * 128 + c
        wp = W + (blk * 256 + half * 128 + c[None, :]) * K + k[:, None]
        g, u = tl.zeros((BM, 128), tl.int32), tl.zeros((BM, 128), tl.int32)
        for t in range(0, K, BK):
            a = tl.load(xp + t, mask=m[:, None], other=0)
            g = tl.dot(a, tl.load(wp + t), g, out_dtype=tl.int32)
            u = tl.dot(a, tl.load(wp + H * K + t), u, out_dtype=tl.int32)
        gf = tl.minimum(g.to(tl.float32) * sx * tl.load(sp)[None, :], 7.0)
        uf = tl.clamp(u.to(tl.float32) * sx * tl.load(sp + H)[None, :], -7.0, 7.0)
        y = gf * tl.sigmoid(1.702 * gf) * (uf + 1.0)
        if half == 0:
            lo = y
        else:
            hi = y
    h = _had(tl.reshape(tl.permute(tl.join(lo, hi), (0, 2, 1)), (BM, 256)), BM)
    s = tl.maximum(tl.max(tl.abs(h), axis=1), 1e-30) / 127.0
    c = tl.arange(0, 256)
    tl.store(SH + r * (H // 256) + blk, s, mask=m)
    tl.store(Hid + r[:, None] * H + blk * 256 + c[None, :], libdevice.rint(h * (1.0 / s)[:, None]).to(tl.int8), mask=m[:, None])


@triton.jit
def _down_k(HA, SA, WA, SWA, HB, SB, WB, SWB, Out, T, N, K: tl.constexpr, TWO: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Sum of one or two INT8 products whose inputs have one scale per row and 256 features."""
    pid, nc = tl.program_id(0), N // BN
    r = (pid // nc).to(tl.int64) * BM + tl.arange(0, BM)
    c = (pid % nc).to(tl.int64) * BN + tl.arange(0, BN)
    k, m = tl.arange(0, BK), r < T
    f, f2 = tl.zeros((BM, BN), tl.float32), tl.zeros((BM, BN), tl.float32)
    for g in range(0, K // 256):
        i = tl.zeros((BM, BN), tl.int32)
        for t in range(0, 256, BK):
            i = tl.dot(tl.load(HA + r[:, None] * K + g * 256 + t + k[None, :], mask=m[:, None], other=0), tl.load(WA + c[None, :] * K + g * 256 + t + k[:, None]), i, out_dtype=tl.int32)
        f += i.to(tl.float32) * tl.load(SA + r * (K // 256) + g, mask=m, other=0.0)[:, None]
    f = f * tl.load(SWA + c)[None, :]
    if TWO:
        for g in range(0, K // 256):
            i = tl.zeros((BM, BN), tl.int32)
            for t in range(0, 256, BK):
                i = tl.dot(tl.load(HB + r[:, None] * K + g * 256 + t + k[None, :], mask=m[:, None], other=0), tl.load(WB + c[None, :] * K + g * 256 + t + k[:, None]), i, out_dtype=tl.int32)
            f2 += i.to(tl.float32) * tl.load(SB + r * (K // 256) + g, mask=m, other=0.0)[:, None]
        f += f2 * tl.load(SWB + c)[None, :]
    tl.store(Out + r[:, None] * N + c[None, :], f.to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _h128(x, R: tl.constexpr):
    """x [R, 128] times an orthogonal +-1 matrix / sqrt(128)."""
    y = tl.reshape(x, (R, 4, 32))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 4, 4, 8))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 16, 4, 2))
    y = tl.sum(y, axis=1, keep_dims=True) - 2.0 * tl.flip(y, 1)
    y = tl.reshape(y, (R * 64, 2))
    j = tl.arange(0, 2)
    y = tl.sum(y, axis=1, keep_dims=True) * tl.where(j == 0, 1.0, 0.0)[None, :] + tl.where(j == 1, 1.0, 0.0)[None, :] * (2.0 * tl.sum(tl.where(j[None, :] == 0, y, 0.0), axis=1, keep_dims=True) - tl.sum(y, axis=1, keep_dims=True))
    return tl.reshape(y, (R, 128)) * 0.08838834764831845


@triton.jit
def _quant_k(X, Q, S, T, MODE: tl.constexpr):
    """MODE 0: queries, rotated, one scale per row. 1: keys, rotated, one scale per 128 keys. 2: values, one scale per 128 keys and feature."""
    t, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i, d = tl.arange(0, 128), tl.arange(0, 128)
    m = (t * 128 + i < T)[:, None]
    at = (h * T + t * 128 + i[:, None]) * 128 + d[None, :]
    n = tl.cdiv(T, 128)
    x = tl.load(X + at, mask=m, other=0.0).to(tl.float32)
    if MODE != 2:
        x = _h128(x, 128)
    if MODE == 0:
        s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30) / 127.0
        tl.store(S + h * n * 128 + t * 128 + i, s)
        x = x * (1.0 / s)[:, None]
    elif MODE == 1:
        s = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-30) / 127.0
        tl.store(S + h * n + t, s)
        x = x * (1.0 / s)
    else:
        s = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-30) / 127.0
        tl.store(S + (h * n + t) * 128 + d, s)
        x = x * (1.0 / s)[None, :]
    tl.store(Q + (h * n * 128 + t * 128 + i[:, None]) * 128 + d[None, :], libdevice.rint(x).to(tl.int8))


@triton.jit
def _pack_k(X, Q, S, SV, T, n, VALUES: tl.constexpr):
    """Keys (rotated, one scale per tile) or values (one scale per feature) as INT8 tiles in the layout attn.cu reads."""
    t, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i, d = tl.arange(0, 128), tl.arange(0, 128)
    x = tl.load(X + (h * T + t * 128 + i[:, None]) * 128 + d[None, :], mask=(t * 128 + i < T)[:, None], other=0.0).to(tl.float32)
    base = Q + (h * n + t) * 16384
    if VALUES:  # row = feature, bytes = keys in the order of the score registers
        x = x * (1.0 / tl.load(SV + h * 128 + d))[None, :]
        j = i >> 3
        s = (j >> 2) * 32 + ((j >> 1) & 1) * 16 + ((i >> 1) & 3) * 4 + (j & 1) * 2 + (i & 1)
        at = d[None, :] * 128 + ((s[:, None] >> 4) ^ (d[None, :] & 7)) * 16 + (s[:, None] & 15)
    else:
        x = _h128(x, 128)
        f = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-30) / 127.0
        tl.store(S + h * n + t, f)
        x = x * (1.0 / f)
        at = i[:, None] * 128 + ((d[None, :] >> 4) ^ (i[:, None] & 7)) * 16 + (d[None, :] & 15)
    tl.store(base + at, libdevice.rint(x).to(tl.int8))


@triton.jit
def _qk_k(XQ, SX, W, SW, Norm, Rope, Out, S, T, n, HEADS: tl.constexpr, KEYS: tl.constexpr, K: tl.constexpr, CN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """One head of 128 features for BM tokens: multiply, RMS norm, rotary on the first 96 features (pairs d, d + 48),
    rotation against outliers, INT8. Queries get one scale per token, keys one per 128 tokens, in the layout of attn.cu."""
    pr, h = _tile(tl.program_id(0), tl.cdiv(T, BM), HEADS, CN)
    rows, c = pr.to(tl.int64) * BM + tl.arange(0, BM), tl.arange(0, 128)
    k, m = tl.arange(0, BK), rows < T
    acc = tl.zeros((BM, 128), tl.int32)
    xp, wp = XQ + rows[:, None] * K + k[None, :], W + (h.to(tl.int64) * 128 + c[None, :]) * K + k[:, None]
    for t in range(0, K, BK):
        acc = tl.dot(tl.load(xp + t, mask=m[:, None], other=0), tl.load(wp + t), acc, out_dtype=tl.int32)
    x = acc.to(tl.float32) * tl.load(SX + rows, mask=m, other=0.0)[:, None] * tl.load(SW + h * 128 + c)[None, :]
    x = x * (1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + 1e-6))[:, None] * tl.load(Norm + c)[None, :]
    low, turned = c < 48, c < 96
    p = tl.gather(x, tl.broadcast_to(tl.where(low, c + 48, tl.where(turned, c - 48, c))[None, :], (BM, 128)), 1)
    a = tl.where(low, c, c - 48)
    at = Rope + rows[:, None] * 96 + a[None, :]
    sin = tl.load(at, mask=m[:, None] & turned[None, :], other=0.0)
    cos = tl.load(at + 48, mask=m[:, None] & turned[None, :], other=1.0)
    x = _h128(x * cos + p * tl.where(low[None, :], -sin, sin), BM)
    x = tl.where(m[:, None], x, 0.0)
    if KEYS:
        if KEYS == 2:       # one scale for all keys, given
            s = tl.load(S + h)
            x = tl.minimum(tl.maximum(x, -127.0 * s), 127.0 * s)
        else:
            s = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-30) / 127.0
            tl.store(S + h * n + pr, s)
        i = tl.arange(0, BM)
        o = Out + (h.to(tl.int64) * n + pr) * 16384 + i[:, None] * 128 + ((c[None, :] >> 4) ^ (i[:, None] & 7)) * 16 + (c[None, :] & 15)
        tl.store(o, libdevice.rint(x * (1.0 / s)).to(tl.int8))
    else:
        s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30) / 127.0
        inside = rows < n * 128
        tl.store(S + h.to(tl.int64) * n * 128 + rows, s, mask=inside)
        tl.store(Out + (h.to(tl.int64) * n * 128 + rows[:, None]) * 128 + c[None, :], libdevice.rint(x * (1.0 / s)[:, None]).to(tl.int8), mask=inside[:, None])


@triton.jit
def _gates_k(X, P, G, T, D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """x [T, D] BF16, normalised, times 64 rows of P in 32 bits. P already holds the norm's learned weights."""
    rows, g, k = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM), tl.arange(0, 64), tl.arange(0, BK)
    m = rows < T
    acc, ss = tl.zeros((BM, 64), tl.float32), tl.zeros((BM,), tl.float32)
    for t in range(0, D, BK):
        x = tl.load(X + rows[:, None] * D + t + k[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=1)
        acc = tl.dot(x, tl.load(P + g[None, :] * D + t + k[:, None]), acc, input_precision="ieee")
    tl.store(G + rows[:, None] * 64 + g[None, :], acc * (1.0 / tl.sqrt(ss / D + 1e-6))[:, None], mask=m[:, None])


@triton.jit
def _qk(X, W, Rope, Y, T, stride, G: tl.constexpr, D: tl.constexpr, OFF: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    g, d = tl.arange(0, G), tl.arange(0, D)
    half = R // 2
    low, turned = d < half, d < R  # features [0, R) turn in pairs (d, d + R/2), the others stay
    partner = tl.where(low, d + half, tl.where(turned, d - half, d))
    base = X + row * stride + OFF + g[:, None] * D
    v = tl.load(base + d[None, :]).to(tl.float32)
    p = tl.load(base + partner[None, :]).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.sum(v * v, axis=1) / D + 1e-6)
    v = v * r[:, None] * tl.load(W + d)[None, :]
    p = p * r[:, None] * tl.load(W + partner)[None, :]
    angle = tl.where(low, d, d - half)
    sin = tl.load(Rope + row * R + angle, mask=turned, other=0.0)
    cos = tl.load(Rope + row * R + half + angle, mask=turned, other=1.0)
    out = v * cos[None, :] + p * tl.where(low, -sin, sin)[None, :]
    tl.store(Y + g[:, None].to(tl.int64) * T * D + row * D + d[None, :], out.to(tl.bfloat16))

# ---------------------------------------------------------------- with a LoRA. H [T, R] = A(x), R a multiple of 32; R = 0: none

@triton.jit
def _lora_in_k(X, Norm, A, H, T, R, stride, K: tl.constexpr, NORM: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """A(x) in 32 bits, with the RMS norm that x still needs."""
    pid, nt = tl.program_id(0), tl.cdiv(T, BM)
    rows, first = (pid % nt).to(tl.int64) * BM + tl.arange(0, BM), pid // nt * 32
    k, r, m = tl.arange(0, BK), tl.arange(0, 32), rows < T
    acc, ss = tl.zeros((BM, 32), tl.float32), tl.zeros((BM,), tl.float32)
    for t in range(0, K, BK):
        x = tl.load(X + rows[:, None] * stride + t + k[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        if NORM:
            ss += tl.sum(x * x, axis=1)
            x *= tl.load(Norm + t + k)[None, :]
        acc = tl.dot(x, tl.load(A + (first + r[None, :]) * K + t + k[:, None]).to(tl.float32), acc)
    if NORM:
        acc *= (1.0 / tl.sqrt(ss / K + 1e-6))[:, None]
    tl.store(H + rows[:, None] * R + first + r[None, :], acc, mask=m[:, None])


@triton.jit
def _lora_add(y, H, B, rows, c, m, R):
    """y [rows, c] + H @ B.T, in 32 bits."""
    r = tl.arange(0, 32)
    for t in range(0, R, 32):
        y = tl.dot(tl.load(H + rows[:, None] * R + t + r[None, :], mask=m[:, None], other=0.0), tl.load(B + c[None, :] * R + t + r[:, None]).to(tl.float32), y)
    return y


@triton.jit
def _lora_out_k(H, B, Out, T, N, R, stride, BM: tl.constexpr, BN: tl.constexpr):
    """Out += H @ B.T, in place."""
    pid, nc = tl.program_id(0), N // BN
    rows, c = (pid // nc).to(tl.int64) * BM + tl.arange(0, BM), (pid % nc).to(tl.int64) * BN + tl.arange(0, BN)
    m, at = rows < T, Out + rows[:, None] * stride + c[None, :]
    y = _lora_add(tl.load(at, mask=m[:, None], other=0.0).to(tl.float32), H, B, rows, c, m, R)
    tl.store(at, y.to(tl.bfloat16), mask=m[:, None])


@triton.jit
def _up_lora_k(XQ, SX, W, SW, Hid, SH, H1, B1, A2, Part, T, nr, R1, R2, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BAND: tl.constexpr):
    """_up_k with H1 @ B1.T added before the SwiGLU. Part [T, blocks, R2]: what each block gives to A2(the result), the input of the LoRA on the next matrix."""
    H: tl.constexpr = N // 2
    pr, blk = _tile(tl.program_id(0), nr, H // 256, BAND)
    r = pr.to(tl.int64) * BM + tl.arange(0, BM)
    blk = blk.to(tl.int64)
    c, k, m = tl.arange(0, 256), tl.arange(0, BK), r < T
    xp, wp = XQ + r[:, None] * K + k[None, :], W + (blk * 256 + c[None, :]) * K + k[:, None]
    g, u = tl.zeros((BM, 256), tl.int32), tl.zeros((BM, 256), tl.int32)
    for t in range(0, K, BK):
        a = tl.load(xp + t, mask=m[:, None], other=0)
        g = tl.dot(a, tl.load(wp + t), g, out_dtype=tl.int32)
        u = tl.dot(a, tl.load(wp + H * K + t), u, out_dtype=tl.int32)
    sx, sp = tl.load(SX + r, mask=m, other=0.0)[:, None], SW + blk * 256 + c
    gf = tl.minimum(_lora_add(g.to(tl.float32) * sx * tl.load(sp)[None, :], H1, B1, r, blk * 256 + c, m, R1), 7.0)
    uf = tl.clamp(_lora_add(u.to(tl.float32) * sx * tl.load(sp + H)[None, :], H1, B1, r, H + blk * 256 + c, m, R1), -7.0, 7.0)
    h = gf * tl.sigmoid(1.702 * gf) * (uf + 1.0)
    low, j = h.to(tl.bfloat16), tl.arange(0, 32)
    for t in range(0, R2, 32):
        p = tl.dot(low, tl.load(A2 + (t + j[None, :]) * H + blk * 256 + c[:, None]), out_dtype=tl.float32)
        tl.store(Part + (r[:, None] * (H // 256) + blk) * R2 + t + j[None, :], p, mask=m[:, None])
    h = _had(h, BM)
    s = tl.maximum(tl.max(tl.abs(h), axis=1), 1e-30) / 127.0
    tl.store(SH + r * (H // 256) + blk, s, mask=m)
    tl.store(Hid + r[:, None] * H + blk * 256 + c[None, :], libdevice.rint(h * (1.0 / s)[:, None]).to(tl.int8), mask=m[:, None])


@triton.jit
def _qk_lora_k(XQ, SX, W, SW, Norm, Rope, Out, S, H, B, T, n, R, HEADS: tl.constexpr, KEYS: tl.constexpr, K: tl.constexpr, CN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """_qk_k with H @ B.T added before the norm. One head of 128 features for BM tokens: multiply, RMS norm, rotary on the first 96 features (pairs d, d + 48),
    rotation against outliers, INT8. Queries get one scale per token, keys one per 128 tokens, in the layout of attn.cu."""
    pr, h = _tile(tl.program_id(0), tl.cdiv(T, BM), HEADS, CN)
    rows, c = pr.to(tl.int64) * BM + tl.arange(0, BM), tl.arange(0, 128)
    k, m = tl.arange(0, BK), rows < T
    acc = tl.zeros((BM, 128), tl.int32)
    xp, wp = XQ + rows[:, None] * K + k[None, :], W + (h.to(tl.int64) * 128 + c[None, :]) * K + k[:, None]
    for t in range(0, K, BK):
        acc = tl.dot(tl.load(xp + t, mask=m[:, None], other=0), tl.load(wp + t), acc, out_dtype=tl.int32)
    x = acc.to(tl.float32) * tl.load(SX + rows, mask=m, other=0.0)[:, None] * tl.load(SW + h * 128 + c)[None, :]
    x = _lora_add(x, H, B, rows, h.to(tl.int64) * 128 + c, m, R)
    x = x * (1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + 1e-6))[:, None] * tl.load(Norm + c)[None, :]
    low, turned = c < 48, c < 96
    p = tl.gather(x, tl.broadcast_to(tl.where(low, c + 48, tl.where(turned, c - 48, c))[None, :], (BM, 128)), 1)
    a = tl.where(low, c, c - 48)
    at = Rope + rows[:, None] * 96 + a[None, :]
    sin = tl.load(at, mask=m[:, None] & turned[None, :], other=0.0)
    cos = tl.load(at + 48, mask=m[:, None] & turned[None, :], other=1.0)
    x = _h128(x * cos + p * tl.where(low[None, :], -sin, sin), BM)
    x = tl.where(m[:, None], x, 0.0)
    if KEYS:
        if KEYS == 2:       # one scale for all keys, given
            s = tl.load(S + h)
            x = tl.minimum(tl.maximum(x, -127.0 * s), 127.0 * s)
        else:
            s = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-30) / 127.0
            tl.store(S + h * n + pr, s)
        i = tl.arange(0, BM)
        o = Out + (h.to(tl.int64) * n + pr) * 16384 + i[:, None] * 128 + ((c[None, :] >> 4) ^ (i[:, None] & 7)) * 16 + (c[None, :] & 15)
        tl.store(o, libdevice.rint(x * (1.0 / s)).to(tl.int8))
    else:
        s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30) / 127.0
        inside = rows < n * 128
        tl.store(S + h.to(tl.int64) * n * 128 + rows, s, mask=inside)
        tl.store(Out + (h.to(tl.int64) * n * 128 + rows[:, None]) * 128 + c[None, :], libdevice.rint(x * (1.0 / s)[:, None]).to(tl.int8), mask=inside[:, None])
