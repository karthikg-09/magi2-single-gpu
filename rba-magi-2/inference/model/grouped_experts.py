"""SM90 expert projections with device-resident segment boundaries."""

import torch
import triton
import triton.language as tl


@triton.jit
def _activate(projected, hidden, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = column < WIDTH
    base = projected + row * (2 * WIDTH) + column
    gate = tl.minimum(tl.load(base, mask, 0).to(tl.float32), 7.0)
    linear = tl.clamp(tl.load(base + WIDTH, mask, 0).to(tl.float32), -7.0, 7.0)
    value = gate * tl.sigmoid(1.702 * gate) * (linear + 1.0)
    tl.store(hidden + row * WIDTH + column, value, mask)


def _project(inputs, gate_up, down, ends):
    width = down.shape[-1]
    projected = torch._grouped_mm(inputs, gate_up.transpose(1, 2), offs=ends)
    hidden = inputs.new_empty((inputs.shape[0], width))
    _activate[(inputs.shape[0], triton.cdiv(width, 1024))](projected, hidden, width, 1024)
    del projected
    return torch._grouped_mm(hidden, down.transpose(1, 2), offs=ends)


@triton.jit
def _dispatch(head, order, inputs, inverse, stride, WIDTH: tl.constexpr, TOP: tl.constexpr,
              BLOCK: tl.constexpr):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)
    route = tl.load(order + row).to(tl.int64)
    token = route // TOP
    tl.store(inverse + route, row_i32)
    column = tl.arange(0, BLOCK)
    values = tl.load(head + token * stride + column, column < WIDTH, 0)
    tl.store(inputs + row * WIDTH + column, values, column < WIDTH)


@triton.jit
def _combine(outputs, inverse, probs, result, stride, WIDTH: tl.constexpr, TOP: tl.constexpr,
             BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for slot in tl.static_range(TOP):
        route = token * TOP + slot
        row = tl.load(inverse + route).to(tl.int64)
        weight = tl.load(probs + route)
        value = tl.load(outputs + row * WIDTH + column, column < WIDTH, 0)
        acc += value.to(tl.float32) * weight
    tl.store(result + token * stride + column, acc, column < WIDTH)


def grouped_experts(layer, heads, probs, ids):
    count = layer.num_experts
    experts = torch.arange(count, device=heads.device, dtype=torch.int32)
    result = heads.new_zeros(heads.shape)
    width = heads.shape[-1]
    routes = heads.shape[0] * layer.top_k
    inverse = torch.empty(routes, device=heads.device, dtype=torch.int32)
    inputs = heads.new_empty((routes, width))
    for head in range(min(layer.local_heads, layer.num_heads - layer.head_start)):
        sorted_ids, order = ids[head].flatten().int().sort(stable=True)
        ends = torch.searchsorted(sorted_ids, experts, right=True, out_int32=True)
        _dispatch[(routes,)](heads[:, head], order, inputs, inverse, heads.stride(0),
                             width, layer.top_k, triton.next_power_of_2(width))
        block = slice(head * count, (head + 1) * count)
        outputs = _project(inputs, layer.W_gate_up[block], layer.W_down[block], ends)
        _combine[(heads.shape[0], triton.cdiv(width, 512))](
            outputs, inverse, probs[head].contiguous(), result[:, head], result.stride(0),
            width, layer.top_k, 512, enable_fp_fusion=False,
        )
    return result
