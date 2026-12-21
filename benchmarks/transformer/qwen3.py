"""One Qwen3-0.6B decoder layer for causal prefill, without a KV cache."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 1024
FFN_WIDTH = 3072
HEAD_DIM = 128
QUERY_HEADS = 16
KV_HEADS = 8
ROPE_THETA = 1_000_000
EPS = 1e-6


def prefill_inputs(length, *, generator, device, dtype=torch.float32):
    """Build token states and the RoPE tables shared by all decoder layers."""
    x = torch.randn(1, length, WIDTH, generator=generator)
    frequencies = ROPE_THETA ** (-torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
    angles = torch.outer(torch.arange(length).float(), frequencies)
    angles = torch.cat((angles, angles), dim=-1).view(1, length, 1, HEAD_DIM)
    allowed = torch.ones(length, length, dtype=torch.bool).tril()
    states = (x, angles.cos(), angles.sin())
    return (*(t.to(device=device, dtype=dtype) for t in states), allowed.to(device))


def rotary(x, cos, sin):
    if x.device.type == "npu":
        import torch_npu

        return torch_npu.npu_rotary_mul(x, cos, sin)
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        wide = x.float()
        inv = torch.rsqrt(wide.square().mean(-1, keepdim=True) + EPS)
        return (wide * inv).to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(WIDTH, QUERY_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(WIDTH, KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(WIDTH, KV_HEADS * HEAD_DIM, bias=False)
        self.q_norm = RMSNorm(HEAD_DIM)
        self.k_norm = RMSNorm(HEAD_DIM)
        self.o_proj = nn.Linear(QUERY_HEADS * HEAD_DIM, WIDTH, bias=False)

    def forward(self, x, cos, sin, allowed):
        shape = (*x.shape[:-1], -1, HEAD_DIM)
        q = self.q_norm(self.q_proj(x).view(shape))
        k = self.k_norm(self.k_proj(x).view(shape))
        v = self.v_proj(x).view(shape)
        context = F.scaled_dot_product_attention(
            rotary(q, cos, sin).transpose(1, 2),
            rotary(k, cos, sin).transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=allowed,
            enable_gqa=True,
        )
        return self.o_proj(context.transpose(1, 2).flatten(2))


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(WIDTH, FFN_WIDTH, bias=False)
        self.up_proj = nn.Linear(WIDTH, FFN_WIDTH, bias=False)
        self.down_proj = nn.Linear(FFN_WIDTH, WIDTH, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    """Parameter names match Transformers' Qwen3DecoderLayer for direct comparison."""

    def __init__(self):
        super().__init__()
        self.input_layernorm = RMSNorm(WIDTH)
        self.self_attn = Attention()
        self.post_attention_layernorm = RMSNorm(WIDTH)
        self.mlp = SwiGLU()

    def forward(self, x, cos, sin, allowed):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, allowed)
        return x + self.mlp(self.post_attention_layernorm(x))
