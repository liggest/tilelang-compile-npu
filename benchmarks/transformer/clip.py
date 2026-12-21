"""CLIP ViT-B/32 encoder on tokens or the full Transformers vision model on images."""

from torch import nn
from torch.nn import functional as F

from examples.pointwise import quick_gelu


class CLIPEncoderLayer(nn.Module):
    """Pre-LN self-attention and QuickGELU MLP, with separate Q/K/V projections."""

    def __init__(self, width=768, heads=12):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        x = self.norm1(tokens)
        shape = (batch, length, self.heads, width // self.heads)
        q = self.query(x).view(shape).transpose(1, 2)
        k = self.key(x).view(shape).transpose(1, 2)
        v = self.value(x).view(shape).transpose(1, 2)
        context = F.scaled_dot_product_attention(q, k, v)
        residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))
        hidden = self.fc1(self.norm2(residual))
        return residual + self.fc2(quick_gelu(hidden))


def clip_encoder(layers=12):
    """Build the encoder stack without a patch embedding or projection head."""
    return nn.Sequential(*(CLIPEncoderLayer() for _ in range(layers)))


def clip_vision_model(layers=12):
    """Build Hugging Face's original vision model locally, without downloading weights."""
    from transformers import CLIPVisionConfig, CLIPVisionModel

    config = CLIPVisionConfig(num_hidden_layers=layers, attn_implementation="sdpa")
    return CLIPVisionModel(config)
