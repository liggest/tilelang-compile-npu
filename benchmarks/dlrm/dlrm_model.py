# Copyright (c) Facebook, Inc. and its affiliates.
# Adapted from facebookresearch/dlrm (dlrm_s_pytorch.py). MIT, see LICENSE.

"""Single-device DLRM model and input helpers.

    dense features --bot MLP--> x
    sparse indices --EmbeddingBag--> [e_1, ..., e_k]
    (x, e_1..e_k) --interaction (dot|cat)--> z
    z --top MLP--> p (sigmoid)  -> click probability

The forward is written to be torch.compile friendly: no data-dependent control
flow, no numpy, no tensor construction from Python lists inside forward.  The
dot-interaction index tensors are precomputed once in __init__ as buffers.
"""

import torch
import torch.nn as nn


def build_mlp(dims, final_act):
    """Build an MLP. Every Linear is followed by an activation; the last one is
    `final_act` (matches dlrm_s_pytorch.create_mlp: ReLU for the bottom MLP,
    Sigmoid for the top MLP)."""
    layers = []
    last = len(dims) - 2
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(final_act() if i == last else nn.ReLU())
    return nn.Sequential(*layers)


def top_input_dim(interaction_op, interaction_itself, num_embeddings, emb_dim):
    """First dimension of the top MLP, derived from the interaction op."""
    num_features = num_embeddings + 1
    if interaction_op == "dot":
        if interaction_itself:
            pairs = num_features * (num_features + 1) // 2
        else:
            pairs = num_features * (num_features - 1) // 2
        return emb_dim + pairs
    return num_features * emb_dim


class DLRM(nn.Module):
    def __init__(
        self,
        ln_emb,
        sparse_feature_size,
        mlp_bot,
        mlp_top,
        interaction_op="dot",
        interaction_itself=False,
        sparse_embeddings=False,
    ):
        super().__init__()
        self.interaction_op = interaction_op
        self.sparse_feature_size = sparse_feature_size

        self.bot_l = build_mlp(mlp_bot, nn.ReLU)
        self.top_l = build_mlp(mlp_top, nn.Sigmoid)

        self.emb_l = nn.ModuleList(
            nn.EmbeddingBag(
                n, sparse_feature_size, mode="sum", sparse=sparse_embeddings
            )
            for n in ln_emb
        )

        if interaction_op == "dot":
            assert mlp_bot[-1] == sparse_feature_size, (
                "dot interaction needs bot MLP output dim == sparse_feature_size"
            )
            num_features = 1 + len(ln_emb)
            offset = 0 if interaction_itself else -1
            li, lj = torch.tril_indices(num_features, num_features, offset=offset)
            self.register_buffer("li", li, persistent=False)
            self.register_buffer("lj", lj, persistent=False)
        elif interaction_op != "cat":
            raise ValueError("interaction_op must be 'dot' or 'cat'")

    def interact_features(self, x, ly):
        if self.interaction_op == "cat":
            return torch.cat([x] + ly, dim=1)
        batch_size = x.shape[0]
        t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)
        z = torch.bmm(t, t.transpose(1, 2))
        zflat = z[:, self.li, self.lj]
        return torch.cat([x, zflat], dim=1)

    def forward(self, dense_x, lS_o, lS_i):
        x = self.bot_l(dense_x)
        ly = [emb(lS_i[k], lS_o[k]) for k, emb in enumerate(self.emb_l)]
        z = self.interact_features(x, ly)
        return self.top_l(z)


def build_model(interaction_op, device="cpu"):
    ln_emb = [1000, 1200, 800, 2000]
    emb_dim = 16
    dense_in = 13
    mlp_bot = [dense_in, 64, 64, emb_dim]
    top_in = top_input_dim(interaction_op, False, len(ln_emb), emb_dim)
    mlp_top = [top_in, 64, 32, 1]
    model = DLRM(
        ln_emb,
        emb_dim,
        mlp_bot,
        mlp_top,
        interaction_op=interaction_op,
    ).to(device)
    return model, ln_emb, dense_in


def make_random_batch(
    batch_size, num_dense, ln_emb, num_indices_per_lookup, device, *, generator=None
):
    """Fixed-shape random inputs (stable shapes => no recompiles)."""
    dense_x = torch.randn(batch_size, num_dense, device=device, generator=generator)
    lS_o, lS_i = [], []
    for size in ln_emb:
        offsets = torch.arange(batch_size, device=device, dtype=torch.int64)
        offsets = offsets * num_indices_per_lookup
        idx = torch.randint(
            0,
            size,
            (batch_size, num_indices_per_lookup),
            device=device,
            dtype=torch.int64,
            generator=generator,
        )
        lS_o.append(offsets)
        lS_i.append(idx.reshape(-1))
    return dense_x, lS_o, lS_i
