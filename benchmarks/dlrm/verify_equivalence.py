"""Compare forward outputs and gradients with the original DLRM_Net on CPU."""

import argparse
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

from .dlrm_model import DLRM, make_random_batch, top_input_dim


def _stub_optional_deps():
    if importlib.util.find_spec("tensorboard") is None:
        tb = types.ModuleType("torch.utils.tensorboard")
        tb.SummaryWriter = object
        sys.modules["torch.utils.tensorboard"] = tb
    try:
        import sklearn.metrics  # noqa: F401
    except ImportError:
        sk = types.ModuleType("sklearn")
        sm = types.ModuleType("sklearn.metrics")
        for name in (
            "recall_score",
            "precision_score",
            "f1_score",
            "average_precision_score",
            "roc_auc_score",
            "accuracy_score",
        ):
            setattr(sm, name, None)
        sk.metrics = sm
        sys.modules["sklearn"] = sk
        sys.modules["sklearn.metrics"] = sm


@torch.no_grad()
def copy_weights(orig, new):
    new.bot_l.load_state_dict(orig.bot_l.state_dict())
    new.top_l.load_state_dict(orig.top_l.state_dict())
    assert len(new.emb_l) == len(orig.emb_l)
    for o, n in zip(orig.emb_l, new.emb_l, strict=True):
        n.weight.copy_(o.weight)


def compare_grads(orig, new):
    worst = 0.0
    for p1, p2 in zip(orig.bot_l.parameters(), new.bot_l.parameters(), strict=True):
        worst = max(worst, (p1.grad - p2.grad).abs().max().item())
    for p1, p2 in zip(orig.top_l.parameters(), new.top_l.parameters(), strict=True):
        worst = max(worst, (p1.grad - p2.grad).abs().max().item())
    for o, n in zip(orig.emb_l, new.emb_l, strict=True):
        go = o.weight.grad.to_dense() if o.weight.grad.is_sparse else o.weight.grad
        worst = max(worst, (go - n.weight.grad).abs().max().item())
    return worst


def check(orig_impl, interaction_op, interaction_itself):
    torch.manual_seed(0)
    np.random.seed(0)

    ln_emb = np.array([1000, 1200, 800, 2000])
    emb_dim = 16
    dense_in = 13
    ln_bot = np.array([dense_in, 64, 64, emb_dim])
    top_in = top_input_dim(interaction_op, interaction_itself, len(ln_emb), emb_dim)
    ln_top = np.array([top_in, 64, 32, 1])

    orig = orig_impl.DLRM_Net(
        emb_dim,
        ln_emb,
        ln_bot,
        ln_top,
        arch_interaction_op=interaction_op,
        arch_interaction_itself=interaction_itself,
        sigmoid_bot=-1,
        sigmoid_top=ln_top.size - 2,
        ndevices=-1,
        loss_function="bce",
    )
    new = DLRM(
        ln_emb.tolist(),
        emb_dim,
        ln_bot.tolist(),
        ln_top.tolist(),
        interaction_op=interaction_op,
        interaction_itself=interaction_itself,
        sparse_embeddings=False,
    )
    copy_weights(orig, new)

    dense_x, lS_o, lS_i = make_random_batch(
        batch_size=32,
        num_dense=dense_in,
        ln_emb=ln_emb.tolist(),
        num_indices_per_lookup=5,
        device=torch.device("cpu"),
    )

    orig_out = orig(dense_x, lS_o, lS_i)
    new_out = new(dense_x, lS_o, lS_i)
    fwd = (orig_out - new_out).abs().max().item()

    orig.zero_grad(set_to_none=True)
    new.zero_grad(set_to_none=True)
    orig_out.sum().backward()
    new_out.sum().backward()
    bwd = compare_grads(orig, new)

    ok = fwd < 1e-5 and bwd < 1e-5
    print(
        f"{interaction_op:3s} itself={str(interaction_itself):5s} "
        f"fwd_max_diff={fwd:.3e} grad_max_diff={bwd:.3e} -> {'OK' if ok else 'FAIL'}"
    )
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original-dir",
        type=Path,
        required=True,
        help="Path to a facebookresearch/dlrm checkout",
    )
    args = parser.parse_args()

    orig_dir = args.original_dir.resolve()
    if not (orig_dir / "dlrm_s_pytorch.py").is_file():
        parser.error(f"Missing dlrm_s_pytorch.py in {orig_dir}")
    sys.path.insert(0, str(orig_dir))

    _stub_optional_deps()
    orig_impl = importlib.import_module("dlrm_s_pytorch")

    results = [
        check(orig_impl, "dot", False),
        check(orig_impl, "dot", True),
        check(orig_impl, "cat", False),
    ]
    print("ALL OK" if all(results) else "MISMATCH")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
