"""Attention heatmaps: which earlier characters does each attention head look at?

    python -m kernel_lab.viz --checkpoint results/checkpoint_<tag>.pt
    python -m kernel_lab.viz --checkpoint ... --layer 1 --text "To be, or not to be"

`train.py` also calls this at the end of every run. A trained model shows structure (heads that look
at the previous character, at spaces, at the start of a word...). The picture is always lower-triangular
because a character can only look backwards. An untrained model shows blurry, near-uniform rows.
"""

import argparse
import math
from pathlib import Path

import torch

DEFAULT_TEXT = "To be, or not to be, that is the question:"


@torch.no_grad()
def attention_weights(model, idx, layer=-1):
    """Causal attention probabilities of one layer: shape (n_head, T, T) for token ids idx (1, T)."""
    attn = model.blocks[layer].attn
    captured = {}
    hook = attn.qkv.register_forward_hook(lambda module, inputs, output: captured.update(qkv=output))
    was_training = model.training
    model.eval()
    try:
        model(idx)
    finally:
        hook.remove()
        model.train(was_training)

    qkv = captured["qkv"]
    B, T, C3 = qkv.shape
    C = C3 // 3
    q, k, _ = qkv.split(C, dim=2)
    q, k = (t.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2) for t in (q, k))
    scores = (q @ k.transpose(-2, -1)) * (C // attn.n_head) ** -0.5
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1)
    return torch.softmax(scores.masked_fill(future, float("-inf")).float(), dim=-1)[0]


def _tick_labels(text):
    return ["␣" if c == " " else "↵" if c == "\n" else c for c in text]


def save_attention_heatmap(model, data, device, path, text=DEFAULT_TEXT, layer=-1, title=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text = text[: model.cfg.block_size]
    ids = data.encode(text)
    text = "".join(data.itos[i] for i in ids)  # drop characters the model has never seen
    if len(ids) < 2:
        raise ValueError("the sample text needs at least 2 known characters")
    weights = attention_weights(model, torch.tensor([ids], device=device), layer).cpu()

    n_head = weights.shape[0]
    ncols = 2 if n_head >= 4 else n_head
    nrows = math.ceil(n_head / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.6 * nrows), squeeze=False)
    labels = _tick_labels(text)
    for h in range(nrows * ncols):
        ax = axes[h // ncols][h % ncols]
        if h >= n_head:
            ax.axis("off")
            continue
        ax.imshow(weights[h].numpy(), cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("attended-to character (key)")
        ax.set_ylabel("current character (query)")
        ax.set_title(f"head {h}", fontsize=10)
    layer_index = layer % len(model.blocks)
    fig.suptitle(f"Attention weights, layer {layer_index}   {title}".rstrip(), fontsize=12)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")
    return path


def main(argv=None):
    from kernel_lab.config import get_device
    from kernel_lab.data import CharData
    from kernel_lab.model import SwapGPT

    p = argparse.ArgumentParser(description="Draw attention heatmaps from a saved checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--layer", type=int, default=-1, help="which layer (default: the last one)")
    p.add_argument("--text", default=DEFAULT_TEXT)
    p.add_argument("--out", default="visualizations/attention_heatmap.png")
    p.add_argument("--title", default="", help="optional extra text for the figure title")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = get_device(args.device)
    # Our own checkpoint, so full unpickling is fine. Rebuilt with the naive backends: same weights,
    # works on any machine (the attention weights below do not depend on which backend trained the model).
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SwapGPT(ckpt["cfg"]).to(device)
    model.load_state_dict(ckpt["model"])
    save_attention_heatmap(model, CharData(), device, args.out, args.text, args.layer, title=args.title)


if __name__ == "__main__":
    main()
