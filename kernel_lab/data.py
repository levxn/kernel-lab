"""Character-level tinyshakespeare dataset (downloaded once, then cached in ./data/)."""

import os
import urllib.request
from pathlib import Path

import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _cache_path():
    return Path(os.environ.get("KERNEL_LAB_DATA", "data")) / "tinyshakespeare.txt"


def load_text():
    path = _cache_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading tinyshakespeare to {path} ...")
        try:
            urllib.request.urlretrieve(URL, path)
        except Exception as e:  # network down, firewall, ...
            raise SystemExit(
                f"Could not download the dataset ({e}).\n"
                f"Download it manually from:\n  {URL}\nand save it as:\n  {path}"
            )
    return path.read_text()


class CharData:
    """Holds the encoded text, a train/val split, and random-batch sampling."""

    def __init__(self, val_fraction=0.1):
        text = load_text()
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        data = torch.tensor([self.stoi[c] for c in text], dtype=torch.int64)
        n_val = int(len(data) * val_fraction)
        self.train, self.val = data[:-n_val], data[-n_val:]

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def get_batch(self, split, batch_size, block_size, generator=None):
        """Return (x, y): x is (batch, block_size) token ids, y is x shifted by one position."""
        data = self.train if split == "train" else self.val
        starts = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
        x = torch.stack([data[s : s + block_size] for s in starts])
        y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts])
        return x, y
