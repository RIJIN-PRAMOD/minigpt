"""
config.py — all hyperparameters in one place.
Import this in any script: from config import Config
"""
import torch


class Config:
    # ── Model ─────────────────────────────────
    vocab_size    = None      # auto-set from data
    context_len   = 128       # tokens per training window
    n_embed       = 128       # embedding / hidden dimension
    n_heads       = 4         # attention heads  (must divide n_embed)
    n_layers      = 4         # transformer blocks
    dropout       = 0.1       # dropout probability

    # ── Training ──────────────────────────────
    batch_size    = 32
    max_steps     = 5000
    eval_interval = 500       # how often to print loss + sample
    eval_steps    = 50        # batches averaged for each eval
    learning_rate = 3e-4
    grad_clip     = 1.0       # gradient clipping max norm

    # ── Paths ─────────────────────────────────
    checkpoint_dir  = "checkpoints"
    checkpoint_name = "minigpt.pt"

    # ── Device ────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Presets ───────────────────────────────
    @classmethod
    def tiny(cls):
        """~200K params — trains in ~2 min on CPU"""
        c = cls()
        c.n_embed, c.n_heads, c.n_layers = 64, 2, 2
        return c

    @classmethod
    def small(cls):
        """~1.5M params — trains in ~8 min on CPU (default)"""
        return cls()

    @classmethod
    def medium(cls):
        """~10M params — trains in ~45 min on CPU"""
        c = cls()
        c.n_embed, c.n_heads, c.n_layers = 256, 8, 6
        return c

    def __repr__(self):
        return (
            f"Config(context_len={self.context_len}, n_embed={self.n_embed}, "
            f"n_heads={self.n_heads}, n_layers={self.n_layers}, device={self.device})"
        )
