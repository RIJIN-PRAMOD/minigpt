"""
miniGPT — a tiny GPT-style language model built from scratch.
Train it on any plain text file. No GPU needed.

Usage:
    python minigpt.py train --data data/input.txt
    python minigpt.py generate --prompt "Once upon a time"

Requirements:
    pip install torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse, os, time

# ─────────────────────────────────────────────
# 1. HYPERPARAMETERS
# ─────────────────────────────────────────────
class Config:
    vocab_size    = None          # set automatically from your data
    context_len   = 128
    n_embed       = 128
    n_heads       = 4
    n_layers      = 4
    dropout       = 0.1

    batch_size    = 32
    max_steps     = 5000
    eval_interval = 500
    eval_steps    = 50
    learning_rate = 3e-4

    device = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────
# 2. TOKENIZER (character-level)
# ─────────────────────────────────────────────
class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


# ─────────────────────────────────────────────
# 3. SELF-ATTENTION HEAD
# ─────────────────────────────────────────────
class AttentionHead(nn.Module):
    def __init__(self, cfg: Config, head_size: int):
        super().__init__()
        self.key   = nn.Linear(cfg.n_embed, head_size, bias=False)
        self.query = nn.Linear(cfg.n_embed, head_size, bias=False)
        self.value = nn.Linear(cfg.n_embed, head_size, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.context_len, cfg.context_len))
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        scale = k.shape[-1] ** -0.5
        attn = q @ k.transpose(-2, -1) * scale
        attn = attn.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        return attn @ v


# ─────────────────────────────────────────────
# 4. MULTI-HEAD ATTENTION
# ─────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        head_size = cfg.n_embed // cfg.n_heads
        self.heads   = nn.ModuleList([AttentionHead(cfg, head_size) for _ in range(cfg.n_heads)])
        self.proj    = nn.Linear(cfg.n_embed, cfg.n_embed)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


# ─────────────────────────────────────────────
# 5. FEED-FORWARD NETWORK
# ─────────────────────────────────────────────
class FeedForward(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embed, 4 * cfg.n_embed),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embed, cfg.n_embed),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# 6. TRANSFORMER BLOCK
# ─────────────────────────────────────────────
class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.attn = MultiHeadAttention(cfg)
        self.ff   = FeedForward(cfg)
        self.ln1  = nn.LayerNorm(cfg.n_embed)
        self.ln2  = nn.LayerNorm(cfg.n_embed)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


# ─────────────────────────────────────────────
# 7. FULL GPT MODEL
# ─────────────────────────────────────────────
class MiniGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.n_embed)
        self.pos_embed   = nn.Embedding(cfg.context_len, cfg.n_embed)
        self.blocks      = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f        = nn.LayerNorm(cfg.n_embed)
        self.lm_head     = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok    = self.token_embed(idx)
        pos    = self.pos_embed(torch.arange(T, device=idx.device))
        x      = tok + pos
        x      = self.blocks(x)
        x      = self.ln_f(x)
        logits = self.lm_head(x)
        loss   = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
        for _ in range(max_new_tokens):
            ctx    = idx[:, -self.cfg.context_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vals[:, -1:]] = float("-inf")
            probs    = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat([idx, next_tok], dim=1)
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────
# 8. TRAINING HELPERS
# ─────────────────────────────────────────────
def get_batch(data: torch.Tensor, cfg: Config):
    ix = torch.randint(len(data) - cfg.context_len, (cfg.batch_size,))
    x  = torch.stack([data[i:i + cfg.context_len]         for i in ix])
    y  = torch.stack([data[i + 1:i + cfg.context_len + 1] for i in ix])
    return x.to(cfg.device), y.to(cfg.device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg: Config):
    model.eval()
    results = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = [model(*get_batch(data, cfg))[1].item() for _ in range(cfg.eval_steps)]
        results[split] = sum(losses) / len(losses)
    model.train()
    return results


def train(data_path: str):
    cfg = Config()
    with open(data_path, encoding="utf-8") as f:
        text = f.read()
    print(f"Dataset: {len(text):,} characters")

    tok = CharTokenizer(text)
    cfg.vocab_size = tok.vocab_size
    print(f"Vocabulary: {tok.vocab_size} unique characters")

    data   = torch.tensor(tok.encode(text), dtype=torch.long)
    split  = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    model = MiniGPT(cfg).to(cfg.device)
    print(f"Parameters: {model.num_params():,}  |  Device: {cfg.device}")

    optim = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    t0    = time.time()

    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_interval == 0:
            losses  = estimate_loss(model, train_data, val_data, cfg)
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed:.1f}s")
            ctx    = torch.zeros((1, 1), dtype=torch.long, device=cfg.device)
            sample = tok.decode(model.generate(ctx, max_new_tokens=80, temperature=0.8, top_k=40)[0].tolist())
            print(f"  » {repr(sample[:100])}\n")

        x, y = get_batch(train_data, cfg)
        _, loss = model(x, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "vocab": tok.stoi, "cfg": vars(cfg)},
               "checkpoints/minigpt.pt")
    print("Saved → checkpoints/minigpt.pt")


def generate_text(prompt: str, max_tokens: int = 200, temperature: float = 0.8, top_k: int = 40):
    path = "checkpoints/minigpt.pt"
    if not os.path.exists(path):
        print("No checkpoint found. Train first:  python minigpt.py train --data data/input.txt")
        return
    ckpt = torch.load(path, map_location="cpu")
    cfg  = Config()
    for k, v in ckpt["cfg"].items():
        setattr(cfg, k, v)
    cfg.device = "cpu"

    stoi       = ckpt["vocab"]
    itos       = {i: c for c, i in stoi.items()}
    tok_encode = lambda s: [stoi[c] for c in s if c in stoi]
    tok_decode = lambda ids: "".join(itos[i] for i in ids)

    model = MiniGPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    idx = torch.tensor([tok_encode(prompt)], dtype=torch.long)
    out = model.generate(idx, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)
    print(tok_decode(out[0].tolist()))


# ─────────────────────────────────────────────
# 9. CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="miniGPT")
    sub = parser.add_subparsers(dest="cmd")

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--prompt",      default="")
    g.add_argument("--max_tokens",  type=int,   default=200)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top_k",       type=int,   default=40)

    args = parser.parse_args()
    if args.cmd == "train":
        train(args.data)
    elif args.cmd == "generate":
        generate_text(args.prompt, args.max_tokens, args.temperature, args.top_k)
    else:
        parser.print_help()
