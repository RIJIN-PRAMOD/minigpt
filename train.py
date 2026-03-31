"""
train.py — standalone training script.
Supports preset model sizes via --size flag.

Examples:
    python train.py --data data/input.txt
    python train.py --data data/input.txt --size medium --steps 10000
    python train.py --data data/input.txt --size tiny   --steps 2000
"""

import argparse, os, time
import torch
from config import Config
from minigpt import MiniGPT, CharTokenizer, get_batch, estimate_loss


def main():
    parser = argparse.ArgumentParser(description="Train miniGPT")
    parser.add_argument("--data",  required=True,         help="Path to training text file")
    parser.add_argument("--size",  default="small",       choices=["tiny", "small", "medium"])
    parser.add_argument("--steps", type=int, default=None, help="Override max_steps")
    parser.add_argument("--lr",    type=float, default=None, help="Override learning rate")
    parser.add_argument("--out",   default=None,          help="Override checkpoint filename")
    args = parser.parse_args()

    # ── Config ──────────────────────────────
    cfg = getattr(Config, args.size)()
    if args.steps: cfg.max_steps     = args.steps
    if args.lr:    cfg.learning_rate = args.lr

    # ── Data ────────────────────────────────
    with open(args.data, encoding="utf-8") as f:
        text = f.read()

    tok = CharTokenizer(text)
    cfg.vocab_size = tok.vocab_size

    data  = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    print(f"Dataset : {len(text):,} chars | vocab {tok.vocab_size}")
    print(f"Config  : {cfg}")

    # ── Model ───────────────────────────────
    model = MiniGPT(cfg).to(cfg.device)
    print(f"Params  : {model.num_params():,} | device: {cfg.device}\n")

    optim = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    t0    = time.time()

    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_interval == 0:
            losses  = estimate_loss(model, train_data, val_data, cfg)
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed:.1f}s")
            ctx    = torch.zeros((1, 1), dtype=torch.long, device=cfg.device)
            sample = tok.decode(model.generate(ctx, 80, temperature=0.8, top_k=40)[0].tolist())
            print(f"  » {repr(sample[:100])}\n")

        x, y = get_batch(train_data, cfg)
        _, loss = model(x, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optim.step()

    # ── Save ────────────────────────────────
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    name = args.out or cfg.checkpoint_name
    path = os.path.join(cfg.checkpoint_dir, name)
    torch.save({"model_state": model.state_dict(), "vocab": tok.stoi, "cfg": vars(cfg)}, path)
    print(f"Saved → {path}")


if __name__ == "__main__":
    main()
