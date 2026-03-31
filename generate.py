"""
generate.py — load a checkpoint and generate text.

Examples:
    python generate.py
    python generate.py --prompt "ROMEO:" --max_tokens 400 --temperature 0.9
    python generate.py --prompt "To be" --top_k 10 --temperature 0.5
    python generate.py --checkpoint checkpoints/my_model.pt
"""

import argparse, os
import torch
from config import Config
from minigpt import MiniGPT


def main():
    parser = argparse.ArgumentParser(description="Generate text with miniGPT")
    parser.add_argument("--checkpoint",  default="checkpoints/minigpt.pt")
    parser.add_argument("--prompt",      default="")
    parser.add_argument("--max_tokens",  type=int,   default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k",       type=int,   default=40)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        print("Train first:  python train.py --data data/input.txt")
        return

    ckpt = torch.load(args.checkpoint, map_location="cpu")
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

    prompt_ids = tok_encode(args.prompt) if args.prompt else [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long)

    print(f"─── Prompt ────────────────────\n{args.prompt}")
    print(f"─── Generated ─────────────────")
    out = model.generate(idx, args.max_tokens, args.temperature, args.top_k)
    print(tok_decode(out[0].tolist()))


if __name__ == "__main__":
    main()
