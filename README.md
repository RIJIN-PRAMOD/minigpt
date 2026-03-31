# miniGPT 🤖

A minimal GPT-style language model built **from scratch** in pure PyTorch.  
No internet required after setup. Runs on CPU. Built to learn — every line is commented.

```
step     0 | train 4.1732 | val 4.1719 |   0.4s
step   500 | train 2.4201 | val 2.4488 |  48.2s
step  1000 | train 2.1043 | val 2.1390 |  96.1s
step  5000 | train 1.6241 | val 1.7102 | 481.3s
```

---

## Features

- **Pure PyTorch** — no Hugging Face, no frameworks, no magic
- **Character-level tokenizer** — train on any plain `.txt` file
- **Full transformer** — multi-head self-attention, feed-forward, LayerNorm, residual connections
- **Causal (autoregressive) generation** — temperature + top-k sampling
- **CPU-friendly** — trains Shakespeare in ~8 min on a modern laptop

---

## Project Structure

```
minigpt/
├── minigpt.py          # Model, tokenizer, training loop, CLI
├── train.py            # Standalone training script with config flags
├── generate.py         # Standalone generation script
├── config.py           # All hyperparameters in one place
├── requirements.txt
├── data/
│   └── download.py     # Helper to fetch Shakespeare dataset
├── examples/
│   └── shakespeare_sample.txt   # Example output after 5000 steps
├── checkpoints/        # Saved model weights go here (git-ignored)
└── notebooks/
    └── walkthrough.ipynb        # Step-by-step explanation notebook
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/your-username/minigpt.git
cd minigpt
pip install -r requirements.txt
```

### 2. Get data

```bash
# Download tiny Shakespeare (~1MB, trains fast, great for learning)
python data/download.py

# Or use your own text file:
cp my_book.txt data/input.txt
```

### 3. Train

```bash
python minigpt.py train --data data/input.txt
```

Training prints loss + a sample every 500 steps. Checkpoint saved to `checkpoints/minigpt.pt`.

### 4. Generate

```bash
python minigpt.py generate --prompt "To be or not to be"
python minigpt.py generate --prompt "ROMEO:" --max_tokens 300 --temperature 0.9
```

---

## Configuration

Edit `config.py` (or pass flags) to change model size and training settings:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `context_len` | 128 | Tokens seen at once — more = richer context |
| `n_embed` | 128 | Embedding dimension — bigger = more capacity |
| `n_heads` | 4 | Attention heads — must divide `n_embed` |
| `n_layers` | 4 | Transformer blocks — deeper = more powerful |
| `max_steps` | 5000 | Training steps |
| `learning_rate` | 3e-4 | AdamW learning rate |

**Preset sizes:**

| Size | n_embed | n_heads | n_layers | Params | CPU train time |
|------|---------|---------|----------|--------|----------------|
| tiny | 64 | 2 | 2 | ~200K | ~2 min |
| small *(default)* | 128 | 4 | 4 | ~1.5M | ~8 min |
| medium | 256 | 8 | 6 | ~10M | ~45 min |

---

## Generation Options

| Flag | Default | Description |
|------|---------|-------------|
| `--prompt` | `""` | Starting text (can be empty) |
| `--max_tokens` | 200 | Number of tokens to generate |
| `--temperature` | 0.8 | `< 1` = focused, `> 1` = creative |
| `--top_k` | 40 | Sample only from top-k candidates |

---

## How It Works

Each token passes through the model like this:

```
Input tokens
     ↓
Token + Positional Embedding
     ↓
┌──────────────────────────┐
│  Transformer Block × N   │
│  ┌──────────────────┐    │
│  │ LayerNorm         │   │
│  │ Multi-Head Attn   │   │
│  │ + Residual        │   │
│  └──────────────────┘    │
│  ┌──────────────────┐    │
│  │ LayerNorm         │   │
│  │ Feed-Forward      │   │
│  │ + Residual        │   │
│  └──────────────────┘    │
└──────────────────────────┘
     ↓
LayerNorm → Linear head → Softmax
     ↓
Predicted next token
```

The key insight: **attention lets every token look at every other token** in the context window. The model learns *which* tokens to pay attention to by training on next-token prediction.

---

## Learning Path

If you want to go deeper after understanding this repo:

1. **This repo** — character-level GPT, ~200 lines of real code
2. [nanoGPT](https://github.com/karpathy/nanoGPT) — Andrej Karpathy's clean GPT-2 reimplementation
3. [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) — the original paper, line by line
4. [GPT-2 paper](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Language Models are Unsupervised Multitask Learners

---

## Requirements

- Python 3.10+
- PyTorch 2.0+ (CPU build is fine)

```
torch>=2.0.0
```

No GPU required. No internet required after `pip install`.

---

## License

MIT — use it, learn from it, break it, improve it.
