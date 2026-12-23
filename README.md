# Cipher decryption: Transformer vs Mamba vs DeltaNet vs a hybrid

This was an assignment for an Advanced NLP course. The task was to learn an
unknown cipher from (ciphertext, plaintext) pairs, with the models written without
libraries like `mamba_ssm`. I trained four models of about 6M parameters each and
compared them.

TLDR: none of them solve the cipher. The hybrid does best, but only
slightly better than DeltaNet.

The write-up is in [report.pdf](report.pdf) (it also covers the second half of the
assignment, on graph models).

## Results (test split)

| Model | Char acc (mean) | Char acc (pooled) | Word acc (mean) | Macro F1 | Mean edit distance | Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Transformer](results/transformer.json) | 41.63 | 17.55 | 23.17 | 2.64 | 732.92 | 6,327,552 |
| [Mamba](results/mamba.json) | 46.15 | 17.73 | 30.30 | 2.98 | 731.32 | 6,162,176 |
| [DeltaNet](results/deltanet.json) | 46.60 | 17.77 | 30.22 | 3.09 | 730.86 | 6,026,432 |
| [Hybrid](results/hybrid.json) | **47.34** | **17.78** | **31.43** | **3.11** | **730.79** | 6,104,000 |

Accuracies and F1 are percentages. "Mean" averages the per-line accuracy, "pooled"
divides all matches by all positions, so long lines count for more. Matching is
strictly by position.

| Model | Updates | Stopped because | Total hours | Train GiB per GPU | Test GiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Transformer | 23,617 | finished epoch | 0.84 | 0.318 | 0.215 |
| Mamba | 23,560 | time limit | 6.33 | 2.147 | 3.276 |
| DeltaNet | 23,618 | finished epoch | 6.23 | 0.865 | 0.339 |
| Hybrid | 23,618 | finished epoch | 5.18 | 2.077 | 0.434 |

Hours include evaluation, so they are not pure training time.

![test metrics](results/figures/test_metrics.png)

The pooled accuracy is barely above the "always predict a space" line.

## Ideas you might want to borrow

**Tagging instead of generating** ([data.py](cipher_decryption/data.py)). If you
remove 18 filler symbols from a training ciphertext, its length matches the
plaintext. So each input character gets one label: a plaintext character or BLANK.
No decoder and no EOS. This depends on that property of this cipher.

**Long inputs in chunks.** 512 new characters at a time plus 64 earlier ones as
context. The context is not scored. Sine/cosine position features use the position
in the whole line. The model state still resets between chunks.

**Triton kernel for the Mamba scan**
([triton_scan.py](cipher_decryption/triton_scan.py)). The recurrence
`h_t = a_t * h_{t-1} + x_t` as one kernel with a hand written backward, swapped into
the copied Mamba code on CUDA.

**Segmented scanning** ([mamba.py](cipher_decryption/mamba.py)). The sequence is
scanned in pieces of 256, carrying the state, with activation checkpointing.

**The hybrid** ([hybrid.py](cipher_decryption/hybrid.py)). Layers are
`M M D M M D M M D M M` (M = Mamba, D = DeltaNet). My guess was that Mamba is better
at filtering out noise and keeping track of position, and DeltaNet is better at
looking up something specific, so Mamba goes first to prepare the features. I wrote
that guess for an earlier setup where the model generated the plaintext one character
at a time, so these results don't really test it.

One detail: the copied Mamba code uses `B̄ = ΔB` and not the full zero-order hold
formula from the paper. (that is an approximation used by the author's own implementation too, linked below)

### Other figures

I made these separately. The numbers in them are not saved in any results file here
and the plotting code is not included.

- [accuracy by position in the line](results/figures/position_accuracy.png)
- [character frequencies and what you get with no cipher information](results/figures/char_frequency_floor.png)
- [FLOPs per token against sequence length](results/figures/scaling.png)
- [Triton scan speed-up](results/figures/triton_speedup.png)

## Layout

```
cipher_decryption/   models, data, training, inference
  vendor/            copied Mamba and DeltaNet code with licenses
configs/             one yaml per model
results/             one json per model, plus figures
tests/               small smoke tests
```

## Running it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14. The lock file pins torch
2.14.1 with CUDA 12.6. Run everything from the repo root.

```bash
uv sync
uv run python -m pytest tests
```

Decrypt your own file (JSONL with `id` and `ciphertext`). The checkpoint is
downloaded from Hugging Face:

```bash
uv run python -m cipher_decryption.infer --model hybrid --input my_lines.jsonl
```

Evaluate on a split (needs the data, see below):

```bash
uv run python -m cipher_decryption.infer --model hybrid --split test --evaluate
```

Train, on one GPU or several:

```bash
uv run python -m cipher_decryption.train --model hybrid
uv run torchrun --nproc-per-node=4 -m cipher_decryption.train --model hybrid
uv run python -m cipher_decryption.train --model hybrid --resume
```

New checkpoints go to `models/`, predictions and metrics to `outputs/`. Nothing is
uploaded unless you set `training.upload_repo` in the config (that creates a public
Hugging Face repo). W&B logging is off unless you set `tracking.enabled`.

## Checkpoints

- [Transformer](https://huggingface.co/karma-skz/anlp-a3-transformer/tree/a5fa0784e90093a904aef3f1a2acd7b9709a35af)
- [Mamba](https://huggingface.co/karma-skz/anlp-a3-mamba/tree/e3e894895fd30f8977b5a9e76eaf11f9e9836f0e)
- [DeltaNet](https://huggingface.co/karma-skz/anlp-a3-deltanet/tree/2182569d5c825e8e023c114e2a35c652a6b14fc2)
- [Hybrid](https://huggingface.co/karma-skz/anlp-a3-hybrid/tree/da9bad52edf1653849875e65bbe5a15e4f509470)

The result files come from the code before I cleaned it up. The checkpoints above
load into the current code, but I did not re-run the full evaluation.

## Data

The dataset was handed out by the course so I'm not redistributing it, so it isn't here. The training split has 569,670 pairs, and the result files record a SHA-256 fingerprint of each split.

To use your own data, put it like this:

```
data/cipher/{train,validation,test}/cipher.jsonl    {"id": ..., "ciphertext": ...}
data/cipher/{train,validation,test}/cleaned.jsonl   {"id": ..., "text": ...}
```

The training code expects the lengths to match after removing the filler symbols
(`alignment_noise_symbols` in the config).

## Credits

- Mamba: [paper](https://arxiv.org/abs/2312.00752), code from
  [alxndrTL/mamba.py](https://github.com/alxndrTL/mamba.py) (MIT)
- DeltaNet: [paper](https://arxiv.org/abs/2406.06484), code from
  [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT)
- Details of what I copied: [SOURCES.md](cipher_decryption/vendor/SOURCES.md)
- The Transformer layers come from an earlier repo of mine.
