# FuzzyTok: Continuous and Dynamic Autoregressive Tokenization

FuzzyTok is a vocabulary-free, continuous autoregressive tokenizer that processes raw UTF-8 bytes directly, bypassing traditional discrete tokenization algorithms like Byte Pair Encoding (BPE), WordPiece, or SentencePiece. By mapping character sequences into continuous, context-aware latent embeddings using 1D Causal Dilated Convolutions, FuzzyTok eliminates out-of-vocabulary (OOV) errors, reduces model parameter scaling overheads, and improves robustness against spelling errors.

To achieve production-grade training performance, FuzzyTok implements custom GPU kernels written in OpenAI Triton featuring 2D Channel Tiling, loop unrolling, and hardware-native Tensor Core arithmetic.

---

## Key Features

- **Continuous Latent Mapping**: Projects raw bytes into a dense vector space, avoiding the need for static subword vocabulary tables.
- **Causal Dilated Convolution Stack**: Captures multi-scale morphological context with a receptive field of up to 43 characters while strictly preventing future information leakage.
- **Optimized Triton Kernels**: Highly tuned forward and backward passes using 2D Channel Tiling and `tl.dot` matrix arithmetic, designed to prevent register spilling on GPUs like the NVIDIA Tesla T4.
- **Memory Efficiency**: Reduces VRAM footprint by up to 38.1% compared to PyTorch Conv1D and up to 95.7% compared to causal Transformers in long-context setups.

---

## Repository Structure

```text
├── docs/
│   ├── fuzzytok_paper.tex   # Academic paper source (LaTeX)
│   ├── ALGORITHM.md         # Detailed algorithmic breakdown and proofs
│   └── SOCIAL_POSTS.md      # Social media publication templates
├── fuzzytok/
│   ├── __init__.py          # Package entry point
│   ├── fuzzy_triton.py      # OpenAI Triton GPU kernels and autograd bindings
│   └── tokenizer.py         # PyTorch neural modules and training wrappers
├── FuzzyTok_T4_Benchmark.ipynb # Benchmark and visualization notebook
├── run_benchmark.py         # Standalone training and verification script
├── setup.py                 # Installation script
└── .gitignore               # Ignored build and cache files
```

---

## Installation

To install FuzzyTok in editable mode:

```bash
pip install -e .
```

### Requirements
- Python >= 3.9
- PyTorch >= 2.0 (with CUDA support)
- Triton >= 2.1
- NVIDIA GPU (Turing architecture SM >= 7.5 or newer recommended)

---

## Quick Start

```python
import torch
from fuzzytok import FuzzyTokenizer

# Initialize the tokenizer
tokenizer = FuzzyTokenizer(
    vocab_size=256,   # Maps raw byte values (0-255)
    channels=128,     # Convolutional feature dimension
    latent_dim=256    # Output embedding dimension
).cuda()

# Input tensor: Batch of token IDs representing raw bytes
char_ids = torch.randint(0, 256, (4, 512), device="cuda")

# Generate continuous embeddings
embeddings = tokenizer(char_ids)  # Shape: [4, 512, 256]
```

---

## Performance Summary (NVIDIA Tesla T4)

Below is a summary of the performance compared to equivalent baseline architectures trained for next-character prediction over 40 epochs:

| Metric | BPE Conv1D | Transformer | LSTM | FuzzyTok (Ours) |
| :--- | :---: | :---: | :---: | :---: |
| Trainable Parameters | 1,969,920 | 1,776,640 | 1,250,816 | 1,974,528 |
| **Final Cross-Entropy Loss** | 2.1257 | 2.4547 | 2.2320 | **0.4110** |
| **Final Perplexity (PPL)** | 8.38 | 11.64 | 9.32 | **1.51** |
| VRAM ($B=16, T=1024$) | 232.5 MB | 763.8 MB | 220.3 MB | **144.0 MB** |
| VRAM ($B=32, T=2048$) | 489.0 MB | 9,240.2 MB | 573.1 MB | **392.7 MB** |
| Radical Cos-Sim Ratio | 1.0917 | 1.0524 | **1.1186** | 1.1143 |
| Causality Verification | Verified | N/A | N/A | **Verified (0.00e+00 diff)** |

* **Throughput Optimization**: The custom channel-tiled Triton kernel achieves up to **4.46x throughput speedup** over naive Triton kernels by avoiding memory register spilling on Turing GPU architecture.
* **Causality**: The strict causal nature of FuzzyTok has been verified via delta analysis, showing absolute zero discrepancy in past representations when future inputs are altered.
