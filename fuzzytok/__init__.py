"""
FuzzyTok: Continuous and Dynamic Tokenization via Causal Dilated 1D Convolutions
================================================================================

Replaces discrete BPE tokenization algorithms and static token tables.
Processes raw bytes/characters directly and maps them to dynamic latent embeddings
using a lightweight neural network accelerated by custom OpenAI Triton kernels.

Optimized for NVIDIA GPUs (Turing architecture or newer).
"""

__version__ = "0.1.0"

from .tokenizer import FuzzyTokenizer, CausalDilatedConv1d, ResidualCausalBlock

__all__ = [
    "FuzzyTokenizer",
    "CausalDilatedConv1d",
    "ResidualCausalBlock",
]
