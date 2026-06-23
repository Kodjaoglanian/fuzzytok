#!/usr/bin/env python3
"""
FuzzyTok — Benchmark & Comprehensive Validation
==============================================

Test and autoregressive training script that:
  1. Loads text on GPU.
  2. Trains FuzzyTokenizer with an autoregressive cross-entropy loss.
  3. Validates the cosine similarity of the generated vectors.
  4. Benchmarks throughput (tokens/second) and latency.

Usage:
    python run_benchmark.py
    python run_benchmark.py --epochs 50 --batch-size 16 --seq-len 512
    python run_benchmark.py --text-file corpus.txt

Requirements: NVIDIA GPU with CUDA support.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_TEXT = """
Tokenization is a fundamental preprocessing step in natural language processing.
Traditionally, algorithms like BPE (Byte Pair Encoding) are used to segment
raw text into discrete units called tokens. FuzzyTok proposes a radically
different approach: instead of segmenting text, each character is mapped directly
to a continuous and dynamic embedding that captures morphological context via
causal dilated convolutions.

The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor
jugs. How vexingly quick daft zebras jump! The five boxing wizards jump quickly.

Special characters: àáâãéêíóôõúç ÀÁÂÃÉÊÍÓÔÕÚÇ 0123456789 !@#$%^&*()
Similar roots: prefixing, prefixation, prefix, prefixed
Suffixes: runner, running, runs, ran, worker, working, works, worked
Inflections: sing, sings, singing, sang, sung, singer, song, songs
"""


# ============================================================================
# SIMPLE AUTOREGRESSIVE HEAD
# ============================================================================

class AutoregressiveHead(nn.Module):
    """
    Simple autoregressive head for tokenizer validation.

    Receives the latent embeddings from FuzzyTokenizer and predicts the next character.
    Uses a simple linear projection: [B, T, latent_dim] -> [B, T, vocab_size]

    Loss: Cross-Entropy between the prediction at time t and the actual character at t+1.
    """

    def __init__(self, latent_dim: int, vocab_size: int = 256) -> None:
        super().__init__()
        self.head = nn.Linear(latent_dim, vocab_size)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, embeddings: Tensor) -> Tensor:
        """
        Args:
            embeddings: [B, T, latent_dim]
        Returns:
            logits: [B, T, vocab_size]
        """
        return self.head(embeddings)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def text_to_tensor(text: str, device: torch.device) -> Tensor:
    """Converts UTF-8 text to a tensor of byte IDs on GPU."""
    byte_ids = list(text.encode("utf-8"))
    return torch.tensor(byte_ids, dtype=torch.long, device=device)


def create_batches(
    data: Tensor,
    batch_size: int,
    seq_len: int,
) -> List[Tuple[Tensor, Tensor]]:
    """
    Creates autoregressive training batches from a 1D sequence tensor.

    For each batch:
        input:  data[i : i + seq_len]
        target: data[i + 1 : i + seq_len + 1]

    Returns:
        List of (input, target) tuples, each with shape [batch_size, seq_len]
    """
    total_len = data.shape[0]
    usable_len = total_len - seq_len - 1

    if usable_len < batch_size:
        # If text is too short, use a single batch with overlap
        starts = torch.zeros(batch_size, dtype=torch.long)
        actual_seq = min(seq_len, total_len - 1)
        inputs = data[:actual_seq].unsqueeze(0).expand(batch_size, -1)
        targets = data[1 : actual_seq + 1].unsqueeze(0).expand(batch_size, -1)
        return [(inputs, targets)]

    batches: List[Tuple[Tensor, Tensor]] = []

    # Stride between samples to maximize coverage
    stride = max(1, usable_len // batch_size)

    num_batches = max(1, usable_len // (batch_size * stride))

    for batch_idx in range(num_batches):
        inputs_list = []
        targets_list = []

        for b in range(batch_size):
            start = (batch_idx * batch_size + b) * stride
            start = start % usable_len

            inp = data[start : start + seq_len]
            tgt = data[start + 1 : start + seq_len + 1]

            # Pad if necessary
            if inp.shape[0] < seq_len:
                pad_len = seq_len - inp.shape[0]
                inp = F.pad(inp, (0, pad_len), value=0)
                tgt = F.pad(tgt, (0, pad_len), value=0)

            inputs_list.append(inp)
            targets_list.append(tgt)

        batches.append((
            torch.stack(inputs_list),
            torch.stack(targets_list),
        ))

    return batches


def compute_cosine_stats(embeddings: Tensor) -> Dict[str, float]:
    """
    Computes cosine similarity statistics over the generated embeddings.

    Args:
        embeddings: [B, T, D]

    Returns:
        Dictionary containing similarity metrics.
    """
    flat = embeddings.reshape(-1, embeddings.shape[-1])

    # Normalize
    normed = F.normalize(flat, p=2, dim=-1)

    # Random sampling for efficiency (max 500 vectors)
    n = min(500, flat.shape[0])
    indices = torch.randperm(flat.shape[0], device=flat.device)[:n]
    sample = normed[indices]

    # Similarity matrix
    sim_matrix = torch.mm(sample, sample.t())

    # Remove self-similarity diagonal
    mask = ~torch.eye(n, dtype=torch.bool, device=flat.device)
    off_diag = sim_matrix[mask]

    return {
        "mean_cosine_sim": off_diag.mean().item(),
        "max_cosine_sim": off_diag.max().item(),
        "min_cosine_sim": off_diag.min().item(),
        "std_cosine_sim": off_diag.std().item(),
    }


def test_radical_similarity(
    tokenizer: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Tests cosine similarity between words sharing common morphological roots.
    Validates that the tokenizer captures semantic/morphological structure.
    """
    radical_groups = [
        ["prefixing", "prefixation", "prefix", "prefixed"],
        ["runner", "running", "runs", "ran"],
        ["sing", "singing", "singer", "songs"],
        ["working", "worker", "work", "worked"],
    ]

    unrelated_pairs = [
        ("prefixing", "singing"),
        ("runner", "work"),
        ("running", "prefix"),
    ]

    results: Dict[str, float] = {}

    with torch.no_grad():
        # Intra-group similarity (common roots -> high similarity expected)
        intra_sims = []
        for group in radical_groups:
            embeddings = []
            for word in group:
                emb = tokenizer.encode_text(word, device=device)  # [1, T, D]
                emb_mean = emb.mean(dim=1)  # [1, D]
                embeddings.append(F.normalize(emb_mean, p=2, dim=-1))

            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sim = F.cosine_similarity(embeddings[i], embeddings[j]).item()
                    intra_sims.append(sim)

        # Inter-group similarity (unrelated words -> lower similarity expected)
        inter_sims = []
        for w1, w2 in unrelated_pairs:
            e1 = tokenizer.encode_text(w1, device=device).mean(dim=1)
            e2 = tokenizer.encode_text(w2, device=device).mean(dim=1)
            e1 = F.normalize(e1, p=2, dim=-1)
            e2 = F.normalize(e2, p=2, dim=-1)
            sim = F.cosine_similarity(e1, e2).item()
            inter_sims.append(sim)

        results["intra_radical_mean_sim"] = (
            sum(intra_sims) / len(intra_sims) if intra_sims else 0.0
        )
        results["inter_radical_mean_sim"] = (
            sum(inter_sims) / len(inter_sims) if inter_sims else 0.0
        )
        results["separation_ratio"] = (
            results["intra_radical_mean_sim"] / max(results["inter_radical_mean_sim"], 1e-8)
        )

    return results


# ============================================================================
# PERFORMANCE BENCHMARK
# ============================================================================

def benchmark_throughput(
    tokenizer: nn.Module,
    device: torch.device,
    batch_size: int = 16,
    seq_len: int = 512,
    warmup_iters: int = 10,
    bench_iters: int = 50,
) -> Dict[str, float]:
    """
    Measures processing throughput (tokens/second) and latency.
    """
    tokenizer.eval()
    input_ids = torch.randint(0, 256, (batch_size, seq_len), device=device)

    # Warmup GPU cache and compile Triton kernels
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = tokenizer(input_ids)

    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    with torch.no_grad():
        for _ in range(bench_iters):
            _ = tokenizer(input_ids)
    end_event.record()

    torch.cuda.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)
    elapsed_s = elapsed_ms / 1000.0

    total_tokens = batch_size * seq_len * bench_iters
    throughput = total_tokens / elapsed_s
    latency_ms = elapsed_ms / bench_iters

    # Peak VRAM allocation
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = tokenizer(input_ids)
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return {
        "throughput_tokens_per_sec": throughput,
        "latency_ms": latency_ms,
        "peak_memory_mb": peak_mem_mb,
        "batch_size": batch_size,
        "seq_len": seq_len,
    }


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train(
    tokenizer: nn.Module,
    ar_head: AutoregressiveHead,
    batches: List[Tuple[Tensor, Tensor]],
    epochs: int,
    lr: float,
    device: torch.device,
) -> List[float]:
    """
    Executes standard autoregressive cross-entropy training.
    """
    params = list(tokenizer.parameters()) + list(ar_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.1
    )
    criterion = nn.CrossEntropyLoss()

    tokenizer.train()
    ar_head.train()

    loss_history: List[float] = []

    print("\n" + "=" * 72)
    print("  AUTOREGRESSIVE TRAINING LOOP")
    print("=" * 72)
    print(f"  Epochs: {epochs} | Batches/epoch: {len(batches)} | LR: {lr}")
    print(f"  Trainable Parameters: {sum(p.numel() for p in params):,}")
    print("=" * 72)

    for epoch in range(epochs):
        epoch_loss = 0.0
        num_tokens = 0

        for input_ids, target_ids in batches:
            optimizer.zero_grad(set_to_none=True)

            # Forward
            embeddings = tokenizer(input_ids)        # [B, T, latent_dim]
            logits = ar_head(embeddings)              # [B, T, vocab_size]

            # Autoregressive loss: shift inputs and outputs
            logits_shifted = logits[:, :-1, :].contiguous()
            targets_shifted = target_ids[:, :-1].contiguous()

            loss = criterion(
                logits_shifted.view(-1, logits_shifted.shape[-1]),
                targets_shifted.view(-1),
            )

            loss.backward()

            # Stability: Clip gradients
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)

            optimizer.step()

            batch_tokens = targets_shifted.numel()
            epoch_loss += loss.item() * batch_tokens
            num_tokens += batch_tokens

        scheduler.step()

        avg_loss = epoch_loss / max(num_tokens, 1)
        perplexity = math.exp(min(avg_loss, 20.0))
        loss_history.append(avg_loss)

        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"  Epoch {epoch + 1:>4d}/{epochs} │ "
                f"Loss: {avg_loss:.4f} │ "
                f"PPL: {perplexity:.2f} │ "
                f"LR: {current_lr:.6f}"
            )

    return loss_history


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FuzzyTok — Benchmark and Validation Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length")
    parser.add_argument("--channels", type=int, default=128, help="Internal hidden channels")
    parser.add_argument("--latent-dim", type=int, default=256, help="Output latent dimension")
    parser.add_argument("--num-blocks", type=int, default=2, help="Number of residual blocks")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--text-file", type=str, default=None, help="Optional text file corpus path")
    parser.add_argument("--no-train", action="store_true", help="Skip training phase")
    args = parser.parse_args()

    # Device Setup
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. FuzzyTok requires an NVIDIA GPU.")
        sys.exit(1)

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    print("\n" + "╔" + "═" * 70 + "╗")
    print("║" + "  FuzzyTok: Continuous and Dynamic Tokenizer".center(70) + "║")
    print("║" + "  Benchmark & Comprehensive Validation".center(70) + "║")
    print("╠" + "═" * 70 + "╣")
    print(f"║  GPU: {gpu_name:<62}║")
    print(f"║  VRAM: {gpu_mem:.1f} GB{'':.<60}║")
    print(f"║  PyTorch: {torch.__version__:<58}║")
    print(f"║  CUDA: {torch.version.cuda:<61}║")
    print("╚" + "═" * 70 + "╝")

    # Load Corpus
    if args.text_file:
        with open(args.text_file, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"\n  Corpus loaded from: {args.text_file} ({len(text)} characters)")
    else:
        text = DEFAULT_TEXT
        print(f"\n  Using default corpus ({len(text)} characters)")

    data = text_to_tensor(text, device)
    print(f"  Total UTF-8 bytes: {data.shape[0]}")
    print(f"  Effective vocabulary size: {data.unique().shape[0]} unique characters")

    # Instantiate Model
    from fuzzytok import FuzzyTokenizer

    tokenizer = FuzzyTokenizer(
        vocab_size=256,
        channels=args.channels,
        latent_dim=args.latent_dim,
        kernel_size=3,
        num_blocks=args.num_blocks,
        dilations=(1, 2, 4),
        dropout=0.1,
    ).to(device)

    ar_head = AutoregressiveHead(
        latent_dim=args.latent_dim,
        vocab_size=256,
    ).to(device)

    print(f"\n  FuzzyTokenizer Module:")
    print(f"    Internal channels: {args.channels}")
    print(f"    Latent dimension:  {args.latent_dim}")
    print(f"    Residual blocks:   {args.num_blocks}")
    print(f"    Receptive field:   {tokenizer.get_receptive_field()} characters")
    print(f"    Total parameters:  {tokenizer.count_parameters():,}")
    print(f"    AR head parameters: {sum(p.numel() for p in ar_head.parameters()):,}")

    # Forward Pass Validation
    print("\n" + "─" * 72)
    print("  FORWARD PASS VALIDATION")
    print("─" * 72)

    test_input = torch.randint(0, 256, (2, 64), device=device)

    with torch.no_grad():
        test_output = tokenizer(test_input)

    print(f"  Input shape:  {list(test_input.shape)} (int64)")
    print(f"  Output shape: {list(test_output.shape)} (float32)")
    print(f"  Output range: [{test_output.min().item():.4f}, {test_output.max().item():.4f}]")
    print(f"  Output mean:  {test_output.mean().item():.6f}")
    print(f"  Output std:   {test_output.std().item():.6f}")

    # Causal dependency validation: embedding[t] must be independent of inputs[t+1:]
    print("\n  Causality verification:")
    causal_input = torch.randint(0, 256, (1, 32), device=device)
    tokenizer.eval()
    with torch.no_grad():
        emb_original = tokenizer(causal_input)

        causal_modified = causal_input.clone()
        causal_modified[0, 16:] = torch.randint(0, 256, (16,), device=device)
        emb_modified = tokenizer(causal_modified)

    causal_diff = (emb_original[0, :16] - emb_modified[0, :16]).abs().max().item()
    print(f"    Max difference in positions [0..15] after changing [16..31]: {causal_diff:.2e}")
    print(f"    Temporal Causality: {'VERIFIED' if causal_diff < 1e-5 else 'FAILED'}")

    # Training Phase
    if not args.no_train:
        batches = create_batches(data, args.batch_size, args.seq_len)
        print(f"\n  Batches created: {len(batches)} × [{args.batch_size}, {args.seq_len}]")

        loss_history = train(
            tokenizer=tokenizer,
            ar_head=ar_head,
            batches=batches,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )

        if len(loss_history) >= 2:
            improvement = (loss_history[0] - loss_history[-1]) / loss_history[0] * 100
            print(f"\n  Initial Loss: {loss_history[0]:.4f}")
            print(f"  Final Loss:   {loss_history[-1]:.4f}")
            print(f"  Reduction:    {improvement:.1f}%")

    # Cosine Similarity Analysis
    print("\n" + "─" * 72)
    print("  COSINE SIMILARITY ANALYSIS")
    print("─" * 72)

    tokenizer.eval()

    with torch.no_grad():
        full_emb = tokenizer(data[:args.seq_len].unsqueeze(0))
    cos_stats = compute_cosine_stats(full_emb)

    print(f"  Mean similarity: {cos_stats['mean_cosine_sim']:.6f}")
    print(f"  Max similarity:  {cos_stats['max_cosine_sim']:.6f}")
    print(f"  Min similarity:  {cos_stats['min_cosine_sim']:.6f}")
    print(f"  Std deviation:   {cos_stats['std_cosine_sim']:.6f}")

    print("\n  Morphological root grouping test:")
    radical_stats = test_radical_similarity(tokenizer, device)
    print(f"    Intra-radical similarity (mean): {radical_stats['intra_radical_mean_sim']:.6f}")
    print(f"    Inter-radical similarity (mean): {radical_stats['inter_radical_mean_sim']:.6f}")
    print(f"    Separation ratio:                {radical_stats['separation_ratio']:.4f}")

    # Performance Benchmark
    print("\n" + "─" * 72)
    print("  PERFORMANCE BENCHMARK")
    print("─" * 72)

    for bs, sl in [(1, 128), (8, 256), (16, 512), (32, 1024)]:
        try:
            stats = benchmark_throughput(
                tokenizer, device,
                batch_size=bs, seq_len=sl,
                warmup_iters=5, bench_iters=30,
            )
            print(
                f"  B={bs:<3d} T={sl:<5d} │ "
                f"{stats['throughput_tokens_per_sec']:>12,.0f} tok/s │ "
                f"Latency: {stats['latency_ms']:.2f}ms │ "
                f"Memory: {stats['peak_memory_mb']:.0f}MB"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  B={bs:<3d} T={sl:<5d} │ Out of Memory (OOM)")
            torch.cuda.empty_cache()

    # Final Summary
    print("\n" + "╔" + "═" * 70 + "╗")
    print("║" + "  FINAL BENCHMARK SUMMARY".center(70) + "║")
    print("╠" + "═" * 70 + "╣")
    print(f"║  Model: FuzzyTokenizer v0.1{'':.<42}║")
    print(f"║  GPU: {gpu_name:<64}║")
    print(f"║  Parameters: {tokenizer.count_parameters():>10,}{'':.<47}║")
    print(f"║  Receptive field: {tokenizer.get_receptive_field():>3d} characters{'':.<46}║")
    if not args.no_train and loss_history:
        print(f"║  Final loss: {loss_history[-1]:>8.4f}{'':.<49}║")
    print(f"║  Intra-radical sim: {radical_stats['intra_radical_mean_sim']:>8.6f}{'':.<41}║")
    print(f"║  Separation ratio:  {radical_stats['separation_ratio']:>8.4f}{'':.<41}║")
    print("╚" + "═" * 70 + "╝")

    print("\n  FuzzyTok benchmark completed successfully.\n")


if __name__ == "__main__":
    main()
