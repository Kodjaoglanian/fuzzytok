#!/usr/bin/env python3
"""Generates the Jupyter notebook for the FuzzyTok benchmark."""

import json
import os

def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.split("\n")}

def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")],
        "outputs": [],
        "execution_count": None,
    }

# Read source files
base = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base, "fuzzytok", "fuzzy_triton.py"), "r") as f:
    triton_src = f.read()
with open(os.path.join(base, "fuzzytok", "tokenizer.py"), "r") as f:
    tokenizer_src = f.read()

# Fix imports in tokenizer to be local (no package)
tokenizer_src = tokenizer_src.replace(
    "from .fuzzy_triton import causal_dilated_conv1d",
    "# Imports already defined above\n# from fuzzy_triton import causal_dilated_conv1d"
)

cells = []

# ── Header ──
cells.append(md_cell(
    "# FuzzyTok: Comprehensive Benchmark on NVIDIA Tesla T4\n"
    "\n"
    "**Continuous and Dynamic Tokenization vs BPE**\n"
    "\n"
    "This notebook runs on an NVIDIA T4 GPU and compares:\n"
    "- **FuzzyTok**: Causal Dilated 1D Convolutions with custom Triton kernels\n"
    "- **BPE Baseline**: Static embeddings with a vocabulary lookup table\n"
    "\n"
    "Metrics: throughput (tok/s), latency, peak memory, autoregressive cross-entropy loss, and cosine similarity separation ratio.\n"
    "\n"
    "> **Runtime -> Change runtime type -> T4 GPU**"
))

# ── Cell 1: Setup ──
cells.append(md_cell("## 1. Setup & GPU Verification"))
cells.append(code_cell(
    "!nvidia-smi\n"
    "import torch\n"
    "print(f'PyTorch: {torch.__version__}')\n"
    "print(f'CUDA: {torch.version.cuda}')\n"
    "print(f'GPU: {torch.cuda.get_device_name(0)}')\n"
    "print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')\n"
    "\n"
    "import triton\n"
    "print(f'Triton: {triton.__version__}')"
))

# ── Cell 2: Triton Kernels ──
cells.append(md_cell("## 2. OpenAI Triton Kernels — Causal Dilated 1D Convolution"))
cells.append(code_cell(triton_src))

# ── Cell 3: Tokenizer Module ──
cells.append(md_cell("## 3. FuzzyTokenizer — nn.Module"))
cells.append(code_cell(tokenizer_src))

# ── Cell 4: Comparison Baselines ──
cells.append(md_cell(
    "## 4. Comparison Baselines (PyTorch Conv1D, Transformer & LSTM)\n"
    "\n"
    "Parameter-matched baselines representing different sequence architectures for fair comparison."
))
bpe_code = (
    'import torch.nn as nn\n'
    'import torch.nn.functional as F\n'
    'import math\n'
    '\n'
    'class BPEBaseline(nn.Module):\n'
    '    # Baseline: static embedding + standard PyTorch causal conv1d (no Triton).\n'
    '    # Parameter capacity matched to FuzzyTok for a fair comparison.\n'
    '    def __init__(self, vocab_size=256, channels=128, latent_dim=256, num_blocks=2):\n'
    '        super().__init__()\n'
    '        self.embedding = nn.Embedding(vocab_size, channels)\n'
    '        self.embed_norm = nn.LayerNorm(channels)\n'
    '        layers = []\n'
    '        dilations = [1, 2, 4]\n'
    '        for _ in range(num_blocks):\n'
    '            for d in dilations:\n'
    '                pad = (3 - 1) * d\n'
    '                layers.append(nn.Conv1d(channels, channels, 3, padding=pad, dilation=d))\n'
    '                layers.append(nn.GELU())\n'
    '        self.conv_stack = nn.ModuleList(layers)\n'
    '        self.final_norm = nn.LayerNorm(channels)\n'
    '        self.output_proj = nn.Linear(channels, latent_dim)\n'
    '        nn.init.normal_(self.embedding.weight, std=0.02)\n'
    '\n'
    '    def forward(self, x):\n'
    '        h = self.embed_norm(self.embedding(x))\n'
    '        h = h.transpose(1, 2)\n'
    '        residual = h\n'
    '        for i, layer in enumerate(self.conv_stack):\n'
    '            if isinstance(layer, nn.Conv1d):\n'
    '                h = layer(h)\n'
    '                h = h[:, :, :residual.shape[2]]\n'
    '            else:\n'
    '                h = layer(h)\n'
    '            if (i + 1) % 6 == 0:\n'
    '                h = h + residual\n'
    '                residual = h\n'
    '        h = h.transpose(1, 2)\n'
    '        h = self.final_norm(h)\n'
    '        return self.output_proj(h)\n'
    '\n'
    '    def encode_text(self, text, device=None):\n'
    '        if device is None:\n'
    '            device = next(self.parameters()).device\n'
    '        ids = list(text.encode("utf-8"))\n'
    '        t = torch.tensor([ids], dtype=torch.long, device=device)\n'
    '        return self.forward(t)\n'
    '\n'
    '    def count_parameters(self):\n'
    '        return sum(p.numel() for p in self.parameters() if p.requires_grad)\n'
    '\n'
    'class TransformerBaseline(nn.Module):\n'
    '    # Causal Self-Attention Baseline (GPT style) with matched parameter count.\n'
    '    def __init__(self, vocab_size=256, channels=128, latent_dim=256, num_layers=2, num_heads=4):\n'
    '        super().__init__()\n'
    '        self.embedding = nn.Embedding(vocab_size, channels)\n'
    '        self.embed_norm = nn.LayerNorm(channels)\n'
    '        self.pos_emb = nn.Parameter(torch.zeros(1, 2048, channels))\n'
    '        encoder_layer = nn.TransformerEncoderLayer(\n'
    '            d_model=channels,\n'
    '            nhead=num_heads,\n'
    '            dim_feedforward=channels * 2,\n'
    '            dropout=0.1,\n'
    '            activation="gelu",\n'
    '            batch_first=True\n'
    '        )\n'
    '        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)\n'
    '        self.final_norm = nn.LayerNorm(channels)\n'
    '        self.output_proj = nn.Linear(channels, latent_dim)\n'
    '\n'
    '    def forward(self, x):\n'
    '        B, T = x.shape\n'
    '        h = self.embedding(x) + self.pos_emb[:, :T, :]\n'
    '        h = self.embed_norm(h)\n'
    '        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)\n'
    '        h = self.transformer(h, mask=mask)\n'
    '        h = self.final_norm(h)\n'
    '        return self.output_proj(h)\n'
    '\n'
    '    def encode_text(self, text, device=None):\n'
    '        if device is None:\n'
    '            device = next(self.parameters()).device\n'
    '        ids = list(text.encode("utf-8"))\n'
    '        t = torch.tensor([ids], dtype=torch.long, device=device)\n'
    '        return self.forward(t)\n'
    '\n'
    '    def count_parameters(self):\n'
    '        return sum(p.numel() for p in self.parameters() if p.requires_grad)\n'
    '\n'
    'class LSTMBaseline(nn.Module):\n'
    '    # Standard causal recurrent baseline using LSTM.\n'
    '    def __init__(self, vocab_size=256, channels=128, latent_dim=256, num_layers=2):\n'
    '        super().__init__()\n'
    '        self.embedding = nn.Embedding(vocab_size, channels)\n'
    '        self.embed_norm = nn.LayerNorm(channels)\n'
    '        self.lstm = nn.LSTM(channels, channels, num_layers=num_layers, batch_first=True)\n'
    '        self.final_norm = nn.LayerNorm(channels)\n'
    '        self.output_proj = nn.Linear(channels, latent_dim)\n'
    '\n'
    '    def forward(self, x):\n'
    '        h = self.embed_norm(self.embedding(x))\n'
    '        h, _ = self.lstm(h)\n'
    '        h = self.final_norm(h)\n'
    '        return self.output_proj(h)\n'
    '\n'
    '    def encode_text(self, text, device=None):\n'
    '        if device is None:\n'
    '            device = next(self.parameters()).device\n'
    '        ids = list(text.encode("utf-8"))\n'
    '        t = torch.tensor([ids], dtype=torch.long, device=device)\n'
    '        return self.forward(t)\n'
    '\n'
    '    def count_parameters(self):\n'
    '        return sum(p.numel() for p in self.parameters() if p.requires_grad)\n'
    '\n'
    'print("Baselines BPE (Conv1D), Transformer, and LSTM defined successfully.")\n'
)
cells.append(code_cell(bpe_code))

# ── Cell 5: Benchmark Engine ──
cells.append(md_cell("## 5. Benchmark Engine"))
engine_code = '''import time

_CORPUS_LINES = [
    "Tokenization is a fundamental preprocessing step in natural language processing.",
    "Traditionally, algorithms like BPE are used to segment raw text into discrete tokens.",
    "FuzzyTok proposes a radically different approach: each character is mapped directly",
    "to a continuous and dynamic embedding that captures morphological context via",
    "causal dilated convolutions. The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump!",
    "Roots: prefixing, prefixation, prefix, prefixed, runner, running, runs, ran.",
    "Inflections: sing, sings, singing, sang, sung, singer, song, songs.",
    "Special characters: aeiou 0123456789 punctuation and symbols here.",
    "Derivational morphology is essential for deep semantic representations.",
]
CORPUS = "\\n".join(_CORPUS_LINES) * 5

def text_to_tensor(text, device):
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device)

def create_batches(data, batch_size, seq_len):
    total = data.shape[0]
    usable = total - seq_len - 1
    if usable < 1:
        inp = data[:seq_len].unsqueeze(0).expand(batch_size, -1)
        tgt = data[1:seq_len+1].unsqueeze(0).expand(batch_size, -1)
        return [(inp, tgt)]
    batches = []
    stride = max(1, usable // batch_size)
    n_batches = max(1, usable // (batch_size * stride))
    for bi in range(n_batches):
        inps, tgts = [], []
        for b in range(batch_size):
            s = ((bi * batch_size + b) * stride) % usable
            inp = data[s:s+seq_len]
            tgt = data[s+1:s+seq_len+1]
            if inp.shape[0] < seq_len:
                inp = F.pad(inp, (0, seq_len - inp.shape[0]))
                tgt = F.pad(tgt, (0, seq_len - tgt.shape[0]))
            inps.append(inp); tgts.append(tgt)
        batches.append((torch.stack(inps), torch.stack(tgts)))
    return batches

def benchmark_model(model, name, device, batch_size=32, seq_len=1024, warmup=10, iters=50):
    model.eval()
    x = torch.randint(0, 256, (batch_size, seq_len), device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.no_grad():
        for _ in range(iters):
            _ = model(x)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end)
    total_tok = batch_size * seq_len * iters
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(x)
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    return dict(name=name, throughput=total_tok/(ms/1000), latency_ms=ms/iters, peak_mem_mb=peak_mb, batch_size=batch_size, seq_len=seq_len)

def train_model(model, batches, epochs, lr, device, name="Model"):
    head = nn.Linear(model.output_proj.out_features, 256).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr*0.1)
    criterion = nn.CrossEntropyLoss()
    model.train(); head.train()
    losses = []
    t0 = time.time()
    for ep in range(epochs):
        ep_loss, n_tok = 0.0, 0
        for inp, tgt in batches:
            opt.zero_grad(set_to_none=True)
            emb = model(inp)
            logits = head(emb)
            ls = logits[:, :-1].contiguous().view(-1, 256)
            ts = tgt[:, :-1].contiguous().view(-1)
            loss = criterion(ls, ts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            nt = ts.numel()
            ep_loss += loss.item() * nt; n_tok += nt
        sched.step()
        avg = ep_loss / max(n_tok, 1)
        losses.append(avg)
        if (ep+1) % max(1, epochs//5) == 0 or ep == 0:
            ppl = math.exp(min(avg, 20))
            print(f"  [{name}] Epoch {ep+1:>3d}/{epochs} | Loss: {avg:.4f} | PPL: {ppl:.2f}")
    elapsed = time.time() - t0
    print(f"  [{name}] Training completed in {elapsed:.1f}s")
    return losses

print("Benchmark engine defined successfully.")
'''
cells.append(code_cell(engine_code))

# ── Cell 6: Create Models ──
cells.append(md_cell("## 6. Instantiate Models & Compare Parameter Counts"))
cells.append(code_cell(
r"""device = torch.device('cuda')

# Configuration tailored for T4 benchmarks
CHANNELS = 256
LATENT_DIM = 512
NUM_BLOCKS = 3
BATCH_SIZE = 32
SEQ_LEN = 1024
EPOCHS = 40
LR = 3e-4

fuzzy = FuzzyTokenizer(
    vocab_size=256, channels=CHANNELS, latent_dim=LATENT_DIM,
    kernel_size=3, num_blocks=NUM_BLOCKS, dilations=(1, 2, 4), dropout=0.1
).to(device)

bpe = BPEBaseline(
    vocab_size=256, channels=CHANNELS, latent_dim=LATENT_DIM, num_blocks=NUM_BLOCKS
).to(device)

transformer = TransformerBaseline(
    vocab_size=256, channels=CHANNELS, latent_dim=LATENT_DIM, num_layers=2, num_heads=4
).to(device)

lstm = LSTMBaseline(
    vocab_size=256, channels=CHANNELS, latent_dim=LATENT_DIM, num_layers=2
).to(device)

print("="*70)
print(f"  FuzzyTok    — Parameters: {fuzzy.count_parameters():>10,}")
print(f"  BPE Conv1D  — Parameters: {bpe.count_parameters():>10,}")
print(f"  Transformer — Parameters: {transformer.count_parameters():>10,}")
print(f"  LSTM        — Parameters: {lstm.count_parameters():>10,}")
print(f"  Receptive field FuzzyTok: {fuzzy.get_receptive_field()} characters")
print(f"  Config: B={BATCH_SIZE}, T={SEQ_LEN}, C={CHANNELS}, D={LATENT_DIM}")
print("="*70)

# Quick forward pass validation
with torch.no_grad():
    test_x = torch.randint(0, 256, (2, 64), device=device)
    out_f = fuzzy(test_x)
    out_b = bpe(test_x)
    print(f"\n  FuzzyTok output shape: {list(out_f.shape)}")
    print(f"  BPE output shape:      {list(out_b.shape)}")
"""))

# ── Cell 7: Causality Check ──
cells.append(md_cell("## 7. Strict Causality Verification"))
cells.append(code_cell(
r"""fuzzy.eval() # Disable dropout to ensure deterministic outputs for causality check
print("Verifying temporal causality — FuzzyTok")
x = torch.randint(0, 256, (1, 64), device=device)
with torch.no_grad():
    e1 = fuzzy(x)
    x_mod = x.clone()
    x_mod[0, 32:] = torch.randint(0, 256, (32,), device=device)
    e2 = fuzzy(x_mod)
diff = (e1[0, :32] - e2[0, :32]).abs().max().item()
print(f"  Max diff in positions [0..31] after modifying inputs [32..63]: {diff:.2e}")
print(f"  Causality: {'VERIFIED' if diff < 1e-5 else 'FAILED'}")
"""))

# ── Cell 8: Training ──
cells.append(md_cell("## 8. Autoregressive Head-to-Head Training"))
cells.append(code_cell(
r"""data = text_to_tensor(CORPUS, device)
batches = create_batches(data, BATCH_SIZE, SEQ_LEN)
print(f"Corpus: {len(CORPUS)} characters → {data.shape[0]} bytes, {len(batches)} batches")
print(f"Config: B={BATCH_SIZE}, T={SEQ_LEN}, epochs={EPOCHS}\n")

print("─"*70)
print("  TRAINING FUZZYTOK")
print("─"*70)
fuzzy_losses = train_model(fuzzy, batches, EPOCHS, LR, device, "FuzzyTok")

print("\n" + "─"*70)
print("  TRAINING BPE BASELINE (CONV1D)")
print("─"*70)
bpe_losses = train_model(bpe, batches, EPOCHS, LR, device, "BPE Conv1D")

print("\n" + "─"*70)
print("  TRAINING TRANSFORMER BASELINE")
print("─"*70)
trans_losses = train_model(transformer, batches, EPOCHS, LR, device, "Transformer")

print("\n" + "─"*70)
print("  TRAINING LSTM BASELINE")
print("─"*70)
lstm_losses = train_model(lstm, batches, EPOCHS, LR, device, "LSTM       ")
"""))

# ── Cell 9: Loss Plot ──
cells.append(md_cell("## 9. Convergence Curves"))
cells.append(code_cell(
r"""import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.plot(fuzzy_losses, label='FuzzyTok (Triton)', linewidth=2, color='#6366f1')
ax.plot(bpe_losses, label='BPE Baseline (PyTorch Conv1D)', linewidth=2, color='#f43f5e', linestyle='--')
ax.plot(trans_losses, label='Transformer Baseline', linewidth=2, color='#10b981', linestyle='-.')
ax.plot(lstm_losses, label='LSTM Baseline', linewidth=2, color='#f59e0b', linestyle=':')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Loss (Cross-Entropy)', fontsize=12)
ax.set_title('Autoregressive Character Convergence', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

print(f"\nFuzzyTok    — Final Loss: {fuzzy_losses[-1]:.4f} | PPL: {math.exp(min(fuzzy_losses[-1],20)):.2f}")
print(f"BPE Conv1D  — Final Loss: {bpe_losses[-1]:.4f} | PPL: {math.exp(min(bpe_losses[-1],20)):.2f}")
print(f"Transformer — Final Loss: {trans_losses[-1]:.4f} | PPL: {math.exp(min(trans_losses[-1],20)):.2f}")
print(f"LSTM        — Final Loss: {lstm_losses[-1]:.4f} | PPL: {math.exp(min(lstm_losses[-1],20)):.2f}")
"""))

# ── Cell 10: Throughput Benchmark ──
cells.append(md_cell("## 10. Throughput Benchmark"))
cells.append(code_cell(
r"""configs = [
    (1, 128), (8, 256), (16, 512), (32, 1024), (64, 1024), (32, 2048), (64, 2048),
]

results_fuzzy = []
results_bpe = []
results_trans = []
results_lstm = []

print("="*100)
print(f"  {'Config':<12} │ {'FuzzyTok t/s':>13} │ {'BPE Conv t/s':>13} │ {'Transf t/s':>13} │ {'LSTM t/s':>13} │ {'Speedup'} (vs BPE)")
print("="*100)

for bs, sl in configs:
    try:
        torch.cuda.empty_cache()
        rf = benchmark_model(fuzzy, 'FuzzyTok', device, bs, sl)
        rb = benchmark_model(bpe, 'BPE', device, bs, sl)
        rt = benchmark_model(transformer, 'Transformer', device, bs, sl)
        rl = benchmark_model(lstm, 'LSTM', device, bs, sl)
        speedup = rf['throughput'] / max(rb['throughput'], 1)
        results_fuzzy.append(rf)
        results_bpe.append(rb)
        results_trans.append(rt)
        results_lstm.append(rl)
        print(f"  B={bs:<2d} T={sl:<4d}  │ {rf['throughput']:>11,.0f} │ {rb['throughput']:>11,.0f} │ {rt['throughput']:>11,.0f} │ {rl['throughput']:>11,.0f} │ {speedup:>6.2f}x")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"  B={bs:<2d} T={sl:<4d}  │ {'OOM':>11} │ {'---':>11} │ {'---':>11} │ {'---':>11} │ {'---':>6}")
"""))

# ── Cell 11: Throughput Chart ──
cells.append(md_cell("## 11. Throughput Chart"))
cells.append(code_cell(
r"""if results_fuzzy:
    labels = [f"B={r['batch_size']}\nT={r['seq_len']}" for r in results_fuzzy]
    ft = [r['throughput']/1e6 for r in results_fuzzy]
    bt = [r['throughput']/1e6 for r in results_bpe]
    tt = [r['throughput']/1e6 for r in results_trans]
    lt = [r['throughput']/1e6 for r in results_lstm]

    x = range(len(labels))
    w = 0.20
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar([i - 1.5*w for i in x], ft, w, label='FuzzyTok (Triton)', color='#6366f1')
    ax.bar([i - 0.5*w for i in x], bt, w, label='BPE Conv1D (PyTorch)', color='#f43f5e')
    ax.bar([i + 0.5*w for i in x], tt, w, label='Transformer (PyTorch)', color='#10b981')
    ax.bar([i + 1.5*w for i in x], lt, w, label='LSTM (PyTorch)', color='#f59e0b')
    ax.set_ylabel('Throughput (M tokens/s)', fontsize=12)
    ax.set_title('Comparative Throughput on NVIDIA Tesla T4', fontsize=14, fontweight='bold')
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    plt.show()
"""))

# ── Cell 12: Cosine Similarity ──
cells.append(md_cell("## 12. Radical Cosine Similarity Validation"))
cells.append(code_cell(
r"""fuzzy.eval(); bpe.eval(); transformer.eval(); lstm.eval()

# Evaluates morphological clustering of word roots
radical_groups = [
    ["prefixing", "prefixation", "prefix", "prefixed"],
    ["runner", "running", "runs", "ran"],
    ["sing", "singing", "singer", "songs"],
    ["working", "worker", "work", "worked"],
]
unrelated = [("prefixing", "singing"), ("runner", "work"), ("running", "prefix")]

def eval_radical_sim(model, name):
    intra, inter = [], []
    with torch.no_grad():
        for group in radical_groups:
            embs = []
            for w in group:
                e = model.encode_text(w, device=device).mean(dim=1)
                embs.append(F.normalize(e, p=2, dim=-1))
            for i in range(len(embs)):
                for j in range(i+1, len(embs)):
                    intra.append(F.cosine_similarity(embs[i], embs[j]).item())
        for w1, w2 in unrelated:
            e1 = F.normalize(model.encode_text(w1, device=device).mean(1), p=2, dim=-1)
            e2 = F.normalize(model.encode_text(w2, device=device).mean(1), p=2, dim=-1)
            inter.append(F.cosine_similarity(e1, e2).item())
    intra_m = sum(intra)/len(intra)
    inter_m = sum(inter)/len(inter)
    print(f"  [{name:<11}] Sim intra-radical: {intra_m:.6f} | inter-radical: {inter_m:.6f} | Ratio: {intra_m/max(inter_m, 1e-8):.4f}")
    return intra_m, inter_m

print("─"*85)
_ = eval_radical_sim(fuzzy, "FuzzyTok")
_ = eval_radical_sim(bpe, "BPE Conv1D")
_ = eval_radical_sim(transformer, "Transformer")
_ = eval_radical_sim(lstm, "LSTM")
print("─"*85)
"""))

# ── Cell 13: Memory Profile ──
cells.append(md_cell("## 13. VRAM Memory Profile"))
cells.append(code_cell(
r"""torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

configs_mem = [(8, 512), (16, 1024), (32, 1024), (32, 2048)]

print(f"  {'Config':<14} │ {'FuzzyTok MB':>12} │ {'BPE Conv MB':>12} │ {'Transf MB':>12} │ {'LSTM MB':>12} │ {'VRAM Saving (vs BPE)'}")
print("─"*95)

for bs, sl in configs_mem:
    try:
        x = torch.randint(0, 256, (bs, sl), device=device)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(): _ = fuzzy(x)
        fm = torch.cuda.max_memory_allocated() / 1024**2
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(): _ = bpe(x)
        bm = torch.cuda.max_memory_allocated() / 1024**2
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(): _ = transformer(x)
        tm = torch.cuda.max_memory_allocated() / 1024**2
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(): _ = lstm(x)
        lm = torch.cuda.max_memory_allocated() / 1024**2
        saving = (1 - fm/bm) * 100 if bm > 0 else 0
        print(f"  B={bs:<2d} T={sl:<5d}   │ {fm:>10.1f} │ {bm:>10.1f} │ {tm:>10.1f} │ {lm:>10.1f} │ {saving:>6.1f}%")
        del x; torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"  B={bs:<2d} T={sl:<4d}   │ OOM")
"""))

# ── Cell 14: Summary ──
cells.append(md_cell("## 14. Final Summary"))
cells.append(code_cell(
r"""print("\n" + "╔" + "═"*78 + "╗")
print("║" + "  COMPARATIVE BASELINES SUMMARY — TESLA T4".center(78) + "║")
print("╠" + "═"*78 + "╣")

fl = fuzzy_losses[-1] if fuzzy_losses else 0
bl = bpe_losses[-1] if bpe_losses else 0
tl = trans_losses[-1] if trans_losses else 0
ll = lstm_losses[-1] if lstm_losses else 0
print(f"║  Final Losses: FuzzyTok: {fl:.4f} | Conv1D: {bl:.4f} | Transf: {tl:.4f} | LSTM: {ll:.4f}{'':.<7}║")

if results_fuzzy and results_bpe:
    best_f = max(r['throughput'] for r in results_fuzzy)
    best_b = max(r['throughput'] for r in results_bpe)
    best_t = max(r['throughput'] for r in results_trans)
    best_l = max(r['throughput'] for r in results_lstm)
    print(f"║  Peak Throughput (M tok/s): FuzzyTok: {best_f/1e6:.2f} | Conv1D: {best_b/1e6:.2f} | Transf: {best_t/1e6:.2f}{'':.<9}║")

print(f"║  FuzzyTok parameters: {fuzzy.count_parameters():,}{'':.<52}║")
print(f"║  BPE Conv parameters: {bpe.count_parameters():,}{'':.<52}║")
print(f"║  Transformer params:  {transformer.count_parameters():,}{'':.<52}║")
print(f"║  LSTM parameters:     {lstm.count_parameters():,}{'':.<52}║")
print("╚" + "═"*78 + "╝")
print("\n✅ Benchmark completed successfully across all baselines!")
"""))

# ── Assemble notebook ──
notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {
            "provenance": [],
            "gpuType": "T4",
            "name": "FuzzyTok_T4_Benchmark.ipynb",
        },
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

out_path = os.path.join(base, "FuzzyTok_T4_Benchmark.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print(f"✅ Notebook generated: {out_path}")
print(f"   Cells: {len(cells)}")
