# D2MoE (`upfirst` Dynamic Neuron MoE) Support in Strata

This fork (`kotl1n/Strata`) extends upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) with native support for **D2MoE** (`Dense-to-MoE` using `upfirst` dynamic neuron routing + packed INT4 residual fill).

Unlike standard block-MoE conversions of dense models (which lose quality unless continued-pretrained on tens of billions of tokens), `upfirst` dynamically activates the top `~50%` individual FFN neurons per token using a calibrated rank-64 router and fills inactive neurons with a compact packed INT4 approximation — preserving **FP8/Q8-level intelligence** while streaming 30B+ models smoothly on consumer 8 GB+ VRAM GPUs.

## Quick Start

### 1. Install D2MoE runtime dependencies

The CLI commands (`info`, `chat`, `serve --plan`) use only Python's standard library. Running GPU inference and pulling from Hugging Face require:

```bash
pip install torch triton transformers numpy huggingface_hub
```

### 2. Pull a D2MoE model pack from Hugging Face

```bash
python3 terminal/strata.py d2moe pull kotl1nML/Muse-Glimmer-1.5-30B-Uncensored-D2MoE
```

Packs are stored by default under `~/.local/share/strata/models/d2moe/` (override with `STRATA_D2MOE_DIR` or `--dir`).

### 3. Inspect a pack

```bash
python3 terminal/strata.py d2moe info ~/.local/share/strata/models/d2moe/kotl1nML--Muse-Glimmer-1.5-30B-Uncensored-D2MoE
```

### 4. Serve over OpenAI-compatible HTTP SSE

```bash
python3 terminal/strata.py d2moe serve kotl1nML/Muse-Glimmer-1.5-30B-Uncensored-D2MoE \
  --active 0.50 \
  --ctx 8000 \
  --ram-cache-gb 3.0 \
  --port 8080
```

Endpoints exposed:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE & non-streaming, OpenAI-compatible)

### 5. Interactive Terminal Chat

```bash
python3 terminal/strata.py d2moe chat --url http://127.0.0.1:8080
```

## Architecture & Streaming Layout

- **GPU VRAM (~6.8 GB at `ctx=8000`):** all 52 per-channel INT8 attention layers, INT8 `lm_head`, KV cache, all 52 rank-64 `upfirst` routers, and a single-layer FFN streaming workspace.
- **CPU RAM (~3.5 GB + `--ram-cache-gb`):** mmap'd INT8 `embed_tokens`, all 52 packed INT4 residual fill matrices (`down_t.i4`), 4K-aligned pinned double buffers for `O_DIRECT` NVMe DMA, and optional hot FFN RAM cache.
- **Triton GPU kernels (`terminal/serve/d2moe_engine.py`):**
  1. `up.i8` (100%) → Triton INT8 matvec → rank-64 `upfirst` dynamic neuron router
  2. `gate.i8` → Triton indexed INT8 dot on top active + cascade rows
  3. `down_t.i8` → Triton split-K indexed INT8 axpy on top active rows
  4. Inactive neurons → RAM-resident packed INT4 fill via Triton split-K kernel
- **C++ AVX-512 reference kernels (`engine/d2moe/`):** `neuronffn.cpp` and `blockffn.cpp` for CPU `upfirst` sparse FFN benchmarking (`2.20×` vs FP16 at 35% active).

## Verified Quality (Muse-Glimmer-1.5-30B-Uncensored)

| Configuration | Active FFN | KL vs BF16 | MMLU | GSM8K | ARC | LiveCodeBench v6 (FP8) |
|---|---:|---:|---:|---:|---:|---:|
| Dense BF16 / FP8 | 100.0% | 0.0000 / 0.0026 | 82.6% | 100.0% | 94.7% | 56.7% (34/60) |
| **D2MoE `upfirst-50`** | **51.4%** | **0.0065 – 0.0106** | **82.5%** | **100.0%** | **95.0%** | **63.3% (38/60)** |
| D2MoE `upfirst-26` | 26.1% | 0.0331 | 80.4% | 100.0% | 96.0% | — |
