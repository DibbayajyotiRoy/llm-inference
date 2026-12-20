# llm-inference

**A Rust LLM serving engine** with paged KV cache, continuous batching and GPU-aware scheduling, built from the ground up and benchmarked against vLLM and llama.cpp.

The goal is to serve many users at once from one GPU, efficiently: high throughput, low time to first token, and no wasted VRAM. It runs the Llama architecture (Llama 3.2 1B for development, Llama 3.1 8B as the target) behind an OpenAI-compatible streaming API.

> **Status: early.** Inference does not run yet. See [Roadmap](#roadmap) for what works today.

## Build log

Each milestone is built on video.

1. [Reading GPU info in Rust with `gfxinfo`](https://youtu.be/jubDXsxBZM0)

---

## Why build this

Serving engines like [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang) cover hundreds of models and many hardware backends, which makes them large. The core ideas behind them are small: a paged KV cache, a scheduler that batches requests token by token, and careful GPU memory accounting.

This project implements those core ideas from scratch, for the Llama family plus one small MoE model on NVIDIA GPUs, in Rust with custom CUDA kernels. It goes deep rather than broad: one example of each major technique (custom kernels, quantization, MoE, each form of parallelism), measured properly. Every optimization lands with a benchmark showing what it changed.

## Architecture

```
            HTTP clients (OpenAI SDK, curl)
                         │
              ┌──────────▼──────────┐
              │   API server        │  Axum + Tokio
              │   /v1/chat/...      │  SSE streaming, cancellation, backpressure
              └──────────┬──────────┘
                         │ requests
              ┌──────────▼──────────┐
              │   Scheduler         │  continuous batching
              │                     │  prefill / decode split
              │                     │  admission by free KV blocks
              └──────────┬──────────┘
                         │ batch per step
   ┌─────────────────────▼─────────────────────┐
   │   Engine                                  │
   │   ┌───────────────┐  ┌─────────────────┐  │
   │   │ Model         │  │ KV cache        │  │
   │   │ Llama forward │  │ paged blocks,   │  │
   │   │ RoPE, GQA,    │  │ block tables,   │  │
   │   │ RMSNorm,      │  │ prefix sharing  │  │
   │   │ SwiGLU        │  │                 │  │
   │   └───────────────┘  └─────────────────┘  │
   │   Sampler: greedy, temperature, top-p     │
   └─────────────────────┬─────────────────────┘
                         │
              ┌──────────▼──────────┐
              │   Hardware layer    │  GPU discovery, VRAM budget,
              │                     │  utilization, temperature
              └─────────────────────┘
```

**Request lifecycle:** a request arrives, the prompt is tokenized, and the scheduler admits it once there are enough free KV blocks. Its prompt runs as a prefill, then it joins the running batch and decodes one token per step. Tokens stream back over SSE as they are generated, and the request's KV blocks are freed when it finishes or the client disconnects.

## Design

### Scheduler and model are separate

The scheduler decides; the model executes. Every step, the scheduler builds an immutable `BatchPlan` and hands it to a `Runner`:

```rust
trait Runner {
    fn forward(&mut self, plan: &BatchPlan) -> ForwardOutput;
}
```

A `BatchPlan` holds the token IDs to run, each request's KV block table, and the slots where new KV entries are written. The runner owns the weights, the kernels and the GPU memory, and makes no scheduling decisions.

Block tables are stored flat, as one array of block IDs plus per-request offsets (the CSR layout used for sparse matrices). The paged attention kernel reads that layout directly, so the scheduler and the kernels share a single format.

### The scheduler is tested without a GPU

Because the scheduler only talks to a `Runner`, a fake runner can stand in for the model. Tests drive thousands of simulated requests through admission, preemption, prefix reuse and cancellation, and check that every KV block is accounted for. These tests run in milliseconds on any machine.

### The GPU never waits for the scheduler

One batch is always in flight: while the GPU runs step N, the CPU plans step N+1.

### Scheduling rules

- A batch is either all prefill or all decode, never mixed. Waiting prefills run first; otherwise the running requests decode.
- An admitted request keeps its slot until it finishes, is cancelled, or is preempted.
- Admission estimates each request's output length, scaled by one tunable conservativeness factor.
- When there are no free KV blocks for the next step, the request with the least generated output is preempted: its blocks are freed and it is later recomputed from its token history.

### Prefix caching by hash

Each block-aligned prompt prefix is identified by a hash. Requests that share a prefix reuse the same blocks, and unused blocks are evicted least-recently-used first. This is simpler than a radix tree and is the approach vLLM's V1 engine also takes.

### Optional CPU tier for the KV cache

Evicted blocks can be kept in pinned CPU memory and copied back instead of recomputed. To avoid copying blocks nobody reuses, a block is written to CPU memory only after it has been reused on the GPU at least once. Copies run on a separate CUDA stream.

### Failures

A failed step is retried only when it provably never started on the GPU. Otherwise the engine marks itself failed and stops scheduling on the affected resources, so it never runs on corrupted KV state.

## Roadmap

Each milestone ends with a benchmark against the previous one.

### Milestone 1: one request, end to end
- [x] GPU discovery: vendor, model, VRAM, load, temperature (`src/hardware`)
- [ ] Load safetensors weights and the tokenizer
- [ ] Llama forward pass on GPU
- [ ] Naive KV cache (one contiguous buffer per request)
- [ ] Sampling: greedy, temperature, top-p
- [ ] CLI: prompt in, tokens out

### Milestone 2: serving
- [ ] OpenAI-compatible `/v1/chat/completions` and `/v1/completions`
- [ ] Token streaming over SSE
- [ ] Concurrent requests with static batching (baseline)
- [ ] Request cancellation on client disconnect
- [ ] Benchmark harness (see [Benchmarks](#benchmarks))

### Milestone 3: the core optimizations
- [ ] `BatchPlan` / `Runner` boundary, with a fake runner for GPU-free scheduler tests
- [ ] **Paged KV cache:** fixed-size blocks, flat (CSR) block tables, no fragmentation
- [ ] **Continuous batching:** requests join and leave the batch at every decode step
- [ ] **Chunked prefill:** long prompts are split into chunks instead of running as one huge step
- [ ] **Prefix caching:** hash-based, block-aligned, least-recently-used eviction
- [ ] **Preemption:** free the request with the least output, recompute it later from its tokens
- [ ] **Overlapped scheduling:** plan step N+1 while the GPU runs step N
- [ ] **CPU KV tier:** pinned host memory, written only for blocks already reused

### Milestone 4: custom CUDA kernels
- [ ] Tiled FlashAttention-style attention kernel, compared with a naive kernel
- [ ] Paged attention kernel that reads KV blocks through block tables
- [ ] Fused RMSNorm kernel
- [ ] Every kernel profiled with Nsight Compute: bandwidth reached as a share of the GPU's peak

### Milestone 5: quantization and faster decoding
- [ ] INT8 weight quantization
- [ ] INT4 W4A16 matmul kernel (fits Llama 3.1 8B in 8 GB VRAM)
- [ ] FP8 matmul on an Ada or Hopper GPU (rented: the RTX 3070 Ti has no FP8 tensor cores)
- [ ] Quality check per format: perplexity against the FP16 model
- [ ] Speculative decoding with a small draft model
- [ ] NVML metrics: per-process VRAM, SM utilization

### Milestone 6: Mixture of Experts
- [ ] One small MoE model alongside Llama
- [ ] Top-k router and grouped expert matmul kernel
- [ ] Expert load balancing measured per batch
- [ ] Expert parallelism across 2 GPUs

### Milestone 7: more than one GPU
- [ ] Tensor parallelism across 2 GPUs with NCCL
- [ ] Pipeline parallelism, measured against tensor parallelism
- [ ] **Prefill/decode disaggregation:** separate prefill and decode workers, with KV cache transfer between them
- [ ] Multiple engine workers behind a router
- [ ] Routing by free VRAM, queue depth and cached prefixes
- [ ] Worker health checks and failover

## Benchmarks

No results yet. Numbers are published only after they are measured.

**Method:** same model, same GPU, same prompt set, swept across concurrency levels. Each change is compared with the previous milestone and with vLLM and llama.cpp on the same hardware.

| Metric | Meaning |
|---|---|
| TTFT | Time to first token |
| TPOT | Time per output token after the first |
| Throughput | Output tokens per second, all requests combined |
| P50 / P95 / P99 latency | End-to-end request latency under load |
| Peak VRAM | Weights + KV cache + activations |
| Cost per 1M tokens | GPU hourly price ÷ measured throughput |

## Hardware

Developed on a laptop **NVIDIA GeForce RTX 3070 Ti (8 GB VRAM)**.

| Model | Weights | Fits in 8 GB? |
|---|---|---|
| Llama 3.2 1B | FP16 (~2.5 GB) | Yes, with plenty of room for KV cache |
| Llama 3.1 8B | FP16 (~16 GB) | No |
| Llama 3.1 8B | INT4 (~5 GB) | Yes, with a small KV cache budget |

Work that this GPU cannot do runs on rented cloud GPUs: FP8 (needs Ada or Hopper), larger MoE models, and everything with 2 or more GPUs (tensor, pipeline and expert parallelism, prefill/decode disaggregation). Code is written and tested locally first, then benchmarked in short cloud sessions.

## Getting started

Requires Rust (stable) and an NVIDIA GPU with a recent driver.

```sh
git clone <this repo>
cd llm-inference
cargo run
```

Today this prints the detected GPU:

```
GPU vendor: Nvidia
GPU model: NVIDIA GeForce RTX 3070 Ti Laptop GPU
GPU family: GeForce
GPU device ID: 614469854
Total VRAM: 8589934592 bytes
Used VRAM: 397737984 bytes
Load: 0%
Temperature: 64 C
```

## Project layout

```
src/
  main.rs            entry point
  hardware/          GPU discovery and VRAM budget
```

New modules (`model`, `kv_cache`, `scheduler`, `server`, `bench`) are added as their milestones start.

## Out of scope

To keep the engine focused, these are deliberately not planned: non-NVIDIA hardware (AMD ROCm, TPUs), model families beyond Llama and one MoE model, vision or audio models, training, dashboards, API keys, billing and Kubernetes deployment.

## References

- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (vLLM), SOSP 2023
- Yu et al., [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu) (continuous batching), OSDI 2022
- Leviathan et al., [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192), ICML 2023
- Dao et al., [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135), NeurIPS 2022
- Zhong et al., [*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving*](https://arxiv.org/abs/2401.09670), OSDI 2024
- Shoeybi et al., [*Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*](https://arxiv.org/abs/1909.08053) (tensor parallelism)
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm): a minimal vLLM in about 1,200 lines of Python
- [mistral.rs](https://github.com/EricLBuehler/mistral.rs) and [Candle](https://github.com/huggingface/candle): existing Rust inference work
- [Resin](https://github.com/ekzhang/resin): a Rust scheduler and KV cache kept separate from the model code; the source of the `BatchPlan` boundary, the preemption rule and the CPU-tier write policy above
