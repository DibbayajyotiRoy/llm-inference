# llm-inference

An LLM inference engine written in Rust, targeting the **Llama 3.1 8B** parameter model.

## Status

Early stage. Nothing runs inference yet. What exists today:

- `hardware` module: detects the active GPU and prints vendor, model, VRAM, load and temperature (via [`gfxinfo`](https://crates.io/crates/gfxinfo)). This is the first step toward sizing the model and KV cache against available VRAM.

## Goals

- Load Llama 3.1 8B weights
- Tokenizer
- Transformer forward pass (attention, RoPE, RMSNorm, SwiGLU)
- KV cache and token sampling
- Request batching
- GPU acceleration

## Run

```sh
cargo run
```
