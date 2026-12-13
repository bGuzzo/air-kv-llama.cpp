# Air-KV

```text
 █████╗ ██╗██████╗       ██╗  ██╗██╗   ██╗
██╔══██╗██║██╔══██╗      ██║ ██╔╝██║   ██║
███████║██║██████╔╝█████╗█████╔╝ ██║   ██║
██╔══██║██║██╔══██╗╚════╝██╔═██╗ ╚██╗ ██╔╝
██║  ██║██║██║  ██║      ██║  ██╗ ╚████╔╝
╚═╝  ╚═╝╚═╝╚═╝  ╚═╝      ╚═╝  ╚═╝  ╚═══╝
```

**Experimental** __cross-layer KV cache sharing__ for dense __Qwen3.5__ on __Apple Silicon__.

![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)
![Metal](https://img.shields.io/badge/Apple%20Silicon-Metal-000000?logo=apple)
![Model](https://img.shields.io/badge/model-Qwen3.5%20dense-615CED)
[![License](https://img.shields.io/badge/license-MIT-blue)](llama.cpp/LICENSE)

> Upstream base: [`8ea3a8cca`](https://github.com/ggml-org/llama.cpp/commit/8ea3a8cca4b68d767486c86d16d291d6884ffcd3)
>
> More: [__Serve with OpenCode__](docs/SERVE.md) - [__C++ implementation__](docs/CPP_IMPL.md)

---

## Benchmark

![WikiText-2 perplexity per KV map](assets/kv-map-ppl.svg)

WikiText-2 perplexity per KV map (one 4K chunk, FP16 K/V). Lower is better. The bigger the model, the better it holds up: at `first-4` the 0.8B is 4.7× its baseline, the 9B just 1.5×.

---

## Repository structure

```text
air-kv-llama.cpp/
├── llama.cpp/        the llama.cpp fork
├── src/              benchmark scripts
├── docs/             serve and implementation guides
├── assets/           images used by this README
└── README.md
```

## Build and run

Run these commands from the repo root, not from `llama.cpp/`. The binaries go to `./build/bin/`. You need CMake and the Xcode Command Line Tools.

```bash
# Build
cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel --target llama-cli llama-server llama-perplexity

# Run
MODEL=./gguf_models/Qwen3.5-9B-Q4_K_M.gguf
MAP=0,0,0,0,4,5,6,7 # First 4 layers shared

build/bin/llama-cli -m "$MODEL" -ngl 99 --ctx-size 4096 \
  --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on \
  --no-context-shift --kv-map "$MAP" -n 256
```

- **Weights:** `Q4_K_M` comes from the GGUF file. It does not set the cache format.

- **K and V cache:** `q4_0` stores both keys and values in 4-bit quantized blocks. For FP16 KV, set both types to `f16`. Use the same GGUF. Quantized V requires Flash Attention in this build.

- **Context size:** `--ctx-size 4096` sets a 4,096-token window for the prompt, chat history, and output. `-n 256` limits each reply to 256 new tokens.

- **Context shifting:** Keep `--no-context-shift` for Qwen3.5. Shifting does not work with its position encoding in this build. See [llama-kv-cache.cpp](llama.cpp/src/llama-kv-cache.cpp#L1244-L1252).

Omit `--kv-map` for the baseline. Keep the other options the same when comparing maps.

---

## Choose a KV map

Map entries are zero-based **full-attention** layer indices, not physical transformer layer numbers.
A producer points to itself. A consumer points to an earlier producer.
DeltaNet layers do not appear in the map and still have their own state.

| Strategy | 0.8B / 2B (6 attention layers) | 4B / 9B (8 attention layers) |
|---|---|---|
| Independent | `0,1,2,3,4,5` (6 caches) | `0,1,2,3,4,5,6,7` (8 caches) |
| Single cache (global) | `0,0,0,0,0,0` (1 cache) | `0,0,0,0,0,0,0,0` (1 cache) |
| Pairs (tuples) | `0,0,2,2,4,4` (3 caches) | `0,0,2,2,4,4,6,6` (4 caches) |
| Triples | `0,0,0,3,3,3` (2 caches) | `0,0,0,3,3,3,6,6` (3 caches) |
| Shallow Share | `0,0,0,0,4,5` (3 caches) | `0,0,0,0,4,5,6,7` (5 caches) |

These are examples, not fixed modes. Maps like `0,1,0,1,4,0` also work. Sharing can lower output quality. Fewer caches do not guarantee faster generation: every full-attention layer still runs attention.

---

## Benchmarking

From the repo root, build `llama-perplexity` if needed, then pass the path to your Qwen3.5-4B or 9B GGUF:

```bash
# Build
cmake --build build --parallel --target llama-perplexity

# Benchmarking
bash benchmark.sh ./gguf_models/Qwen3.5-4B-Q4_K_M.gguf
bash benchmark.sh ./gguf_models/Qwen3.5-9B-Q4_K_M.gguf
```

The script downloads WikiText-2 if needed. It compares the baseline with sharing the first 2, 3, 4, or 5 full-attention layers. Each run uses one chunk, a 4,096-token context, and FP16 K and V. The script prints the model path and saves the full output to `benchmarks/` (git-ignored).

