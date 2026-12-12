# Air KV <img src="assets/air-kv.svg" alt="Shared KV cache" width="28" />

```text
 █████╗ ██╗██████╗       ██╗  ██╗██╗   ██╗
██╔══██╗██║██╔══██╗      ██║ ██╔╝██║   ██║
███████║██║██████╔╝█████╗█████╔╝ ██║   ██║
██╔══██║██║██╔══██╗╚════╝██╔═██╗ ╚██╗ ██╔╝
██║  ██║██║██║  ██║      ██║  ██╗ ╚████╔╝
╚═╝  ╚═╝╚═╝╚═╝  ╚═╝      ╚═╝  ╚═╝  ╚═══╝
```

Experimental cross-layer KV cache sharing for dense Qwen3.5 on Apple Silicon.

![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)
![Metal](https://img.shields.io/badge/Apple%20Silicon-Metal-000000?logo=apple)
![Model](https://img.shields.io/badge/model-Qwen3.5%20dense-615CED)
[![License](https://img.shields.io/badge/license-MIT-blue)](llama.cpp/LICENSE)

Upstream base: [`8ea3a8cca`](https://github.com/ggml-org/llama.cpp/commit/8ea3a8cca4b68d767486c86d16d291d6884ffcd3)

---

## Benchmark

![WikiText-2 perplexity per KV map](assets/kv-map-ppl.svg)

WikiText-2 perplexity per KV map (one 4K chunk, FP16 K/V). Lower is better. The bigger the model, the better it holds up: at `first-4` the 0.8B is 4.7× its baseline, the 9B just 1.5×.

## Build and run

Run these commands from the `air-kv-llama.cpp/` repo root, not from the nested `llama.cpp/` source folder. The binaries go in `./build/bin/` and the local GGUF stays in `./gguf_models/`. You need CMake and the Xcode Command Line Tools.

```bash
cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel --target llama-cli llama-server llama-perplexity
```

Once the build finishes, run the model from that same repo root:

```bash
MODEL=./gguf_models/Qwen3.5-0.8B-Q4_K_M.gguf
MAP=0,0,2,2,4,4

build/bin/llama-cli -m "$MODEL" -ngl 99 --ctx-size 4096 \
  --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on \
  --no-context-shift --kv-map "$MAP" -n 256
```

- **Weights:** `Q4_K_M` comes from the GGUF file. It does not set the cache format.

- **K and V cache:** `q4_0` stores both keys and values in 4-bit quantized blocks. For FP16 KV, set both types to `f16`. Use the same GGUF. Quantized V requires Flash Attention in this build.

- **Context size:** `--ctx-size 4096` sets a 4,096-token window for the prompt, chat history, and output. `-n 256` limits each reply to 256 new tokens.

- **Context shifting:** `--context-shift` enables shifting on supported models. It drops old tokens to make room for new ones, but [this build does not support it for Qwen3.5's position encoding](llama.cpp/src/llama-kv-cache.cpp#L1244-L1252). Keep `--no-context-shift` for Qwen3.5. Use a shorter prompt, a larger context, or a new session.

Omit `--kv-map` for the baseline. Keep the other options the same when comparing maps.

For the 4B model, use the command below. Do not reuse the six-entry 0.8B map. The first load from an external drive can take several minutes.

```bash
./build/bin/llama-cli -m ./gguf_models/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 -c 4096 -ctk f16 -ctv f16 -fa on \
  --no-context-shift --reasoning off --kv-map 0,1,2,3,4,5,6,6 -n 256
```

---

## Choose a KV map

Map entries are zero-based **full-attention** layer indices, not physical transformer layer numbers. A producer points to itself. A consumer points to an earlier producer. DeltaNet layers do not appear in the map and still have their own state.

| Strategy | 0.8B / 2B (6 attention layers) | 4B / 9B (8 attention layers) |
|---|---|---|
| Independent | `0,1,2,3,4,5` (6 caches) | `0,1,2,3,4,5,6,7` (8 caches) |
| Single cache (global) | `0,0,0,0,0,0` (1 cache) | `0,0,0,0,0,0,0,0` (1 cache) |
| Pairs (tuples) | `0,0,2,2,4,4` (3 caches) | `0,0,2,2,4,4,6,6` (4 caches) |
| Triples | `0,0,0,3,3,3` (2 caches) | `0,0,0,3,3,3,6,6` (3 caches) |
| Quadruples | `0,0,0,0,4,4` (2 caches) | `0,0,0,0,4,4,4,4` (2 caches) |

```text
0.8B / 2B: A0-A5 are full-attention layers, in order.
The first layer in each group writes the cache. The others only read it.

Global   [A0 A1 A2 A3 A4 A5] --> KV 0

Triples  [A0 A1 A2]          --> KV 0
         [A3 A4 A5]          --> KV 3

Pairs    [A0 A1]             --> KV 0
         [A2 A3]             --> KV 2
         [A4 A5]             --> KV 4
```

These are examples, not fixed modes. Maps like `0,1,0,1,4,0` also work. Sharing can lower output quality. Fewer caches do not guarantee faster generation: every full-attention layer still runs attention.

---

## Serve, test, and measure

Start the server using the `MODEL` and `MAP` variables above:

```bash
build/bin/llama-server -m "$MODEL" -ngl 99 -c 4096 -np 1 \
  -ctk q4_0 -ctv q4_0 -fa on --no-context-shift --kv-map "$MAP" \
  --host 127.0.0.1 --port 8080
```

In another terminal:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the KV cache?"}],"max_tokens":32}'
```

Run the focused tests, which generate their own small GGUF:

```bash
cmake --build build --parallel --target test-arg-parser test-llama-archs test-llama-context test-kv-map
ctest --test-dir build --output-on-failure -R '^test-(kv-map|arg-parser|llama-context)$'
```

### KV sharing benchmark

From the repo root, build `llama-perplexity` if needed, then pass the path to your Qwen3.5-4B or 9B GGUF:

```bash
cmake --build build --parallel --target llama-perplexity
bash benchmark.sh ./gguf_models/Qwen3.5-4B-Q4_K_M.gguf
bash benchmark.sh ./gguf_models/Qwen3.5-9B-Q4_K_M.gguf
```

The script downloads WikiText-2 if needed. It compares the baseline with sharing the first 2, 3, 4, or 5 full-attention layers. Each run uses one chunk, a 4,096-token context, and FP16 K and V. The script prints the model path and saves the full output to `benchmarks/` (git-ignored).

Compare the `Final estimate: PPL` lines. Lower is better. This checks quality, not generation speed.

---

## How it works

1. [Context setup](llama.cpp/src/llama-context.cpp#L169-L224) reads the model's full-attention layers and converts the map to physical layer IDs. It rejects invalid indices, forward references, and incompatible cache shapes.
2. [Memory allocation](llama.cpp/src/llama-model.cpp#L3199-L3204) filters out consumers before creating the attention cache:

   ```cpp
   if (!cparams.kv_map.empty()) {
       filter_attn = [&](uint32_t il) {
           return il < cparams.kv_map.size() && cparams.kv_map[il] == int32_t(il);
       };
   }
   ```

3. [Qwen3.5 attention](llama.cpp/src/models/qwen35.cpp#L305-L328) builds Q, K, and V for producers. Consumers use only their own Q-plus-gate projection. Each consumer still applies its own [attention gate and output projection](llama.cpp/src/models/qwen35.cpp#L369-L385).
4. [The attention graph](llama.cpp/src/llama-graph.cpp#L3564-L3574) writes only when the layer made new K/V. All layers read the cache selected by `il_kv`:

   ```cpp
   if (k_cur) {
       const auto & k_idxs = inp->get_k_idxs();
       const auto & v_idxs = inp->get_v_idxs();

       ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
       ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
   }

   k = mctx_cur->get_k(ctx0, il_kv);
   v = mctx_cur->get_v(ctx0, il_kv);
   ```

**Limits:** `--kv-map` is for inference. It does not support speculative decoding, tensor split mode, or fused QKV weights on a consumer layer. Restore saved state only with the same map. Rebuild API clients against this fork because the context parameters changed.

**Verified on Apple M4:** Qwen3.5-0.8B and 4B generation and standalone perplexity checks. A live server chat request also passed on the 0.8B model with a 4K context, pair sharing, and Q8 KV. The 2B and 9B models and the full benchmark matrix are not yet tested.
