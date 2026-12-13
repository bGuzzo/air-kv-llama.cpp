# Implementation

1. [Context setup](../llama.cpp/src/llama-context.cpp#L169-L224) reads the model's full-attention layers and converts the map to physical layer IDs. It rejects invalid indices, forward references, and incompatible cache shapes.

2. [Memory allocation](../llama.cpp/src/llama-model.cpp#L3199-L3204) filters out consumers before creating the attention cache:

   ```cpp
   if (!cparams.kv_map.empty()) {
       filter_attn = [&](uint32_t il) {
           return il < cparams.kv_map.size() && cparams.kv_map[il] == int32_t(il);
       };
   }
   ```

3. [Qwen3.5 attention](../llama.cpp/src/models/qwen35.cpp#L305-L328) builds Q, K, and V for producers. Consumers use only their own Q-plus-gate projection. Each consumer still applies its own [attention gate and output projection](../llama.cpp/src/models/qwen35.cpp#L369-L385).

4. [The attention graph](../llama.cpp/src/llama-graph.cpp#L3564-L3574) writes only when the layer made new K/V. All layers read the cache selected by `il_kv`:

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

---

**Limits:** `--kv-map` is for inference. It does not support speculative decoding, tensor split mode, or fused QKV weights on a consumer layer.

**Verified on Apple M4:** Qwen3.5-0.8B, 4B and 9B generation and standalone perplexity checks. 
