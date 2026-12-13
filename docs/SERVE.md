# Serve With OpenCode

Run the server from the repo root. Qwen3.5-9B, first 4 attention layers shared:

```bash
build/bin/llama-server -m ./gguf_models/Qwen3.5-9B-Q4_K_M.gguf -a qwen3.5-9b \
  -ngl 99 -c 4096 -np 1 -ctk q4_0 -ctv q4_0 -fa on --no-context-shift \
  --kv-map 0,0,0,0,4,5,6,7 --host 127.0.0.1 --port 8080
```

Check the server:

```bash
curl -fsS http://127.0.0.1:8080/health
```

## OpenCode

Add this provider to `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "air-kv": {
      "name": "Air-KV",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1"
      },
      "models": {
        "qwen3.5-9b": {
          "name": "Qwen3.5 9B"
        }
      }
    }
  }
}
```

Restart OpenCode, then select `air-kv/qwen3.5-9b`.
