# Open LLMs used as rule proposers

All models are official Qwen2.5-Instruct GGUF files (Q4_K_M), run on CPU with
llama-cpp-python, greedy decoding (temperature 0), JSON output mode, n_ctx 8192, 2 threads.

| Model | File | SHA-256 | Source | License |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | qwen2.5-1.5b-instruct-q4_k_m.gguf | 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e | Qwen/Qwen2.5-1.5B-Instruct-GGUF | Apache-2.0 |
| Qwen2.5-3B-Instruct | qwen2.5-3b-instruct-q4_k_m.gguf | 626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d | Qwen/Qwen2.5-3B-Instruct-GGUF (rev 7dabda4d) | Qwen Research License |
| Qwen2.5-7B-Instruct | qwen2.5-7b-instruct-q4_k_m-0000{1,2}-of-00002.gguf | dfce12e3...0580db / 539cf93f...3d72a | Qwen/Qwen2.5-7B-Instruct-GGUF (rev bb5d59e0) | Apache-2.0 |

The checksums equal the LFS object ids published on the Hugging Face Hub.
Raw responses: `results/llm_responses_3b.jsonl`, `results/llm_responses_7b.jsonl`.
Larger models (14B, 32B) can be scored with `experiments/llm_kit/` on a free GPU.
