"""Generate rule proposals with larger open Qwen2.5 models on a free Kaggle GPU notebook.

Kaggle setup: Notebook -> Settings -> Accelerator "GPU T4 x2", Internet "On".
Upload prompts.jsonl (from this folder) as a Kaggle dataset or into /kaggle/working, then run:

    !pip install -q "vllm==0.6.3.post1"
    !python kaggle_generate.py --prompts /kaggle/working/prompts.jsonl

Each model runs in its own subprocess (so GPU memory is released) with greedy decoding and
the same system/user prompts as the 1.5B CPU run. Output: responses_<model>.jsonl, one line
per prompt with the raw text. Download these files and score them in the repository with
    python experiments/llm_kit/score_responses.py responses_*.jsonl
"""
import argparse
import json
import os
import subprocess
import sys
import time

MODELS = [
    ("Qwen/Qwen2.5-3B-Instruct", None),
    ("Qwen/Qwen2.5-7B-Instruct", None),
    ("Qwen/Qwen2.5-14B-Instruct-AWQ", "awq"),
    ("Qwen/Qwen2.5-32B-Instruct-AWQ", "awq"),
]


def run_model(model, quant, prompts_path, out_path, tp):
    from vllm import LLM, SamplingParams
    prompts = [json.loads(line) for line in open(prompts_path)]
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["id"] for line in open(out_path)}
    todo = [p for p in prompts if p["id"] not in done]
    if not todo:
        return
    llm = LLM(model=model, quantization=quant, dtype="half", tensor_parallel_size=tp,
              max_model_len=8192, gpu_memory_utilization=0.90, seed=0, enforce_eager=True)
    params = SamplingParams(temperature=0.0, max_tokens=1100, seed=0)
    msgs = [[{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}] for p in todo]
    t0 = time.time()
    outs = llm.chat(msgs, params, use_tqdm=True)
    secs = (time.time() - t0) / max(len(todo), 1)
    with open(out_path, "a") as f:
        for p, o in zip(todo, outs):
            f.write(json.dumps({"id": p["id"], "model": model, "text": o.outputs[0].text,
                                "completion_tokens": len(o.outputs[0].token_ids),
                                "seconds_per_prompt": secs}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="prompts.jsonl")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--models", nargs="*", default=[m for m, _ in MODELS])
    ap.add_argument("--worker", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    import torch
    tp = max(torch.cuda.device_count(), 1)
    if a.worker:
        model, quant = a.worker[0], (None if a.worker[1] == "none" else a.worker[1])
        out = os.path.join(a.outdir, "responses_" + model.split("/")[-1] + ".jsonl")
        run_model(model, quant, a.prompts, out, tp)
        return
    for model, quant in MODELS:
        if model not in a.models:
            continue
        print(f"=== {model}", flush=True)
        subprocess.run([sys.executable, __file__, "--prompts", a.prompts, "--outdir", a.outdir,
                        "--worker", model, quant or "none"], check=False)


if __name__ == "__main__":
    main()
