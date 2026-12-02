"""LLM proposes, VERDICT certifies: hold-out experiment with a free local LLM.

Model: Qwen2.5-1.5B-Instruct (Q4_K_M GGUF, Apache-2.0), run on CPU with
llama-cpp-python; no API key. SHA-256 of the GGUF file used in the paper:
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e (identical to
Qwen/Qwen2.5-1.5B-Instruct-GGUF). Decoding is greedy (temperature 0).

For each dataset, sample size and seed (same samples and same injected errors
as experiments/population_holdout_benchmark_v2.py) the LLM sees a profile of
the n sampled rows (type, min, max, distinct count, missing count, top values)
plus 15 example rows and proposes rules as JSON. We score
  * "LLM (accept all)"   every parsable rule,
  * "LLM + VERDICT"      the rules VERDICT certifies on the same n rows,
  * "Templates + LLM + VERDICT" VERDICT on the union of template and LLM candidates,
with the validity, false-alarm and injected-error metrics of the main benchmark.

Usage:
    pip install llama-cpp-python
    python experiments/llm_local_holdout.py --model /path/qwen2.5-1.5b-instruct-q4_k_m.gguf
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.profiler import profile_dataframe  # noqa: E402
from src.rule_generator import generate_rules  # noqa: E402
from src.verdict import certify_rules  # noqa: E402
from experiments.population_holdout_benchmark import HOLDOUT_CAP  # noqa: E402
from experiments.population_holdout_benchmark_v2 import (  # noqa: E402
    DATASETS, ERROR_ROWS, ROW_LEVEL, SINGLE, inject_errors, load, row_flags, valid_on)

SYSTEM = (
    "You are a data quality engineer. From a table profile and example rows, write validation rules "
    "that should hold for ALL future rows of this table, not only the rows shown. "
    "Return only JSON of the form {\"rules\": [...]}. Allowed rules:\n"
    "{\"rule_type\":\"range\",\"column\":C,\"params\":{\"min\":X,\"max\":Y}}\n"
    "{\"rule_type\":\"not_null\",\"column\":C}\n"
    "{\"rule_type\":\"positive\",\"column\":C}   (value >= 0)\n"
    "{\"rule_type\":\"domain\",\"column\":C,\"params\":{\"values\":[...]}}   (allowed categories)\n"
    "{\"rule_type\":\"unique\",\"column\":C}\n"
    "{\"rule_type\":\"correlation\",\"columns\":[A,B]}   (|correlation| >= 0.7)\n"
    "{\"rule_type\":\"functional_dependency\",\"columns\":[A,B]}   (A determines B)\n"
    "Use exact column names. Write between 10 and 20 rules. Output compact JSON only."
)


def profile_text(name, sample):
    cols = []
    for c in sample.columns:
        s = sample[c]
        entry = {"column": str(c), "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                 "distinct": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().any():
            entry["min"] = round(float(s.min()), 4)
            entry["max"] = round(float(s.max()), 4)
        if s.nunique() <= 12:
            entry["top_values"] = [str(v) for v in s.value_counts().index[:12]]
        cols.append(entry)
    rows = json.loads(sample.head(15).to_json(orient="records", date_format="iso"))
    return json.dumps({"table": name, "rows_profiled": int(len(sample)), "columns": cols,
                       "example_rows": rows}, separators=(",", ":"))


def executable(rule, df):
    """Drop rules whose type does not fit the column dtype (e.g. a numeric range on a string column).
    These cannot be evaluated on any data, so they are counted separately and never accepted."""
    num = lambda c: pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    t = rule["rule_type"]
    if t in ("range", "positive"):
        return num(rule["column"])
    if t == "correlation":
        return all(num(c) for c in rule["columns"])
    return True


def parse(text, columns):
    raw = []
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            raw = obj.get("rules", []) if isinstance(obj, dict) else []
        except json.JSONDecodeError:
            raw = []
    if not raw:
        # salvage complete rule objects from truncated or malformed output
        for frag in re.findall(r'\{[^{}]*"rule_type"[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', text):
            try:
                raw.append(json.loads(frag))
            except json.JSONDecodeError:
                pass
    cols = set(map(str, columns))
    out = []
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            continue
        t = r.get("rule_type")
        p = r.get("params") or {}
        rule = {"rule_id": f"llm_{i:03d}", "rule_type": t, "params": {}, "source": "llm"}
        try:
            if t in ("range", "not_null", "positive", "domain", "unique"):
                c = r.get("column")
                if c not in cols:
                    continue
                rule["column"] = c
                if t == "range":
                    rule["params"] = {"min": float(p["min"]), "max": float(p["max"])}
                elif t == "positive":
                    rule["params"] = {"min": 0}
                elif t == "domain":
                    vals = p.get("values") or []
                    rule["params"] = {"values": sorted({str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v) for v in vals})}
                    if not rule["params"]["values"]:
                        continue
            elif t in ("correlation", "functional_dependency"):
                cs = r.get("columns") or []
                if len(cs) != 2 or not set(cs) <= cols or cs[0] == cs[1]:
                    continue
                rule["columns"] = list(cs)
                if t == "correlation":
                    rule["params"] = {"min_correlation": 0.7}
            else:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        out.append(rule)
    return out


def score(accepted, hold, sample, corrupted, err_mask):
    alarm = np.zeros(len(hold), dtype=bool)
    det = np.zeros(len(corrupted), dtype=bool)
    bad = 0
    for rule in accepted:
        try:
            ok = valid_on(rule, hold)
        except Exception:
            ok = False
        bad += (not ok)
        if rule.get("rule_type") in ROW_LEVEL:
            try:
                m = row_flags(rule, hold, sample)
            except Exception:
                m = None
            if m is not None:
                alarm |= m
        try:
            f = row_flags(rule, corrupted, sample)
        except Exception:
            f = None
        if f is not None:
            det |= f
    tp = int((det & err_mask).sum()); fp = int((det & ~err_mask).sum()); fn = int((~det & err_mask).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"accepted": len(accepted), "invalid": bad, "valid": len(accepted) - bad,
            "fdp": bad / len(accepted) if accepted else 0.0, "alarm_rate": float(alarm.mean()),
            "det_recall": rec, "det_precision": prec, "det_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "det_false_alarm": fp / max(int((~err_mask).sum()), 1)}


def score_text(name, n, seed, text, secs=float("nan"), usage=None, full=None):
    """Score one model response exactly as the CPU run does (same sample, hold-out and errors)."""
    full = load(name) if full is None else full
    rng = np.random.default_rng(10_000 * seed + n)
    idx = rng.permutation(len(full))
    sample = full.iloc[idx[:n]].reset_index(drop=True)
    hold = full.iloc[idx[n:n + HOLDOUT_CAP]].reset_index(drop=True)
    err_rng = np.random.default_rng(99_991 * seed + 7 * n + 1)
    corrupted, err_mask, _ = inject_errors(hold.iloc[:ERROR_ROWS].reset_index(drop=True), full, err_rng)
    parsed = parse(text, sample.columns)
    llm_rules = [r for r in parsed if executable(r, sample)]
    malformed = len(parsed) - len(llm_rules)
    profile = profile_dataframe(sample)
    cert_llm = certify_rules(llm_rules, sample, profile=profile)["accepted_rules"] if llm_rules else []
    union = generate_rules(sample, profile) + llm_rules
    cert_union = certify_rules(union, sample, profile=profile)["accepted_rules"]
    rows = []
    for method, acc in [("LLM (accept all)", llm_rules), ("LLM + VERDICT", cert_llm),
                        ("Templates + LLM + VERDICT", cert_union)]:
        r = score(acc, hold, sample, corrupted, err_mask)
        r.update({"dataset": name, "n": n, "seed": seed, "method": method, "llm_rules": len(llm_rules),
                  "llm_type_mismatch": malformed, "llm_seconds": secs,
                  "prompt_tokens": (usage or {}).get("prompt_tokens"),
                  "completion_tokens": (usage or {}).get("completion_tokens")})
        rows.append(r)
    return rows, len(llm_rules), len(cert_llm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/claude/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--sizes", nargs="*", type=int, default=[50, 100, 300])
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "llm_local_runs.csv"))
    ap.add_argument("--dump", default=None, help="optional JSONL file for the raw model responses")
    a = ap.parse_args()
    from llama_cpp import Llama
    llm = Llama(model_path=a.model, n_ctx=8192, n_threads=a.threads, verbose=False, seed=0)
    rows = []
    done = set()
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        rows = prev.to_dict("records")
        done = set(map(tuple, prev[["dataset", "n", "seed"]].drop_duplicates().values.tolist()))
    t_all = time.time()
    for name in a.datasets:
        full = load(name)
        for n in a.sizes:
            for seed in range(a.seeds):
                if (name, n, seed) in done:
                    continue
                rng = np.random.default_rng(10_000 * seed + n)
                idx = rng.permutation(len(full))
                sample = full.iloc[idx[:n]].reset_index(drop=True)
                hold = full.iloc[idx[n:n + HOLDOUT_CAP]].reset_index(drop=True)
                err_rng = np.random.default_rng(99_991 * seed + 7 * n + 1)
                corrupted, err_mask, _ = inject_errors(hold.iloc[:ERROR_ROWS].reset_index(drop=True), full, err_rng)
                t0 = time.time()
                resp = llm.create_chat_completion(
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": profile_text(name, sample)}],
                    temperature=0.0, max_tokens=1100, response_format={"type": "json_object"})
                text = resp["choices"][0]["message"]["content"]
                secs = time.time() - t0
                if a.dump:
                    import json
                    with open(a.dump, "a") as fh:
                        fh.write(json.dumps({"id": f"{name}|{n}|{seed}", "model": os.path.basename(a.model),
                                             "text": text, "seconds": secs}) + "\n")
                parsed = parse(text, sample.columns)
                llm_rules = [r for r in parsed if executable(r, sample)]
                malformed = len(parsed) - len(llm_rules)
                profile = profile_dataframe(sample)
                cert_llm = certify_rules(llm_rules, sample, profile=profile)["accepted_rules"] if llm_rules else []
                union = generate_rules(sample, profile) + llm_rules
                cert_union = certify_rules(union, sample, profile=profile)["accepted_rules"]
                for method, acc in [("LLM (accept all)", llm_rules), ("LLM + VERDICT", cert_llm),
                                    ("Templates + LLM + VERDICT", cert_union)]:
                    r = score(acc, hold, sample, corrupted, err_mask)
                    r.update({"dataset": name, "n": n, "seed": seed, "method": method,
                              "llm_rules": len(llm_rules), "llm_type_mismatch": malformed, "llm_seconds": secs,
                              "prompt_tokens": resp["usage"]["prompt_tokens"],
                              "completion_tokens": resp["usage"]["completion_tokens"]})
                    rows.append(r)
                pd.DataFrame(rows).to_csv(a.out, index=False)
                print(f"{name} n={n} seed={seed}: {len(llm_rules)} LLM rules -> {len(cert_llm)} certified, "
                      f"{secs:.0f}s, total {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
