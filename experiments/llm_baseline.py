import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Tuple

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.experiment_runner import load_ground_truth, score_rules
from src.utils import load_all_datasets


PLANNED_DATASETS = ["iris", "heart_disease", "titanic", "adult_census"]

PRICING_USD_PER_MILLION_TOKENS = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
}


SYSTEM_PROMPT = """You are a data quality rule discovery baseline.
Return only valid JSON. Do not include markdown.
Generate plausible validation rules from schema and sample rows.
Use this JSON shape:
{"rules":[
  {"rule_type":"range","column":"age","params":{"min":0,"max":100}},
  {"rule_type":"not_null","column":"id","params":{}},
  {"rule_type":"unique","column":"id","params":{}},
  {"rule_type":"type","column":"age","params":{"data_type":"numeric"}},
  {"rule_type":"positive","column":"amount","params":{"min":0}},
  {"rule_type":"correlation","columns":["x","y"],"params":{}},
  {"rule_type":"functional_dependency","columns":["A","B"],"params":{"lhs":["A"],"rhs":"B"}},
  {"rule_type":"conditional","columns":["a","b","c"],"params":{}}
]}
Only use rule_type values from this list:
range, not_null, unique, type, positive, regex, correlation,
functional_dependency, ordered_columns, sum_approx, approximate_ratio,
conditional.
Use exact input column names. Prefer 15-30 high-confidence rules."""


def dataset_payload(name: str, df: pd.DataFrame, sample_rows: int = 8) -> str:
    sample = df.head(sample_rows).copy()
    schema = [
        {"column": str(col), "dtype": str(df[col].dtype), "non_null": int(df[col].notna().sum())}
        for col in df.columns
    ]
    payload = {
        "dataset": name,
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "schema": schema,
        "sample_rows": json.loads(sample.to_json(orient="records", date_format="iso")),
    }
    return json.dumps(payload, ensure_ascii=True)


def estimate_cost(model_key: str, input_tokens: int, output_tokens: int) -> float:
    price = PRICING_USD_PER_MILLION_TOKENS[model_key]
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000


def clean_json_text(text: str) -> str:
    text = text.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else text


def normalize_rule(rule: Dict) -> Dict:
    result = dict(rule)
    result.setdefault("params", {})
    if "column" in result and "columns" not in result:
        result["column"] = str(result["column"])
    if "columns" in result:
        result["columns"] = [str(col) for col in result.get("columns", [])]
    result["rule_id"] = result.get("rule_id", "llm_rule")
    return result


def parse_rules(text: str) -> List[Dict]:
    payload = json.loads(clean_json_text(text))
    rules = payload.get("rules", [])
    if not isinstance(rules, list):
        return []
    allowed = {
        "range", "not_null", "unique", "type", "positive", "regex",
        "correlation", "functional_dependency", "ordered_columns",
        "sum_approx", "approximate_ratio", "conditional",
    }
    normalized = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        if rule.get("rule_type") not in allowed:
            continue
        normalized.append(normalize_rule(rule))
    return normalized


def call_openai(prompt: str) -> Tuple[str, int, int]:
    from openai import OpenAI

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    usage = response.usage
    return response.choices[0].message.content, int(usage.prompt_tokens), int(usage.completion_tokens)


def choose_anthropic_model() -> str:
    candidates = [
        "claude-sonnet-4-5",
        "claude-sonnet-4-5-latest",
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-6",
        "claude-sonnet-4-6-latest",
    ]
    try:
        from anthropic import Anthropic

        client = Anthropic()
        models = client.models.list(limit=100)
        available = {model.id for model in models.data}
        for candidate in candidates:
            if candidate in available:
                return candidate
    except Exception:
        pass
    return "claude-sonnet-4-5"


def call_anthropic(prompt: str, model: str) -> Tuple[str, int, int]:
    from anthropic import Anthropic

    client = Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=1800,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    return text, int(response.usage.input_tokens), int(response.usage.output_tokens)


def evaluate_model(model_label: str, model_key: str, dataset_name: str, df: pd.DataFrame, anthropic_model: str = "") -> Dict:
    prompt = (
        "Generate data quality validation rules for this dataset. "
        "Use only the provided schema/sample and return JSON only.\n\n"
        + dataset_payload(dataset_name, df)
    )
    started = time.perf_counter()
    try:
        if model_label == "GPT-4o-mini":
            text, input_tokens, output_tokens = call_openai(prompt)
            model_used = "gpt-4o-mini"
        else:
            model_used = anthropic_model or choose_anthropic_model()
            text, input_tokens, output_tokens = call_anthropic(prompt, model_used)
        latency = time.perf_counter() - started
        rules = parse_rules(text)
        truth = load_ground_truth(dataset_name)
        precision, recall, f1, fpr, tp, fp, fn = score_rules(rules, truth)
        return {
            "dataset": dataset_name,
            "method": model_label,
            "model_used": model_used,
            "status": "ok",
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "rule_count": len(rules),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": estimate_cost(model_key, input_tokens, output_tokens),
            "latency_seconds": latency,
            "error": "none",
        }
    except Exception as exc:
        return {
            "dataset": dataset_name,
            "method": model_label,
            "model_used": anthropic_model if model_label != "GPT-4o-mini" else "gpt-4o-mini",
            "status": "failed",
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "false_positive_rate": 0.0,
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
            "rule_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "latency_seconds": time.perf_counter() - started,
            "error": type(exc).__name__,
        }


def run_llm_baseline(datasets: List[str], output_dir: str, dry_run: bool = False) -> pd.DataFrame:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY environment variable is missing.")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is missing.")

    all_datasets = load_all_datasets()
    selected = datasets[:1] if dry_run else datasets
    anthropic_model = choose_anthropic_model()
    rows = []
    for dataset_name in selected:
        df = all_datasets[dataset_name]
        rows.append(evaluate_model("GPT-4o-mini", "gpt-4o-mini", dataset_name, df))
        rows.append(evaluate_model("Anthropic Sonnet 4.5", "claude-sonnet-4-5", dataset_name, df, anthropic_model))

    result = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    filename = "llm_baseline_dry_run.csv" if dry_run else "llm_baseline.csv"
    result.to_csv(os.path.join(output_dir, filename), index=False)

    if dry_run and len(result) > 0:
        per_dataset_cost = float(result["estimated_cost_usd"].sum())
        estimated_full_cost = per_dataset_cost * len(datasets)
        pd.DataFrame([{
            "dry_run_dataset": selected[0],
            "planned_datasets": ",".join(datasets),
            "dry_run_cost_usd": per_dataset_cost,
            "estimated_full_batch_cost_usd": estimated_full_cost,
            "models": "GPT-4o-mini; Anthropic Sonnet 4.5",
            "note": "Estimate scales one dry-run dataset cost across planned datasets; actual cost may vary by schema width and output length."
        }]).to_csv(os.path.join(output_dir, "llm_baseline_cost_estimate.csv"), index=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--datasets", default=",".join(PLANNED_DATASETS))
    parser.add_argument("--output-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results")))
    args = parser.parse_args()
    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    result = run_llm_baseline(datasets, args.output_dir, dry_run=args.dry_run)
    printable = result.drop(columns=["error"], errors="ignore")
    print(printable.to_string(index=False))


if __name__ == "__main__":
    main()
