import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def clean_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def generate_json_output(rules, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        "project": "VERDICT",
        "rule_count": len(rules),
        "rules": rules
    }
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=str)
    return output_path


def script_line_for_rule(rule):
    rule_type = rule.get("rule_type")
    if rule_type == "range":
        col = rule["column"]
        low = rule["params"]["min"]
        high = rule["params"]["max"]
        return f"    results['{rule['rule_id']}'] = df['{col}'].dropna().between({repr(low)}, {repr(high)}).mean()"
    if rule_type == "not_null":
        col = rule["column"]
        return f"    results['{rule['rule_id']}'] = df['{col}'].notna().mean()"
    if rule_type == "unique":
        col = rule["column"]
        return f"    results['{rule['rule_id']}'] = df['{col}'].dropna().nunique() / max(len(df['{col}'].dropna()), 1)"
    if rule_type == "regex":
        col = rule["column"]
        pattern = rule["params"]["pattern"]
        return f"    results['{rule['rule_id']}'] = df['{col}'].dropna().astype(str).str.match(r{repr(pattern)}).mean()"
    if rule_type == "correlation":
        col_a, col_b = rule["columns"]
        return f"    results['{rule['rule_id']}'] = abs(df[['{col_a}', '{col_b}']].dropna()['{col_a}'].corr(df[['{col_a}', '{col_b}']].dropna()['{col_b}']))"
    if rule_type == "temporal_order":
        col_a, col_b = rule["columns"]
        return f"    results['{rule['rule_id']}'] = (pd.to_datetime(df['{col_a}'], errors='coerce') <= pd.to_datetime(df['{col_b}'], errors='coerce')).mean()"
    return f"    results['{rule['rule_id']}'] = 1.0"


def generate_validation_script(rules, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    lines = [
        "import sys",
        "import pandas as pd",
        "",
        "",
        "def validate_dataset(csv_path):",
        "    df = pd.read_csv(csv_path)",
        "    results = {}"
    ]
    for rule in rules:
        lines.append(script_line_for_rule(rule))
    lines.extend([
        "    return results",
        "",
        "",
        "if __name__ == '__main__':",
        "    results = validate_dataset(sys.argv[1])",
        "    for rule_id, score in results.items():",
        "        print(f'{rule_id}: {score:.3f}')"
    ])
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
    return output_path


def make_confidence_plot(rules, output_dir):
    if not rules:
        return None
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(rules)
    path = os.path.join(output_dir, "confidence_vs_sample_size.png")
    plt.figure(figsize=(7, 4))
    plt.scatter(df["sample_size"], df["confidence_score"], color="#FF8C00", edgecolor="#1E90FF")
    plt.xlabel("Sample size")
    plt.ylabel("Confidence score")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def generate_html_report(rules, rejected_rules, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plot_dir = os.path.join(os.path.dirname(output_path), "plots")
    plot_path = make_confidence_plot(rules, plot_dir)
    accepted_rows = "".join([f"<tr><td>{r.get('rule_id')}</td><td>{r.get('rule_text')}</td><td>{r.get('confidence_score', 0):.3f}</td><td>{r.get('p_value', 1):.3f}</td></tr>" for r in rules])
    rejected_rows = "".join([f"<tr><td>{r.get('rule_id')}</td><td>{r.get('rule_text')}</td><td>{r.get('p_value', 1):.3f}</td><td>{r.get('rejection_reason', '')}</td></tr>" for r in rejected_rules])
    image_html = f"<img src='{os.path.relpath(plot_path, os.path.dirname(output_path))}' style='max-width:700px;width:100%;'>" if plot_path else ""
    html = f"""
<html>
<head>
<title>VERDICT Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 32px; color: #222; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 28px; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background: #1E90FF; color: white; }}
h1, h2 {{ color: #FF8C00; }}
.summary {{ display: flex; gap: 20px; margin-bottom: 24px; }}
.box {{ border: 1px solid #ddd; padding: 14px; min-width: 140px; }}
</style>
</head>
<body>
<h1>VERDICT Report</h1>
<div class="summary">
<div class="box">Total rules<br><strong>{len(rules) + len(rejected_rules)}</strong></div>
<div class="box">Accepted<br><strong>{len(rules)}</strong></div>
<div class="box">Rejected<br><strong>{len(rejected_rules)}</strong></div>
</div>
<h2>Accepted Rules</h2>
<table><tr><th>Rule ID</th><th>Rule</th><th>Confidence</th><th>p-value</th></tr>{accepted_rows}</table>
<h2>Rejected Rules</h2>
<table><tr><th>Rule ID</th><th>Rule</th><th>p-value</th><th>Reason</th></tr>{rejected_rows}</table>
<h2>Confidence vs Sample Size</h2>
{image_html}
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(html)
    return output_path


def generate_outputs(rules, rejected_rules, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    paths = {
        "json": generate_json_output(rules, os.path.join(output_dir, "rules.json")),
        "script": generate_validation_script(rules, os.path.join(output_dir, "validation_script.py")),
        "report": generate_html_report(rules, rejected_rules, os.path.join(output_dir, "report.html"))
    }
    return paths
