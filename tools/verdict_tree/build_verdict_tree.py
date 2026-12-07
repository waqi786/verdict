#!/usr/bin/env python3
"""Build a single-file interactive explorer for VERDICT rule reports.

Usage:
    python3 build_verdict_tree.py --demo --output verdict_tree.html
    python3 build_verdict_tree.py --input report.json --output verdict_tree.html
    python3 build_verdict_tree.py --demo --write-demo-json demo_report.json

Standard library only. The output HTML embeds the report, so it runs offline.

The demo report is ILLUSTRATIVE. Its numbers are invented to show every view,
not VERDICT output. Do not cite them as results.

Expected report schema (JSON):
{
  "tool": "VERDICT", "version": "...", "illustrative": false,
  "datasets": [
    {
      "name": "...", "n": 45, "d": 5,
      "rules": [
        {
          "rule_id": "r1", "column": "age", "rule_text": "...",
          "rule_type": "range|domain|not_null|type|non_negative|pattern|uniqueness|correlation|functional_dependency|ordered_sum",
          "source": "template|llm|profiler|external",
          "status": "certified|graded|advisory|rejected",
          "n_min": 93, "test_used": "...",
          "raw_p": 0.01, "bh_q": 0.04,
          "certified_coverage": 0.96, "coverage_kind": "gamma_star|gamma_hat|null",
          "in_sample_pass": true,
          "missing_rate": 0.0, "missing_discount": 1.0, "ses": 0.8,
          "rows_needed_80_power": 120,
          "time_lag": null,
          "provenance": {"proposed_by": "...", "claim": "...", "decision_reason": "..."}
        }
      ]
    }
  ]
}
"""
import argparse
import json
import sys

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VERDICT rule evidence tree</title>
<style>
  :root {
    --bg: #0D1117; --panel: #161B22; --card: #1C2330; --line: #2D3748;
    --text: #E6EDF3; --muted: #8B98A9;
    --certified: #2EA043; --graded: #E3A008; --advisory: #F08C2E;
    --rejected: #E5534B; --illusion: #C0392B; --accent: #58A6FF;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--text); font-size: 14px; }
  header { padding: 14px 18px; border-bottom: 1px solid var(--line); }
  header h1 { margin: 0 0 4px 0; font-size: 18px; }
  header .sub { color: var(--muted); font-size: 12px; }
  .demo-banner { background: #3B2A00; color: #FFD27A; padding: 6px 18px; font-size: 12px;
                 border-bottom: 1px solid #5A4300; display: none; }
  .controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
              padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--line); }
  .controls label { color: var(--muted); font-size: 12px; display: flex; gap: 6px; align-items: center; }
  select, input[type=text] { background: var(--card); color: var(--text); border: 1px solid var(--line);
                             border-radius: 6px; padding: 4px 8px; font-size: 13px; }
  input[type=range] { width: 160px; }
  button { background: var(--card); color: var(--text); border: 1px solid var(--line);
           border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 13px; }
  button:hover { border-color: var(--accent); }
  .summary { display: flex; flex-wrap: wrap; gap: 10px; padding: 12px 18px; }
  .stat { background: var(--card); border: 1px solid var(--line); border-radius: 8px;
          padding: 8px 12px; min-width: 120px; }
  .stat .v { font-size: 20px; font-weight: 600; }
  .stat .k { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
  .main { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 0; }
  @media (max-width: 900px) { .main { grid-template-columns: 1fr; } }
  #tree { padding: 6px 18px 40px 18px; overflow: auto; max-height: calc(100vh - 260px); }
  #inspector { border-left: 1px solid var(--line); background: var(--panel); padding: 14px 16px;
               overflow: auto; max-height: calc(100vh - 260px); position: sticky; top: 0; }
  details { margin: 4px 0 4px 16px; }
  details > summary { cursor: pointer; padding: 4px 6px; border-radius: 6px; list-style: none; }
  details > summary::-webkit-details-marker { display: none; }
  details > summary::before { content: "\25B8  "; color: var(--muted); }
  details[open] > summary::before { content: "\25BE  "; }
  details > summary:hover { background: var(--card); }
  .group-title { font-weight: 600; color: var(--accent); }
  .rule { display: flex; align-items: center; gap: 8px; margin: 3px 0 3px 22px; padding: 6px 10px;
          background: var(--card); border: 1px solid var(--line); border-radius: 8px; cursor: pointer; }
  .rule:hover, .rule.sel { border-color: var(--accent); }
  .rule.dim { opacity: .35; }
  .dot { width: 10px; height: 10px; border-radius: 50%; flex: 0 0 10px; }
  .tag { font-size: 11px; padding: 1px 7px; border-radius: 999px; border: 1px solid var(--line);
         color: var(--muted); white-space: nowrap; }
  .tag.illusion { color: #FFB4AB; border-color: var(--illusion); }
  .tag.warn { color: #FFD27A; border-color: #7A5A00; }
  .rule .txt { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .rule .meta { color: var(--muted); font-size: 12px; white-space: nowrap; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; color: var(--muted); font-size: 12px; padding: 0 18px 10px; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  h2 { font-size: 15px; margin: 0 0 8px 0; }
  .kv { display: grid; grid-template-columns: 150px 1fr; gap: 4px 10px; font-size: 13px; margin-bottom: 12px; }
  .kv div:nth-child(odd) { color: var(--muted); }
  .why { background: var(--card); border-left: 3px solid var(--accent); padding: 8px 10px;
         border-radius: 6px; margin-bottom: 10px; line-height: 1.45; }
  .next { background: #13261A; border-left: 3px solid var(--certified); padding: 8px 10px;
          border-radius: 6px; margin-bottom: 10px; line-height: 1.45; }
  .prov { background: var(--card); padding: 8px 10px; border-radius: 6px; font-size: 13px; line-height: 1.45; }
  .muted { color: var(--muted); }
  .empty { color: var(--muted); padding: 20px; }
</style>
</head>
<body>
<header>
  <h1>VERDICT rule evidence tree</h1>
  <div class="sub" id="subtitle"></div>
</header>
<div class="demo-banner" id="demo-banner">Demo data. These numbers are illustrative and are not VERDICT output.</div>

<div class="controls">
  <label>Threshold t
    <input type="range" id="thr" min="0.75" max="0.95" step="0.01" value="0.90">
    <span id="thr-val">0.90</span>
  </label>
  <label>What-if sample size n
    <input type="range" id="nwhat" min="20" max="500" step="5" value="45">
    <span id="nwhat-val">45</span>
  </label>
  <label>Group by
    <select id="group">
      <option value="column">Column</option>
      <option value="rule_type">Rule type</option>
      <option value="source">Source (template vs LLM)</option>
    </select>
  </label>
  <label>Status
    <select id="status">
      <option value="all">All</option>
      <option value="certified">Certified</option>
      <option value="graded">Graded</option>
      <option value="advisory">Advisory</option>
      <option value="rejected">Rejected</option>
      <option value="illusion">In-sample illusion</option>
    </select>
  </label>
  <label>Search
    <input type="text" id="search" placeholder="column, rule, test">
  </label>
  <label>Dataset
    <select id="dataset"></select>
  </label>
  <button id="expand">Expand all</button>
  <button id="collapse">Collapse all</button>
  <button id="zoom-in">Zoom +</button>
  <button id="zoom-out">Zoom -</button>
  <button id="export">Export active rules (JSON)</button>
</div>
<div class="summary" id="summary"></div>
<div class="legend">
  <span><i class="dot" style="background:var(--certified)"></i>certified</span>
  <span><i class="dot" style="background:var(--graded)"></i>graded (gamma_hat)</span>
  <span><i class="dot" style="background:var(--advisory)"></i>advisory (gamma*)</span>
  <span><i class="dot" style="background:var(--rejected)"></i>rejected</span>
  <span class="tag illusion">in-sample illusion</span>
  <span class="tag warn">missing or time-ordered</span>
</div>
<div class="main">
  <div id="tree"></div>
  <div id="inspector"><h2>Inspector</h2><div class="muted">Click a rule to see its evidence and next step.</div></div>
</div>

<script id="report-data" type="application/json">__REPORT_JSON__</script>
<script>
(function () {
  "use strict";
  const REPORT = JSON.parse(document.getElementById("report-data").textContent);
  const COLORS = { certified: "var(--certified)", graded: "var(--graded)",
                   advisory: "var(--advisory)", rejected: "var(--rejected)" };
  const THR_DEFAULT = 0.90;
  let selectedId = null;
  let zoom = 1.0;

  const $ = (id) => document.getElementById(id);
  if (REPORT.illustrative) $("demo-banner").style.display = "block";
  $("subtitle").textContent = (REPORT.tool || "VERDICT") + " " + (REPORT.version || "") +
    " | datasets: " + REPORT.datasets.length + " | rules: " +
    REPORT.datasets.reduce((a, d) => a + d.rules.length, 0);

  // ---- rule logic -------------------------------------------------------
  // Status at threshold t:
  //   certified  -> always active
  //   graded     -> active when gamma_hat >= t
  //   advisory   -> active when gamma* >= t (shown for information)
  //   rejected   -> never active
  function coverageOf(r) { return (typeof r.certified_coverage === "number") ? r.certified_coverage : null; }
  function isActive(r, t) {
    if (r.status === "certified") return true;
    if (r.status === "graded" || r.status === "advisory") {
      const c = coverageOf(r);
      return c !== null && c >= t;
    }
    return false;
  }
  // In-sample illusion: a naive in-sample check passes, but the rule is not
  // certified at the recorded sample size (the sample is smaller than n_min).
  function isIllusion(r) {
    return !!r.in_sample_pass && r.status !== "certified" && typeof r.n_min === "number" && r.n_at_report < r.n_min;
  }
  // Rows needed to reach the certification minimum (n_min), relative to the
  // recorded sample size. This is a planning number, not a recomputed test.
  function rowsNeeded(r) {
    if (r.status === "certified" || r.status === "rejected") return 0;
    if (typeof r.n_min === "number" && r.n_at_report < r.n_min) return r.n_min - r.n_at_report;
    if (typeof r.rows_needed_80_power === "number") return Math.max(0, r.rows_needed_80_power - r.n_at_report);
    return 0;
  }

  // ---- state from controls ---------------------------------------------
  function curThr() { return parseFloat($("thr").value); }
  function curDataset() { return REPORT.datasets[parseInt($("dataset").value, 10)]; }

  // Decorate rules with the dataset's sample size so per-dataset n is used.
  function prepared(ds) {
    return ds.rules.map((r) => Object.assign({}, r, { n_at_report: ds.n, dataset: ds.name }));
  }

  function matches(r, status, q, t) {
    if (status === "illusion") { if (!isIllusion(r)) return false; }
    else if (status !== "all" && r.status !== status) return false;
    if (q) {
      const hay = [r.column, r.rule_text, r.rule_type, r.source, r.test_used, r.rule_id].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }

  function groupKey(r, mode) {
    if (mode === "column") return r.column || "(table)";
    if (mode === "rule_type") return r.rule_type || "other";
    if (mode === "source") return r.source === "template" ? "Template (VERDICT)" : ("Proposed by " + (r.source || "other"));
    return "all";
  }

  // ---- rendering --------------------------------------------------------
  function renderSummary(rules, t) {
    const count = (f) => rules.filter(f).length;
    const cert = count((r) => r.status === "certified");
    const active = count((r) => isActive(r, t));
    const adv = count((r) => r.status === "advisory");
    const rej = count((r) => r.status === "rejected");
    const ill = count((r) => isIllusion(r));
    const need = rules.reduce((a, r) => a + rowsNeeded(r), 0);
    const cells = [
      ["Certified", cert], ["Active at t=" + t.toFixed(2), active], ["Advisory", adv],
      ["Rejected", rej], ["In-sample illusion", ill], ["Rows needed (sum)", need]
    ];
    $("summary").innerHTML = cells.map(([k, v]) =>
      '<div class="stat"><div class="v">' + v + '</div><div class="k">' + k + '</div></div>').join("");
  }

  function ruleNode(r, t) {
    const active = isActive(r, t);
    const dim = !active && r.status !== "certified" ? " dim" : "";
    const sel = r.rule_id === selectedId && r.dataset === selectedDs() ? " sel" : "";
    const c = coverageOf(r);
    const covTxt = c === null ? "" : (r.coverage_kind === "gamma_hat" ? "gamma_hat " : "gamma* ") + c.toFixed(2);
    let tags = "";
    if (isIllusion(r)) tags += '<span class="tag illusion">in-sample illusion</span>';
    if (r.missing_rate && r.missing_rate > 0.10) tags += '<span class="tag warn">missing ' + Math.round(r.missing_rate * 100) + '%</span>';
    if (r.time_lag) tags += '<span class="tag warn">time-ordered, lag ' + r.time_lag + '</span>';
    const color = COLORS[r.status] || "var(--muted)";
    return '<div class="rule' + dim + sel + '" data-ds="' + r.dataset + '" data-id="' + r.rule_id + '">' +
      '<i class="dot" style="background:' + color + '"></i>' +
      '<span class="txt" title="' + escapeHtml(r.rule_text) + '">' + escapeHtml(r.rule_text) + '</span>' +
      tags +
      '<span class="meta">' + covTxt + (r.source === "llm" ? " | LLM" : "") + '</span></div>';
  }

  function selectedDs() { return curDataset().name; }

  function renderTree() {
    const ds = curDataset();
    const t = curThr();
    const q = $("search").value.trim().toLowerCase();
    const status = $("status").value;
    const mode = $("group").value;
    const rules = prepared(ds);
    renderSummary(rules, t);
    const groups = new Map();
    rules.forEach((r) => {
      const k = groupKey(r, mode);
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(r);
    });
    const out = [];
    const keys = Array.from(groups.keys()).sort();
    keys.forEach((k) => {
      const list = groups.get(k).filter((r) => matches(r, status, q, t));
      if (!list.length) return;
      const open = q || status !== "all" ? " open" : "";
      out.push('<details' + open + '><summary class="group-title">' + escapeHtml(k) +
        ' <span class="muted">(' + list.length + ')</span></summary>' +
        list.map((r) => ruleNode(r, t)).join("") + '</details>');
    });
    $("tree").innerHTML = out.length ? out.join("") : '<div class="empty">No rules match these filters.</div>';
    $("tree").style.zoom = String(zoom);
    Array.from(document.querySelectorAll("#tree .rule")).forEach((el) => {
      el.addEventListener("click", () => {
        selectedId = el.getAttribute("data-id");
        renderTree();
        const r = rules.find((x) => x.rule_id === selectedId);
        renderInspector(r, t);
      });
    });
  }

  function renderInspector(r, t) {
    if (!r) { $("inspector").innerHTML = '<h2>Inspector</h2><div class="muted">Click a rule.</div>'; return; }
    const c = coverageOf(r);
    const active = isActive(r, t);
    const need = rowsNeeded(r);
    const why = whyText(r, t, active);
    const next = nextStep(r, t, active, need);
    const kv = [
      ["Rule", r.rule_text], ["Column", r.column || "(table)"], ["Type", r.rule_type],
      ["Source", r.source], ["Status", r.status], ["Active at t", active ? "yes" : "no"],
      ["Test used", r.test_used || "n/a"], ["n (report) vs n_min", r.n_at_report + " vs " + (r.n_min ?? "n/a")],
      ["raw p", fmt(r.raw_p)], ["BH q", fmt(r.bh_q)],
      ["Certified coverage", c === null ? "n/a" : (r.coverage_kind || "") + " " + c.toFixed(3)],
      ["Missing discount", fmt(r.missing_discount)], ["SES evidence score", fmt(r.ses)],
      ["Rows needed", need]
    ];
    const prov = r.provenance ? '<h2>Provenance</h2><div class="prov">' +
      '<div><b>Proposed by:</b> ' + escapeHtml(r.provenance.proposed_by || "") + '</div>' +
      '<div><b>Claim:</b> ' + escapeHtml(r.provenance.claim || "") + '</div>' +
      '<div><b>Decision:</b> ' + escapeHtml(r.provenance.decision_reason || "") + '</div></div>' : "";
    const seq = r.eprocess ? '<h2>Sequential certification (e-process)</h2>' + epChart(r.eprocess) : "";
    $("inspector").innerHTML = '<h2>Why?</h2><div class="why">' + why + '</div>' +
      '<div class="next">' + next + '</div>' + seq +
      '<h2>Evidence</h2><div class="kv">' +
      kv.map(([k, v]) => '<div>' + escapeHtml(String(k)) + '</div><div>' + escapeHtml(String(v)) + '</div>').join("") +
      '</div>' + prov;
  }

  // Wealth of the betting e-process after each row, on a log10 scale.
  // The rule is certified when wealth reaches 1/alpha (dashed line). By Ville's
  // inequality, the chance that a rule with violation rate <= P0 ever crosses
  // 1/alpha is at most alpha, however often the data is checked.
  function epChart(ep) {
    const W = 320, H = 150, pad = 28;
    const w = ep.wealth;
    const lg = (v) => Math.log10(Math.max(v, 1e-12));
    const ys = w.map(lg).concat([lg(1 / ep.alpha), 0]);
    let lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys);
    lo = Math.floor(lo) - 0.2; hi = Math.ceil(hi) + 0.2;
    const x = (i) => pad + (i / Math.max(1, w.length - 1)) * (W - pad - 8);
    const y = (v) => H - pad - ((v - lo) / (hi - lo)) * (H - pad - 8);
    const pts = w.map((v, i) => x(i).toFixed(1) + "," + y(lg(v)).toFixed(1)).join(" ");
    const thrY = y(lg(1 / ep.alpha)).toFixed(1), zeroY = y(0).toFixed(1);
    const cert = ep.certified_at ? "crossed 1/alpha at row " + ep.certified_at : "not crossed in " + ep.rows_seen + " rows";
    return '<svg width="' + W + '" height="' + H + '" style="background:var(--card);border-radius:6px">' +
      '<line x1="' + pad + '" x2="' + (W - 8) + '" y1="' + thrY + '" y2="' + thrY + '" stroke="var(--certified)" stroke-dasharray="4 3"/>' +
      '<line x1="' + pad + '" x2="' + (W - 8) + '" y1="' + zeroY + '" y2="' + zeroY + '" stroke="var(--line)"/>' +
      '<polyline fill="none" stroke="var(--accent)" stroke-width="2" points="' + pts + '"/>' +
      '<text x="' + (pad + 4) + '" y="' + (Number(thrY) - 4) + '" fill="var(--certified)" font-size="11">1/alpha</text>' +
      '<text x="6" y="' + (Number(y(hi)) + 10) + '" fill="var(--muted)" font-size="10">log10 wealth</text>' +
      '<text x="' + (W - 60) + '" y="' + (H - 6) + '" fill="var(--muted)" font-size="10">row ' + w.length + '</text></svg>' +
      '<div class="muted" style="margin:4px 0 12px 0;font-size:12px">' + cert +
      ' | simulated violation rate ' + ep.simulated_violation_rate + ' (demo)</div>';
  }

  function whyText(r, t, active) {
    const parts = [];
    if (r.status === "certified") parts.push("This rule is certified. Its violation rate on unseen rows is bounded at the target level.");
    else if (r.status === "graded") parts.push("The sample supports this rule only at a lower coverage, gamma_hat = " + fmt(coverageOf(r)) + ".");
    else if (r.status === "advisory") parts.push("This rule is advisory. Its certified range coverage gamma* at this n is " + fmt(coverageOf(r)) + ", so it is not certified at 0.95.");
    else parts.push("This rule was rejected. It did not pass certification on this sample.");
    if (isIllusion(r)) parts.push("A naive in-sample check passes, but n = " + r.n_at_report + " is below n_min = " + r.n_min + ". The pass is an in-sample illusion.");
    if (r.eprocess) parts.push(r.eprocess.certified_at ? "Its e-process crossed 1/alpha at row " + r.eprocess.certified_at + "." : "Its e-process has not crossed 1/alpha after " + r.eprocess.rows_seen + " rows.");
    if (r.source === "llm") parts.push("It came from an LLM proposal, so VERDICT tested it instead of trusting the proposal.");
    if (r.missing_rate && r.missing_rate > 0.10) parts.push("Missingness is " + Math.round(r.missing_rate * 100) + "%, so confidence is discounted.");
    return parts.join(" ");
  }

  function nextStep(r, t, active, need) {
    if (r.status === "certified") return "Certified on this sample at the stated claim. Re-check on new data before relying on it.";
    if (r.status === "graded") {
      return active ? "Usable for graded filtering at the coverage shown (threshold " + t.toFixed(2) + ")."
                    : "Raise your threshold only if you accept coverage below " + fmt(coverageOf(r)) + ".";
    }
    if (r.status === "advisory" || r.status === "rejected") {
      if (need > 0) return "Collect +" + need + " more rows to reach n_min = " + r.n_min + " and re-run certification.";
      return "Review the rule manually. This report does not show that more rows would certify it.";
    }
    return "";
  }

  // What-if sample size: only feasibility vs n_min is shown. Tests are NOT recomputed here.
  function renderWhatIf() {
    const n = parseInt($("nwhat").value, 10);
    $("nwhat-val").textContent = n;
  }

  function fmt(x) { return (typeof x === "number") ? x.toFixed(3) : "n/a"; }
  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // ---- export -----------------------------------------------------------
  function exportActive() {
    const ds = curDataset();
    const t = curThr();
    const active = prepared(ds).filter((r) => isActive(r, t)).map((r) => ({
      rule_id: r.rule_id, column: r.column, rule_type: r.rule_type, rule_text: r.rule_text,
      status: r.status, coverage_kind: r.coverage_kind, certified_coverage: coverageOf(r),
      threshold_t: t, n: ds.n, n_min: r.n_min, test_used: r.test_used, bh_q: r.bh_q
    }));
    const blob = new Blob([JSON.stringify({ dataset: ds.name, n: ds.n, threshold_t: t, rules: active }, null, 2)],
                          { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "certified_rules.json";
    document.body.appendChild(a); a.click(); a.remove();
  }

  // ---- wiring -----------------------------------------------------------
  REPORT.datasets.forEach((d, i) => {
    const o = document.createElement("option");
    o.value = String(i); o.textContent = d.name + " (n=" + d.n + ")";
    $("dataset").appendChild(o);
  });
  $("thr").addEventListener("input", () => { $("thr-val").textContent = curThr().toFixed(2); renderTree(); });
  $("nwhat").addEventListener("input", () => { renderWhatIf(); });
  $("group").addEventListener("change", renderTree);
  $("status").addEventListener("change", renderTree);
  $("search").addEventListener("input", renderTree);
  $("dataset").addEventListener("change", () => { selectedId = null; renderTree(); });
  $("expand").addEventListener("click", () => document.querySelectorAll("#tree details").forEach((d) => d.open = true));
  $("collapse").addEventListener("click", () => document.querySelectorAll("#tree details").forEach((d) => d.open = false));
  $("zoom-in").addEventListener("click", () => { zoom = Math.min(1.6, zoom + 0.1); $("tree").style.zoom = String(zoom); });
  $("zoom-out").addEventListener("click", () => { zoom = Math.max(0.6, zoom - 0.1); $("tree").style.zoom = String(zoom); });
  $("export").addEventListener("click", exportActive);

  $("thr").value = String(THR_DEFAULT);
  $("thr-val").textContent = THR_DEFAULT.toFixed(2);
  renderWhatIf();
  renderTree();
})();
</script>
</body>
</html>
"""


def eprocess_trace(p_true, rows, seed, p0=0.05, alpha=0.05):
    """Betting e-process from proof/sim_sequential_certification.py: factor 1 + (p0 - X).
    Simulated stream with violation rate p_true. Illustrative, not benchmark data."""
    import random
    rnd = random.Random(seed)
    wealth, trace, certified_at = 1.0, [], None
    for t in range(1, rows + 1):
        x = 1 if rnd.random() < p_true else 0
        wealth *= (1.0 + (p0 - x))
        trace.append(wealth)
        if certified_at is None and wealth >= 1.0 / alpha:
            certified_at = t
    return {"alpha": alpha, "p0": p0, "rows_seen": rows,
            "wealth": [float("%.6g" % w) for w in trace], "certified_at": certified_at,
            "simulated_violation_rate": p_true}


def demo_report():
    """Illustrative report with two sample sizes. NOT real VERDICT output."""
    def rule(rid, column, text, rtype, source, status, n_min, test, raw_p, bh_q,
             cov, kind, in_sample, missing=0.0, disc=1.0, ses=None, rows80=None,
             lag=None, prov=None):
        r = {
            "rule_id": rid, "column": column, "rule_text": text, "rule_type": rtype,
            "source": source, "status": status, "n_min": n_min, "test_used": test,
            "raw_p": raw_p, "bh_q": bh_q, "certified_coverage": cov, "coverage_kind": kind,
            "in_sample_pass": in_sample, "missing_rate": missing, "missing_discount": disc,
            "ses": ses, "rows_needed_80_power": rows80, "time_lag": lag,
        }
        if prov:
            r["provenance"] = prov
        return r

    # e-process traces: a true rule (p=0.01) and a boundary rule (p=0.05), simulated
    ep_true = eprocess_trace(0.01, 200, seed=1)
    ep_bound = eprocess_trace(0.05, 200, seed=2)

    llm = lambda who, claim, why: {"proposed_by": who, "claim": claim, "decision_reason": why}

    small_rules = [
        rule("s1", "age", "age in [18, 90]", "range", "template", "advisory", 93,
             "Wilks tolerance (order statistics)", 0.004, 0.012, 0.87, "gamma_star", True, ses=0.71, rows80=140),
        dict(rule("s2", "income", "income >= 0", "non_negative", "template", "certified", 59,
             "exact binomial", 0.0007, 0.003, 1.0, "gamma_star", True, ses=0.94), eprocess=ep_true),
        rule("s3", "region", "region in {north, south, east, west}", "domain", "template", "graded", 88,
             "split-sample domain", 0.02, 0.05, 0.91, "gamma_hat", True, ses=0.62, rows80=110),
        rule("s4", "email_id", "email_id is unique", "uniqueness", "template", "rejected", None,
             "row-agreement test", 0.31, 0.44, None, None, True, ses=0.05),
        dict(rule("s5", "price", "price between 2.10 and 4.80", "range", "llm", "rejected", 93,
             "Wilks tolerance (order statistics)", 0.18, 0.37, 0.61, "gamma_star", True, ses=0.22,
             prov=llm("Qwen 2.5 (local)", "price is always between 2.10 and 4.80",
                      "The sample range is tighter than the population; n is below n_min, so the claim is not supported.")), eprocess=ep_bound),
        rule("s6", "qty", "qty and price are correlated (|r| >= 0.7)", "correlation", "llm", "rejected", None,
             "Fisher-z strength test", 0.22, 0.41, None, None, True, ses=0.18,
             prov=llm("external LLM", "qty and price are strongly correlated",
                      "Sample correlation is below 0.7 once the sample is tested out of sample.")),
        rule("s7", "zip", "zip -> city (functional dependency)", "functional_dependency", "profiler", "rejected", 88,
             "split-sample FD", 0.12, 0.29, None, None, True, ses=0.10,
             prov=llm("heuristic profiler", "zip determines city",
                      "Most groups have one row, so they look pure by chance; held-out groups fail the 90% purity test.")),
        rule("s8", "order_total", "order_total is not null", "not_null", "template", "graded", 59,
             "exact binomial", 0.03, 0.07, 0.93, "gamma_hat", True, missing=0.12, disc=0.88, ses=0.58, rows80=75),
        rule("s9", "ship_date", "ship_date <= order_date + 30", "ordered_sum", "llm", "advisory", 93,
             "Wilks tolerance (order statistics)", 0.01, 0.03, 0.82, "gamma_star", True, lag=2, ses=0.44,
             prov=llm("Qwen 2.5 (local)", "ship_date is never more than 30 days after order_date",
                      "Rows are time-ordered, so the sample is dependent; a thinned certificate is needed.")),
    ]

    large_rules = [
        dict(rule("l1", "age", "age in [18, 90]", "range", "template", "certified", 93,
             "Wilks tolerance (order statistics)", 0.0004, 0.002, 0.97, "gamma_star", False, ses=0.93), eprocess=ep_true),
        rule("l2", "income", "income >= 0", "non_negative", "template", "certified", 59,
             "exact binomial", 0.0001, 0.001, 1.0, "gamma_star", False, ses=0.97),
        rule("l3", "region", "region in {north, south, east, west}", "domain", "template", "certified", 88,
             "split-sample domain", 0.001, 0.004, 1.0, "gamma_hat", False, ses=0.90),
        rule("l4", "email_id", "email_id is unique", "uniqueness", "template", "rejected", None,
             "row-agreement test", 0.31, 0.44, None, None, False, ses=0.05),
        rule("l5", "price", "price between 2.10 and 4.80", "range", "llm", "advisory", 93,
             "Wilks tolerance (order statistics)", 0.06, 0.14, 0.88, "gamma_star", False, ses=0.52,
             prov=llm("Qwen 2.5 (local)", "price is always between 2.10 and 4.80",
                      "Only 0.88 of unseen rows fall in this range, so it is advisory, not certified.")),
        rule("l6", "qty", "qty and price are correlated (|r| >= 0.7)", "correlation", "llm", "certified", None,
             "Fisher-z strength test", 0.0008, 0.003, 1.0, None, False, ses=0.85,
             prov=llm("external LLM", "qty and price are strongly correlated",
                      "Confirmed on 100 rows with a strength test; the claim holds.")),
        rule("l7", "zip", "zip -> city (functional dependency)", "functional_dependency", "profiler", "graded", 88,
             "split-sample FD", 0.02, 0.06, 0.92, "gamma_hat", False, ses=0.66, rows80=95),
        rule("l8", "order_total", "order_total is not null", "not_null", "template", "certified", 59,
             "exact binomial", 0.0002, 0.001, 1.0, "gamma_star", False, missing=0.12, disc=0.88, ses=0.90),
        rule("l9", "ship_date", "ship_date <= order_date + 30", "ordered_sum", "llm", "graded", 93,
             "Wilks tolerance (order statistics)", 0.02, 0.05, 0.84, "gamma_hat", False, lag=2, ses=0.55,
             prov=llm("Qwen 2.5 (local)", "ship_date is never more than 30 days after order_date",
                      "Graded at 0.84 because rows are time-ordered; treat as filter, not hard check.")),
    ]

    return {
        "tool": "VERDICT", "version": "demo", "illustrative": True,
        "datasets": [
            {"name": "demo_orders (small)", "n": 45, "d": 5, "rules": small_rules},
            {"name": "demo_orders (larger)", "n": 100, "d": 5, "rules": large_rules},
        ],
    }


def validate(report):
    if "datasets" not in report or not isinstance(report["datasets"], list):
        raise ValueError("report must contain a 'datasets' list")
    for ds in report["datasets"]:
        for key in ("name", "n", "rules"):
            if key not in ds:
                raise ValueError("dataset missing '%s'" % key)
        for r in ds["rules"]:
            for key in ("rule_id", "rule_text", "rule_type", "source", "status"):
                if key not in r:
                    raise ValueError("rule in '%s' missing '%s'" % (ds["name"], key))
            if r["status"] not in ("certified", "graded", "advisory", "rejected"):
                raise ValueError("unknown status '%s'" % r["status"])
    return report


def render(report):
    # Escape "</" so the embedded JSON cannot close the script tag early.
    payload = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__REPORT_JSON__", payload)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="use the built-in illustrative report")
    src.add_argument("--input", help="path to a VERDICT JSON report")
    p.add_argument("--output", default="verdict_tree.html", help="HTML file to write")
    p.add_argument("--write-demo-json", help="also write the demo report as JSON to this path")
    args = p.parse_args(argv)

    if args.demo:
        report = demo_report()
    else:
        with open(args.input, encoding="utf-8") as fh:
            report = json.load(fh)
    report = validate(report)

    if args.write_demo_json:
        with open(args.write_demo_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(render(report))
    n_rules = sum(len(d["rules"]) for d in report["datasets"])
    print("wrote %s (%d datasets, %d rules)" % (args.output, len(report["datasets"]), n_rules))
    return 0


if __name__ == "__main__":
    sys.exit(main())
