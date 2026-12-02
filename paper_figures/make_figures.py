"""All data figures for the VERDICT manuscript (vector PDF + 900 dpi PNG).

Style: solid black frames and bar outlines, red/orange/blue/green primary
colours, markers and line styles as secondary encoding, padded axes so no
data point sits on a frame edge, no overlapping labels.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
    "axes.linewidth": 1.4, "axes.edgecolor": "black", "xtick.major.width": 1.2, "ytick.major.width": 1.2,
    "xtick.color": "black", "ytick.color": "black", "axes.grid": True, "grid.color": "#D9D9D9",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": True, "legend.edgecolor": "black",
    "legend.framealpha": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
})
C = {"heur": "#B71C1C", "ins": "#D98000", "ver": "#1F5FBF", "green": "#1B8A3A", "purple": "#6A3D9A", "brown": "#8C564B"}
METHODS = [("Heuristic profiling", "heur", "s", "-"), ("Deequ rules (port)", "green", "D", "-."),
           ("VERDICT-IS", "ins", "^", "--"), ("VERDICT", "ver", "o", "-")]
METHODS5 = METHODS + [("VERDICT+D", "purple", "P", ":")]
LABEL = {"Heuristic profiling": "Heuristic profiling", "Deequ rules (port)": "Deequ rules (port)",
         "VERDICT-IS": "VERDICT-IS (in-sample)", "VERDICT": "VERDICT (certified)",
         "VERDICT+D": "VERDICT+D (with domains)"}
PRETTY = {"adult_census": "Adult Census", "bank_marketing": "Bank Marketing", "california_housing": "California Housing",
          "bike_sharing_hour": "Bike Sharing", "online_shoppers": "Online Shoppers", "air_quality": "Air Quality",
          "mushroom": "Mushroom", "abalone": "Abalone", "diamonds": "Diamonds", "nyc_taxis": "NYC Taxis",
          "magic": "MAGIC Telescope", "letter": "Letter", "nursery": "Nursery", "shuttle": "Shuttle"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=900 if ext == "png" else None)
    plt.close(fig)


def frame(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(1.4)
        s.set_color("black")


def wilks(n, g=0.95):
    n = np.asarray(n, float)
    return n * g ** (n - 1) - (n - 1) * g ** n


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


# ------------------------------------------------------------------ Fig 2
def fig_theory(hold):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    ax = axes[0]
    n = np.arange(20, 301)
    ax.semilogy(n, 0.95 ** n, color=C["ins"], lw=2.2, ls="--", label=r"In-sample binomial $p=\pi_0^{\,n}$ (claimed)")
    ax.semilogy(n, wilks(n), color=C["heur"], lw=2.4, label=r"True $P(C_n<\pi_0)$ (Prop. 1)")
    ax.axhline(0.05, color="black", lw=1.2, ls=":")
    ax.axvspan(59, 92, color=C["heur"], alpha=0.12, lw=0)
    ax.text(75.5, 2.2e-5, "false-\ncertification\nzone\n59 ≤ n ≤ 92", ha="center", va="bottom", fontsize=9)
    ax.text(292, 0.062, r"$\alpha=0.05$", ha="right", va="bottom", fontsize=9.5)
    ax.annotate("n = 59: claims 0.049,\ntrue risk 0.199", xy=(59, wilks(59)), xytext=(130, 0.45),
                fontsize=9, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0))
    ax.set_xlim(10, 310)
    ax.set_ylim(1e-5, 3)
    ax.set_xlabel("Rows used to build the range rule, n")
    ax.set_ylabel("Probability (log scale)")
    ax.set_title("(a) Claimed vs true risk of a min-max range rule")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.8)
    frame(ax)

    ax = axes[1]
    d = hold[hold.family == "type:range"]
    for m, key, mk, ls in METHODS:
        sub = d[d.method == m]
        if sub.empty:
            continue
        # pooled false certification rate: invalid accepted range rules / accepted range rules
        g = sub.groupby("n")[["invalid", "accepted"]].sum()
        rate = g.invalid / g.accepted.replace(0, np.nan)
        ax.plot(g.index, rate, color=C[key], marker=mk, ms=6.5, lw=2.0, ls=ls, mec="black", mew=0.8, label=LABEL[m])
    ax.plot(n[n <= 500], wilks(n[n <= 500]) * 0 + np.nan)
    ax.axhline(0.05, color="black", lw=1.2, ls=":")
    ax.set_xscale("log")
    ticks = [20, 30, 50, 75, 100, 150, 200, 300, 500]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], rotation=0, fontsize=9)
    ax.minorticks_off()
    ax.set_xlim(min(ticks) * 0.85, max(ticks) * 1.18)
    top = (d.groupby(["method", "n"]).invalid.sum() / d.groupby(["method", "n"]).accepted.sum().replace(0, np.nan)).max()
    ax.set_ylim(-0.02, max(0.25, top * 1.15))
    ax.set_xlabel("Sample size n (log scale)")
    ax.set_ylabel("Share of accepted range rules\ninvalid on held-out rows")
    ax.set_title(f"(b) Measured on {hold.dataset.nunique()} real datasets")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.8)
    frame(ax)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig2_in_sample_illusion")


# ------------------------------------------------------------------ Fig 3
def per_run(hold, family="all"):
    return hold[hold.family == family]


def fig_holdout(hold, methods=METHODS):
    d = per_run(hold, "all")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    specs = [("fdp", "False discovery proportion\nof accepted rules", "(a) Rules that fail on unseen rows"),
             ("alarm_rate", "Share of held-out rows\nflagged as errors", "(b) False alarms on future data"),
             ("valid", "Valid rules accepted\n(per dataset and run)", "(c) Useful rules retained")]
    ticks = [20, 30, 50, 75, 100, 150, 200, 300, 500]
    for ax, (col, ylab, title) in zip(axes, specs):
        ymax = 0
        for m, key, mk, ls in methods:
            sub = d[d.method == m]
            g = sub.groupby("n")[col]
            mean, err = g.mean(), g.apply(ci95)
            ymax = max(ymax, float((mean + err).max()))
            ax.errorbar(mean.index, mean.values, yerr=err.values, color=C[key], marker=mk, ms=6, lw=2.0, ls=ls,
                        mec="black", mew=0.8, capsize=2.5, elinewidth=1.0, label=LABEL[m])
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=9)
        ax.minorticks_off()
        ax.set_xlim(min(ticks) * 0.85, max(ticks) * 1.18)
        ax.set_ylim(-0.04 * ymax, ymax * 1.12)
        ax.set_xlabel("Sample size n (log scale)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        frame(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(methods), bbox_to_anchor=(0.5, 1.07), fontsize=9.5)
    fig.tight_layout(w_pad=1.8)
    save(fig, "fig3_holdout_main")


# ------------------------------------------------------------------ Fig 4
def fig_dataset_bars(hold, n_sel):
    d = per_run(hold, "all")
    g = d.groupby(["dataset", "method"]).agg(inv=("invalid", "sum"), acc=("accepted", "sum"),
                                             alarm=("alarm_rate", "mean")).reset_index()
    g["fdp"] = g.inv / g.acc.clip(lower=1)
    order = (g[g.method == "Heuristic profiling"].sort_values("alarm").dataset.tolist())
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.0), sharey=True)
    offs = np.linspace(-0.27, 0.27, len(METHODS))
    for ax, col, xlab, title in [(axes[0], "fdp", "False discovery proportion (pooled)", "(a) Invalid share of accepted rules"),
                                 (axes[1], "alarm", "Share of held-out rows flagged", "(b) False alarms on unseen rows")]:
        top = 0
        for (m, key, mk, ls), off in zip(METHODS, offs):
            vals = [float(g[(g.dataset == ds) & (g.method == m)][col].iloc[0]) if len(g[(g.dataset == ds) & (g.method == m)]) else np.nan for ds in order]
            top = max(top, np.nanmax(vals))
            ax.hlines(y + off, 0, vals, color=C[key], lw=1.6, alpha=0.9)
            ax.plot(vals, y + off, ls="none", marker=mk, ms=6.5, color=C[key], mec="black", mew=0.8, label=LABEL[m])
        ax.set_xlim(-0.01, top * 1.12)
        ax.set_xlabel(xlab)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        frame(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([PRETTY.get(k, k) for k in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.05), fontsize=9.5)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig4_holdout_by_dataset")


# ------------------------------------------------------------------ Fig 7
def fig_error_detection(hold, methods=METHODS):
    d = per_run(hold, "all")
    ticks = [20, 30, 50, 75, 100, 150, 200, 300, 500]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    for ax, col, ylab, title in [(axes[0], "det_recall", "Share of corrupted rows flagged", "(a) Errors caught"),
                                 (axes[1], "det_false_alarm", "Share of intact rows flagged", "(b) Intact rows flagged"),
                                 (axes[2], "det_f1", "F1 of error detection", "(c) Detection F1")]:
        ymax = 0
        for m, key, mk, ls in methods:
            sub = d[d.method == m].groupby("n")[col]
            mean, err = sub.mean(), sub.apply(ci95)
            ymax = max(ymax, float((mean + err).max()))
            ax.errorbar(mean.index, mean.values, yerr=err.values, color=C[key], marker=mk, ms=6, lw=2.0, ls=ls,
                        mec="black", mew=0.8, capsize=2.5, elinewidth=1.0, label=LABEL[m])
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=9)
        ax.minorticks_off()
        ax.set_xlim(17, 590)
        ax.set_ylim(-0.04 * ymax, ymax * 1.12)
        ax.set_xlabel("Sample size n (log scale)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        frame(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(methods), bbox_to_anchor=(0.5, 1.07), fontsize=9.5)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig7_error_detection")


# ------------------------------------------------------------------ Fig 5
def fig_labelled():
    pr = pd.read_csv(os.path.join(RES, "precision_recall.csv"))
    cert = pd.read_csv(os.path.join(RES, "labelled_benchmark_certified.csv"))
    gx = pd.read_csv(os.path.join(RES, "great_expectations_baseline.csv"))
    names = list(cert[cert.family == "all"].dataset.unique())
    rows = {
        "Heuristic profiling": [float(pr[(pr.dataset == d) & (pr.method == "Heuristic Baseline")].f1.iloc[0]) for d in names],
        "Great Expectations 1.19": [float(gx[gx.dataset == d].f1.iloc[0]) for d in names],
        "VERDICT-IS (in-sample)": [float(cert[(cert.dataset == d) & (cert.method == "VERDICT-IS (in-sample)") & (cert.family == "all")].f1.iloc[0]) for d in names],
        "VERDICT (certified)": [float(cert[(cert.dataset == d) & (cert.method == "VERDICT (certified)") & (cert.family == "all")].f1.iloc[0]) for d in names],
    }
    cols = [C["heur"], C["green"], C["ins"], C["ver"]]
    hatches = ["//", "xx", "..", ""]
    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    for i, (lab, vals) in enumerate(rows.items()):
        ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=cols[i], edgecolor="black", lw=1.0, hatch=hatches[i], label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", " ").title() for n in names], rotation=22, ha="right")
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("F1 against labelled rules")
    li = names.index("linnerud") if "linnerud" in names else None
    if li is not None:
        for i, (lab, vals) in enumerate(rows.items()):
            if vals[li] == 0:
                ax.text(li + (i - 1.5) * w, 0.015, "0", ha="center", va="bottom", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=4, fontsize=8.8, bbox_to_anchor=(0.5, 1.0))
    frame(ax)
    fig.tight_layout()
    save(fig, "fig5_labelled_benchmark")


# ------------------------------------------------------------------ Fig 6
def fig_supporting():
    tr = pd.read_csv(os.path.join(RES, "precision_recall_tradeoff.csv"))
    im = pd.read_csv(os.path.join(RES, "imputation_missingness.csv"))
    ps = pd.read_csv(os.path.join(RES, "permutation_sensitivity.csv"))
    cv = pd.read_csv(os.path.join(RES, "covertype_scale_gating.csv"))
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.5))
    ax = axes[0]
    a = tr.groupby("alpha")[["precision", "recall", "f1"]].mean()
    xs = np.arange(len(a))
    for col, key, mk, ls in [("precision", "heur", "s", "--"), ("recall", "green", "^", "-."), ("f1", "ver", "o", "-")]:
        ax.plot(xs, a[col], color=C[key], marker=mk, ms=6.5, lw=2, ls=ls, mec="black", mew=0.8, label=col.upper() if col == "f1" else col.title())
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{v:g}" for v in a.index])
    ax.set_xlim(-0.35, len(a) - 0.65)
    ax.set_ylim(0.56, 0.96)
    ax.set_xlabel(r"Significance level $\alpha$")
    ax.set_ylabel("Mean score (12 datasets)")
    ax.set_title(r"(a) $\alpha$ sweep")
    ax.legend(loc="lower right", fontsize=8.5)
    frame(ax)

    ax = axes[1]
    xs = np.arange(len(im))
    ax.bar(xs - 0.19, im.mean_original_confidence, 0.36, color=C["ins"], edgecolor="black", lw=1, hatch="..", label="Statistical")
    ax.bar(xs + 0.19, im.mean_discounted_confidence, 0.36, color=C["ver"], edgecolor="black", lw=1, label="Imputation-aware")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(v * 100)}%" for v in im.missingness_rate])
    ax.set_xlim(-0.6, len(im) - 0.4)
    ax.set_ylim(0, 1.38)
    ax.set_xlabel("Injected missingness (Iris)")
    ax.set_ylabel("Mean rule confidence")
    ax.set_title("(b) Missingness discount")
    ax.legend(loc="upper center", ncol=2, fontsize=8.2)
    ax.grid(axis="x", visible=False)
    frame(ax)

    ax = axes[2]
    for scen, key, mk, ls, ms, fc in [("functional_dependency", "ver", "o", "-", 13, "none"), ("correlation", "green", "s", "--", 6, None)]:
        sub = ps[ps.scenario == scen].groupby("permutations").f1.mean()
        ax.plot(sub.index, sub.values, color=C[key], marker=mk, ms=ms, lw=2.6 if fc else 2, ls=ls, mec=C[key] if fc else "black", mew=1.8 if fc else 0.8, mfc=fc if fc else C[key],
                label=scen.replace("_", " ").replace("functional dependency", "Functional dep.").capitalize())
    ax.set_xlim(10, 220)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xlabel("Permutation budget B")
    ax.set_ylabel("Mean F1 (controlled rules)")
    ax.set_title("(c) Budget sensitivity")
    ax.legend(loc="lower right", fontsize=8.5)
    frame(ax)

    ax = axes[3]
    xs = np.arange(len(cv))
    ax.bar(xs, cv.rejection_rate, 0.55, color=C["heur"], edgecolor="black", lw=1.0, hatch="//")
    for xi, v in zip(xs, cv.rejection_rate):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(v):,}" for v in cv.evaluated_rows])
    ax.set_xlim(-0.6, len(cv) - 0.4)
    ax.set_ylim(0, cv.rejection_rate.max() * 1.25)
    ax.set_xlabel("Rows evaluated (Forest CoverType)")
    ax.set_ylabel("Candidate rejection rate")
    ax.set_title("(d) Evidence gate at scale")
    ax.grid(axis="x", visible=False)
    frame(ax)
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig6_supporting_analyses")


# ------------------------------------------------------------------ Fig 8
def fig_llm(llm, hold):
    """Free local LLM (Qwen2.5-1.5B) as proposer, VERDICT as certifier."""
    h = hold[(hold.family == "all") & (hold.seed.isin(llm.seed.unique())) & (hold.method == "VERDICT") & (hold.n.isin(llm.n.unique()))].copy()
    h["method"] = "VERDICT (templates only)"
    d = pd.concat([llm, h[llm.columns.intersection(h.columns)]], ignore_index=True)
    meths = [("LLM (accept all)", C["heur"], "///"), ("LLM + VERDICT", C["purple"], "\\\\\\"),
             ("VERDICT (templates only)", C["green"], "..."), ("Templates + LLM + VERDICT", C["ver"], "")]
    sizes = sorted(d.n.unique())
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    width = 0.19
    x = np.arange(len(sizes))
    for ax, metric, ylab, title in [(axes[0], "fdp", "Invalid share of accepted rules (%)", "(a) Invalid rules accepted"),
                                    (axes[1], "det_false_alarm", "Share of intact rows flagged (%)", "(b) Intact rows flagged"),
                                    (axes[2], "det_f1", "F1 of error detection", "(c) Detection F1")]:
        top = 0
        for i, (m, col, hatch) in enumerate(meths):
            vals = []
            for n in sizes:
                g = d[(d.method == m) & (d.n == n)]
                if metric == "fdp":
                    v = 100 * g.invalid.sum() / g.accepted.sum() if g.accepted.sum() else 0.0
                elif metric == "det_false_alarm":
                    v = 100 * g[metric].mean()
                else:
                    v = g[metric].mean()
                vals.append(v)
            top = max(top, max(vals))
            bars = ax.bar(x + (i - 1.5) * width, vals, width, color=col, edgecolor="black", linewidth=1.0,
                          hatch=hatch, label=m)
            if metric == "fdp":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + top * 0.02 + 0.3, f"{v:.1f}", ha="center",
                            va="bottom", fontsize=7.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"n = {n}" for n in sizes])
        ax.set_xlim(-0.6, len(sizes) - 0.4)
        ax.set_ylim(0, top * (1.32 if metric == "fdp" else 1.15))
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        frame(ax)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08), fontsize=9.5)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig8_llm_certification")


# ------------------------------------------------------------------ Fig 9
def fig_graded(hold6, calib):
    """Graded certificates (VERDICT-G): calibration of claims and small-sample detection."""
    meths = METHODS + [("VERDICT-G+R", "purple", "P", ":"), ("VERDICT-G", "brown", "X", "-")]
    lab = dict(LABEL, **{"VERDICT-G": "VERDICT-G (graded)", "VERDICT-G+R": "VERDICT-G+R (graded ranges)"})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    # (a) single-column rules: share that fails its claim, by n
    d = hold6[hold6.family == "single"]
    ticks = [20, 30, 50, 75, 100, 150, 200, 300, 500]
    ax = axes[0]
    top = 0
    for m, key, mk, ls in meths:
        g = d[d.method == m].groupby("n").agg(inv=("invalid", "sum"), acc=("accepted", "sum"))
        v = 100 * g.inv / g.acc.clip(lower=1)
        top = max(top, v.max())
        ax.plot(v.index, v.values, color=C[key], marker=mk, ms=6, lw=2.0, ls=ls, mec="black", mew=0.8, label=lab[m])
    ax.axhline(5, color="black", lw=1.0, ls=(0, (4, 3)))
    ax.text(480, 5.6, "5%", ha="right", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks], fontsize=9); ax.minorticks_off()
    ax.set_xlim(17, 590); ax.set_ylim(-0.04 * top, top * 1.12)
    ax.set_xlabel("Sample size n (log scale)"); ax.set_ylabel("Single-column rules failing\ntheir claim (%)")
    ax.set_title("(a) Claims that fail on unseen rows")
    frame(ax)
    # (b) calibration of graded claims
    ax = axes[1]
    c = calib[calib.certificate == "graded"].copy()
    bins = np.array([0.75, 0.80, 0.85, 0.90, 0.925, 0.95])
    c["bin"] = pd.cut(c.claim, bins, include_lowest=True)
    g = c.groupby("bin", observed=True).agg(claim=("claim", "mean"), sat=("holdout_satisfaction", "mean"),
                                            ok=("holdout_satisfaction", lambda v: 0), n=("claim", "size"))
    g["ok"] = c.groupby("bin", observed=True).apply(lambda x: (x.holdout_satisfaction >= x.claim).mean(), include_groups=False)
    xs = np.arange(len(g))
    ax.bar(xs - 0.2, 100 * g["claim"], 0.38, color=C["ins"], edgecolor="black", linewidth=1.0, hatch="//", label="Mean claimed coverage")
    ax.bar(xs + 0.2, 100 * g["sat"], 0.38, color=C["ver"], edgecolor="black", linewidth=1.0, label="Mean held-out coverage")
    for x, ok, nn in zip(xs, g["ok"], g["n"]):
        ax.text(x, 101.2, f"{100 * ok:.1f}%\nheld", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    names = {0.75: "0.75-0.80", 0.8: "0.80-0.85", 0.85: "0.85-0.90", 0.9: "0.90-0.925", 0.925: "0.925-0.95"}
    ax.set_xticklabels([names.get(round(max(b.left, 0.75), 3), str(b)) for b in g.index], fontsize=8.5)
    ax.set_ylim(60, 112)
    ax.set_xlim(-0.6, len(g) - 0.4)
    ax.set_xlabel("Claimed coverage of graded rules")
    ax.set_ylabel("Coverage (%)")
    ax.set_title("(b) Graded claims are calibrated")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    frame(ax)
    # (c) detection F1 at small n
    ax = axes[2]
    a = hold6[(hold6.family == "all") & (hold6.n <= 100)]
    t2 = [20, 30, 50, 60, 75, 90, 100]
    top = 0
    for m, key, mk, ls in meths:
        sub = a[a.method == m].groupby("n")["det_f1"]
        mean, err = sub.mean(), sub.apply(ci95)
        top = max(top, float((mean + err).max()))
        ax.errorbar(mean.index, mean.values, yerr=err.values, color=C[key], marker=mk, ms=6, lw=2.0, ls=ls,
                    mec="black", mew=0.8, capsize=2.5, elinewidth=1.0, label=lab[m])
    ax.set_xscale("log"); ax.set_xticks(t2); ax.set_xticklabels([str(t) for t in t2], fontsize=9); ax.minorticks_off()
    ax.set_xlim(17, 115); ax.set_ylim(-0.04 * top, top * 1.12)
    ax.set_xlabel("Sample size n (log scale)"); ax.set_ylabel("F1 of error detection")
    ax.set_title("(c) Detection at small n")
    frame(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(meths), bbox_to_anchor=(0.5, 1.07), fontsize=9)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig9_graded_certificates")


# ------------------------------------------------------------------ Fig 10
def fig_stress(d):
    """VERDICT behind synthetic proposers with 0-75% flawed proposals."""
    shares = sorted(d.flawed_share.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
    ax = axes[0]
    g = d.groupby("flawed_share")[["proposed", "invalid_proposed", "accepted", "invalid_accepted"]].sum()
    x = np.arange(len(shares))
    a = 100 * g.invalid_proposed / g.proposed
    b = 100 * g.invalid_accepted / g.accepted
    b1 = ax.bar(x - 0.2, a, 0.38, color=C["heur"], edgecolor="black", linewidth=1.0, hatch="//", label="Accept every proposal")
    b2 = ax.bar(x + 0.2, b, 0.38, color=C["ver"], edgecolor="black", linewidth=1.0, label="Certified by VERDICT")
    for bars, vals in ((b1, a), (b2, b)):
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(100 * s_)}%" for s_ in shares])
    ax.set_xlim(-0.6, len(shares) - 0.4)
    ax.set_ylim(0, max(a) * 1.18)
    ax.set_xlabel("Share of flawed proposals")
    ax.set_ylabel("Invalid share of rules (%)")
    ax.set_title("(a) Invalid rules, proposed vs certified")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="x", visible=False)
    frame(ax)
    ax = axes[1]
    cols = {0.0: ("ver", "o", "-"), 0.25: ("green", "s", "--"), 0.5: ("ins", "^", "-."), 0.75: ("heur", "D", ":")}
    for sh in shares:
        sub = d[d.flawed_share == sh].groupby("n")[["valid_accepted", "valid_proposed"]].sum()
        v = 100 * sub.valid_accepted / sub.valid_proposed
        key, mk, ls = cols[sh]
        ax.plot(v.index, v.values, color=C[key], marker=mk, ms=6.5, lw=2.0, ls=ls, mec="black", mew=0.8,
                label=f"{int(100 * sh)}% flawed")
    ax.set_xscale("log")
    ns = sorted(d.n.unique())
    ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off()
    ax.set_xlim(min(ns) * 0.85, max(ns) * 1.18)
    ax.set_ylim(-4, 108)
    ax.set_xlabel("Sample size n (log scale)")
    ax.set_ylabel("Valid proposals certified (%)")
    ax.set_title("(b) Valid proposals kept")
    ax.legend(loc="lower right", fontsize=9)
    frame(ax)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig10_stress_proposer")


# ------------------------------------------------------------------ Fig 11
def fig_pareto(sweep, hold, real):
    """F1 against false alarms: the graded threshold traces a curve; baselines are points."""
    pts = {"Heuristic profiling": ("heur", "s"), "Deequ rules (port)": ("green", "D"),
           "VERDICT-IS": ("ins", "^")}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    h = hold[(hold.family == "all") & (hold.n < 93)]
    r = real[real.n >= 100]
    panels = [("hold-out (injected)", h, "det_false_alarm", "det_f1", "(a) Injected errors, n = 20-90"),
              ("real (clean mining)", r[r.source == "clean"], "clean_flagged", "f1", "(b) Real errors, trusted batch"),
              ("real (dirty mining)", r[r.source == "dirty"], "clean_flagged", "f1", "(c) Real errors, dirty batch")]
    for ax, (bench, base, fa_col, f1_col, title) in zip(axes, panels):
        sw = sweep[sweep.benchmark == bench].groupby("threshold")[["false_alarm", "f1"]].mean()
        xs, ys = 100 * sw.false_alarm.values, sw.f1.values
        ax.plot(xs, ys, color=C["ver"], lw=2.2, marker="o", ms=6.5, mec="black", mew=0.8, label="VERDICT-G (threshold t)", zorder=3)
        manual = {0.85: (-34, 9), 0.8: (2, 10), 0.75: (6, -13)} if bench.startswith("hold") else {}
        for t, x, y in zip(sw.index, xs, ys):
            ax.annotate(f"t={t:g}", (x, y), textcoords="offset points", xytext=manual.get(round(t, 3), (6, -12)),
                        fontsize=7.8)
        allx, ally = list(xs), list(ys)
        for m, (key, mk) in pts.items():
            g = base[base.method == m]
            x, y = 100 * g[fa_col].mean(), g[f1_col].mean()
            allx.append(x); ally.append(y)
            ax.scatter([x], [y], s=85, color=C[key], marker=mk, edgecolor="black", linewidth=1.0, zorder=4,
                       label=LABEL.get(m, m))
        ax.set_xlim(-0.06 * max(allx), max(allx) * 1.15)
        ax.set_ylim(max(0, min(ally) - 0.08), max(ally) + 0.08)
        ax.set_xlabel("Clean rows flagged (%)")
        ax.set_ylabel("F1 of error detection")
        ax.set_title(title)
        frame(ax)
    hh, ll = axes[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=9.5)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig11_graded_tradeoff")


# ------------------------------------------------------------------ Fig 12
def fig_scalability(d):
    """Runtime of profiling + proposal and of certification against rows, per column count."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))
    style = {10: ("ver", "o", "-"), 30: ("green", "s", "--"), 60: ("heur", "D", "-.")}
    for ax, col, title in [(axes[0], "certify_s", "(a) Certification"), (axes[1], "propose_s", "(b) Profiling and proposal")]:
        for dcols, g in d.groupby("columns"):
            key, mk, ls = style[dcols]
            ax.plot(g.rows, g[col], color=C[key], marker=mk, ms=6.5, lw=2.0, ls=ls, mec="black", mew=0.8,
                    label=f"{dcols} columns")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(d.rows.min() / 1.6, d.rows.max() * 1.6)
        lo, hi = d[col].min(), d[col].max()
        ax.set_ylim(lo / 2.0, hi * 2.5)
        ax.set_xlabel("Rows (log scale)")
        ax.set_ylabel("Seconds (log scale)")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=9)
        frame(ax)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig12_scalability")


# ------------------------------------------------------------------ Fig 13
def fig_llm_scaling(d):
    """Qwen2.5 1.5B / 3B / 7B as proposers on the same 28 cells (14 datasets, n in {100, 300}, seed 0)."""
    d = d[(d.seed == 0) & (d.n.isin([100, 300]))]
    models = [m for m in ["1.5B", "3B", "7B"] if m in set(d.model)]
    meths = [("LLM (accept all)", C["heur"], "///", "Accept every proposal"),
             ("LLM + VERDICT", C["ver"], "", "Certified by VERDICT"),
             ("Templates + LLM + VERDICT", C["green"], "...", "Templates + LLM + VERDICT")]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    x = np.arange(len(models))
    w = 0.26
    panels = [("fdp", "Invalid share of accepted rules (%)", "(a) Invalid rules accepted"),
              ("det_false_alarm", "Share of intact rows flagged (%)", "(b) Intact rows flagged"),
              ("det_f1", "F1 of error detection", "(c) Detection F1")]
    for ax, (metric, ylab, title) in zip(axes, panels):
        top = 0
        for i, (m, col, hatch, lab) in enumerate(meths):
            vals = []
            for mo in models:
                g = d[(d.model == mo) & (d.method == m)]
                if metric == "fdp":
                    vals.append(100 * g.invalid.sum() / max(g.accepted.sum(), 1))
                elif metric == "det_false_alarm":
                    vals.append(100 * g[metric].mean())
                else:
                    vals.append(g[metric].mean())
            top = max(top, max(vals))
            bars = ax.bar(x + (i - 1) * w, vals, w, color=col, edgecolor="black", linewidth=1.0, hatch=hatch, label=lab)
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v + top * 0.02, f"{v:.1f}" if metric != "det_f1" else f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Qwen2.5-{m}" for m in models])
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_ylim(0, top * 1.2)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        frame(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=9.5)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig13_llm_scaling")


if __name__ == "__main__":
    hp = os.path.join(RES, "holdout_v2_runs.csv")
    if len(sys.argv) > 2:
        hp = sys.argv[2]
    if os.path.exists(hp):
        hold = pd.read_csv(hp)
        fig_theory(hold)
        dp = os.path.join(RES, "holdout_v2_verdict_domain.csv")
        hold5 = pd.concat([hold, pd.read_csv(dp)], ignore_index=True) if os.path.exists(dp) else hold
        m5 = METHODS5 if os.path.exists(dp) else METHODS
        fig_holdout(hold5, m5)
        fig_dataset_bars(hold, sorted(hold.n.unique()))
        fig_error_detection(hold5, m5)
        gp, cp = os.path.join(RES, "holdout_v2_graded.csv"), os.path.join(RES, "graded_calibration.csv")
        pp, ppc = os.path.join(RES, "holdout_v2_graded_precise.csv"), os.path.join(RES, "graded_calibration_precise.csv")
        if all(os.path.exists(x) for x in (gp, cp, pp, ppc)):
            g_r = pd.read_csv(gp).assign(method="VERDICT-G+R")
            g_p = pd.read_csv(pp).assign(method="VERDICT-G")
            fig_graded(pd.concat([hold5, g_r, g_p], ignore_index=True), pd.read_csv(ppc))
        swp, rp = os.path.join(RES, "graded_threshold_sweep.csv"), os.path.join(RES, "real_error_runs.csv")
        if os.path.exists(swp) and os.path.exists(rp):
            fig_pareto(pd.read_csv(swp), hold, pd.read_csv(rp))
        parts = [(m, os.path.join(RES, f)) for m, f in [("1.5B", "llm_local_runs.csv"), ("3B", "llm_local_runs_3b.csv"),
                                                         ("7B", "llm_local_runs_7b.csv")]]
        parts = [pd.read_csv(f).assign(model=m) for m, f in parts if os.path.exists(f)]
        if len(parts) > 1:
            fig_llm_scaling(pd.concat(parts, ignore_index=True))
        scp = os.path.join(RES, "scalability.csv")
        if os.path.exists(scp):
            fig_scalability(pd.read_csv(scp))
        sp = os.path.join(RES, "stress_proposer_runs.csv")
        if os.path.exists(sp):
            fig_stress(pd.read_csv(sp))
        lp = os.path.join(RES, "llm_local_runs.csv")
        if os.path.exists(lp):
            fig_llm(pd.read_csv(lp), hold)
    fig_labelled()
    fig_supporting()
    print("figures written to", OUT)
