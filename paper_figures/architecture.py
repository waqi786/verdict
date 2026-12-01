"""VERDICT architecture diagram: one layout spec, rendered to PDF/PNG (matplotlib) and PPTX (native shapes)."""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]

W, H = 10.6, 4.9
FAM = {  # soft fill, darker border
    "data": ("#DCEBFA", "#2B6CB0"),
    "model": ("#E8E2F7", "#5B3FA0"),
    "cert": ("#DDF3E6", "#1E7A46"),
    "gate": ("#DDF3E6", "#1E7A46"),
    "out": ("#FDE9D6", "#C25E00"),
    "band": ("#F2F2F2", "#555555"),
}
NAVY = "#14213D"

# main boxes: key -> (x, y, w, h, family, icon, title, lines)
BOXES = {
    "input": (0.25, 1.75, 1.55, 1.75, "data", "table", "Input table",
              ["CSV or DataFrame", "n rows, d columns", "profiled: types,", "stats, missingness"]),
    "gen": (2.15, 1.75, 1.75, 1.75, "model", "spark", "Candidate rules",
            ["range, not-null, type,", "unique, regex", "correlation, FD, order", "optional LLM proposals"]),
    "gate": (7.55, 1.75, 1.45, 1.75, "gate", "funnel", "FDR gate",
             ["Benjamini-Hochberg", "q < α → certify", "budget check", "B ≥ m/(sα) − 1"]),
}
SUB = [  # certification sub-tests inside the dashed container
    ("Range rules", "Wilks tolerance p-value"),
    ("Row predicates", "exact binomial vs π₀"),
    ("Correlations", "Fisher-z test of |ρ| > ρ₀"),
    ("Dependencies", "row-agreement binomial test"),
]
CERT = (4.3, 0.95, 2.85, 3.62)       # dashed container
OUTC = (9.3, 0.95, 1.12, 3.62)       # outputs container
OUTS = ["Certified\nrules (JSON)", "Executable\nvalidator", "HTML\nevidence report", "Advisory rules\n+ coverage γ*"]
BAND = (0.25, 0.18, 10.17, 0.5)
BAND_TEXT = ("Reported with every rule:  n,  B,  test used,  raw p,  q,  certified coverage γ*   |   "
             "rows assumed exchangeable   |   fixed seeds, CPU only, no API")


def sub_boxes():
    x, y, w, h = CERT
    bw, bh, gap = w - 0.36, 0.66, 0.13
    top = y + h - 0.52
    out = []
    for i, (t, d) in enumerate(SUB):
        by = top - (i + 1) * bh - i * gap
        out.append((x + 0.18, by, bw, bh, t, d))
    return out


def out_boxes():
    x, y, w, h = OUTC
    bw, bh, gap = w - 0.2, 0.66, 0.13
    top = y + h - 0.52
    return [(x + 0.1, top - (i + 1) * bh - i * gap, bw, bh, t) for i, t in enumerate(OUTS)]


def center_y(b):
    return b[1] + b[3] / 2


# ---------------------------------------------------------------- matplotlib
def draw_icon(ax, kind, cx, cy, r, color):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=color, lw=1.1, zorder=5))
    s = r * 0.55
    if kind == "table":
        ax.add_patch(Rectangle((cx - s, cy - s * 0.8), 2 * s, 1.6 * s, fill=False, ec=color, lw=0.9, zorder=6))
        for k in (-1 / 3, 1 / 3):
            ax.plot([cx - s, cx + s], [cy + k * 1.6 * s * 0.75, cy + k * 1.6 * s * 0.75], color=color, lw=0.7, zorder=6)
        ax.plot([cx, cx], [cy - s * 0.8, cy + s * 0.8], color=color, lw=0.7, zorder=6)
    elif kind == "spark":
        ax.add_patch(Polygon([(cx, cy + s), (cx + s * 0.3, cy + s * 0.3), (cx + s, cy), (cx + s * 0.3, cy - s * 0.3),
                              (cx, cy - s), (cx - s * 0.3, cy - s * 0.3), (cx - s, cy), (cx - s * 0.3, cy + s * 0.3)],
                             closed=True, fc=color, ec=color, zorder=6))
    elif kind == "funnel":
        ax.add_patch(Polygon([(cx - s, cy + s * 0.8), (cx + s, cy + s * 0.8), (cx + s * 0.2, cy - s * 0.1),
                              (cx + s * 0.2, cy - s * 0.9), (cx - s * 0.2, cy - s * 0.6), (cx - s * 0.2, cy - s * 0.1)],
                             closed=True, fc=color, ec=color, zorder=6))
    elif kind == "check":
        ax.plot([cx - s * 0.8, cx - s * 0.2, cx + s * 0.9], [cy, cy - s * 0.65, cy + s * 0.75], color=color, lw=1.6,
                zorder=6, solid_capstyle="round")
    elif kind == "doc":
        ax.add_patch(Polygon([(cx - s * 0.7, cy - s), (cx + s * 0.7, cy - s), (cx + s * 0.7, cy + s * 0.5),
                              (cx + s * 0.2, cy + s), (cx - s * 0.7, cy + s)], closed=True, fill=False, ec=color, lw=0.9, zorder=6))
        for k in (0.2, -0.2, -0.6):
            ax.plot([cx - s * 0.4, cx + s * 0.4], [cy + k * s, cy + k * s], color=color, lw=0.7, zorder=6)


def rbox(ax, x, y, w, h, fam, lw=1.3, dashed=False, shadow=True, pad=0.06):
    fill, edge = FAM[fam]
    if shadow and not dashed:
        ax.add_patch(FancyBboxPatch((x + 0.035, y - 0.035), w, h, boxstyle=f"round,pad=0,rounding_size={pad*1.6}",
                                    fc="#00000022", ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad*1.6}",
                                fc="white" if dashed else fill, ec=edge, lw=lw, ls=(0, (4, 2.5)) if dashed else "-",
                                zorder=2 if dashed else 3))


def arrow(ax, pts, color=NAVY, lw=1.8):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys, color=color, lw=lw, zorder=4, solid_capstyle="butt")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    L = 0.11
    if x1 != x0:
        d = 1 if x1 > x0 else -1
        tri = [(x1, y1), (x1 - d * L, y1 + L * 0.5), (x1 - d * L, y1 - L * 0.5)]
    else:
        d = 1 if y1 > y0 else -1
        tri = [(x1, y1), (x1 - L * 0.5, y1 - d * L), (x1 + L * 0.5, y1 - d * L)]
    ax.add_patch(Polygon(tri, closed=True, fc=color, ec=color, zorder=5))


def render_mpl():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    for key, (x, y, w, h, fam, icon, title, lines) in BOXES.items():
        rbox(ax, x, y, w, h, fam)
        draw_icon(ax, icon, x + 0.24, y + h - 0.24, 0.16, FAM[fam][1])
        ax.text(x + 0.46, y + h - 0.24, title, fontsize=11, fontweight="bold", va="center", ha="left", color="#111", zorder=6)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 0.62 - i * 0.255, ln, fontsize=8.6, ha="center", va="center", color="#222", zorder=6)
    # certification container
    x, y, w, h = CERT
    rbox(ax, x, y, w, h, "cert", dashed=True, lw=1.3)
    draw_icon(ax, "check", x + 0.24, y + h - 0.26, 0.16, FAM["cert"][1])
    ax.text(x + 0.46, y + h - 0.26, "Claim-matched certification", fontsize=11, fontweight="bold", va="center", color="#111")
    for (bx, by, bw, bh, t, d) in sub_boxes():
        rbox(ax, bx, by, bw, bh, "cert", lw=1.1, pad=0.05)
        ax.text(bx + bw / 2, by + bh * 0.66, t, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=6)
        ax.text(bx + bw / 2, by + bh * 0.3, d, fontsize=8.4, ha="center", va="center", zorder=6)
    # outputs container
    x, y, w, h = OUTC
    rbox(ax, x, y, w, h, "out", dashed=True, lw=1.3)
    draw_icon(ax, "doc", x + 0.22, y + h - 0.26, 0.15, FAM["out"][1])
    ax.text(x + 0.41, y + h - 0.26, "Outputs", fontsize=11, fontweight="bold", va="center")
    for (bx, by, bw, bh, t) in out_boxes():
        rbox(ax, bx, by, bw, bh, "out", lw=1.1, pad=0.05)
        ax.text(bx + bw / 2, by + bh / 2, t, fontsize=8.0, ha="center", va="center", linespacing=1.15, zorder=6)
    # band
    bx, by, bw, bh = BAND
    rbox(ax, bx, by, bw, bh, "band", lw=1.0, shadow=False, pad=0.05)
    ax.text(bx + bw / 2, by + bh / 2, BAND_TEXT, fontsize=8.4, ha="center", va="center", color="#222", zorder=6)
    # arrows
    for (a, b) in [("input", "gen")]:
        A, B = BOXES[a], BOXES[b]
        arrow(ax, [(A[0] + A[2], center_y(A)), (B[0], center_y(B))])
    G = BOXES["gen"]
    subs = sub_boxes()
    bus_x = CERT[0] + 0.09
    yc = center_y(G)
    ax.plot([G[0] + G[2], bus_x], [yc, yc], color=NAVY, lw=1.8, zorder=4)
    ys = [s[1] + s[3] / 2 for s in subs]
    ax.plot([bus_x, bus_x], [min(ys), max(ys)], color=NAVY, lw=1.8, zorder=4)
    ax.add_patch(Circle((bus_x, yc), 0.05, fc=NAVY, ec=NAVY, zorder=6))
    for s, yy in zip(subs, ys):
        arrow(ax, [(bus_x, yy), (s[0], yy)])
    merge_x = CERT[0] + CERT[2] - 0.09
    for s, yy in zip(subs, ys):
        ax.plot([s[0] + s[2], merge_x], [yy, yy], color=NAVY, lw=1.8, zorder=4)
    ax.plot([merge_x, merge_x], [min(ys), max(ys)], color=NAVY, lw=1.8, zorder=4)
    gy = center_y(BOXES["gate"])
    ax.add_patch(Circle((merge_x, gy), 0.05, fc=NAVY, ec=NAVY, zorder=6))
    arrow(ax, [(merge_x, gy), (BOXES["gate"][0], gy)])
    Gt = BOXES["gate"]
    arrow(ax, [(Gt[0] + Gt[2], gy), (OUTC[0], gy)])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig1_architecture.{ext}"), dpi=900 if ext == "png" else None)
    plt.close(fig)


# ---------------------------------------------------------------- pptx
def render_pptx():
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.oxml.ns import qn
    from lxml import etree

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rgb = lambda h: RGBColor.from_string(h.lstrip("#")[:6])
    Y = lambda y, h=0: Inches(H - y - h)  # flip y

    def box(x, y, w, h, fam, dashed=False, lw=1.3):
        fill, edge = FAM[fam]
        s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Y(y, h), Inches(w), Inches(h))
        s.adjustments[0] = 0.08
        s.fill.solid()
        s.fill.fore_color.rgb = rgb("#FFFFFF" if dashed else fill)
        s.line.color.rgb = rgb(edge)
        s.line.width = Pt(lw)
        if dashed:
            s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        s.shadow.inherit = False
        s.text_frame.text = ""
        return s

    def text(x, y, w, h, lines, size=9, bold=False, align=PP_ALIGN.CENTER):
        tb = slide.shapes.add_textbox(Inches(x), Y(y, h), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, Inches(0.02))
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = ln
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.name = "Calibri"
            r.font.color.rgb = rgb("#111111")
        return tb

    def icon(cx, cy, r, color):
        c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Y(cy - r, 0) - Inches(2 * r) + Inches(0), Inches(2 * r), Inches(2 * r))
        c.top = Inches(H - cy - r)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb("#FFFFFF")
        c.line.color.rgb = rgb(color)
        c.line.width = Pt(1.1)
        c.text_frame.text = ""

    def line(x0, y0, x1, y1, head=False, color=NAVY):
        cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(H - y0), Inches(x1), Inches(H - y1))
        cn.line.color.rgb = rgb(color)
        cn.line.width = Pt(1.8)
        if head:
            ln = cn.line._get_or_add_ln()
            ln.append(etree.SubElement(ln, qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))

    def dot(x, y):
        d = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - 0.05), Inches(H - y - 0.05), Inches(0.1), Inches(0.1))
        d.fill.solid()
        d.fill.fore_color.rgb = rgb(NAVY)
        d.line.color.rgb = rgb(NAVY)

    box(*CERT, "cert", dashed=True)
    box(*OUTC, "out", dashed=True)
    for key, (x, y, w, h, fam, ic, title, lines) in BOXES.items():
        box(x, y, w, h, fam)
        icon(x + 0.24, y + h - 0.24, 0.16, FAM[fam][1])
        text(x + 0.44, y + h - 0.40, w - 0.46, 0.32, [title], size=12, bold=True, align=PP_ALIGN.LEFT)
        text(x + 0.05, y + 0.1, w - 0.1, h - 0.55, lines, size=9.5)
    x, y, w, h = CERT
    icon(x + 0.24, y + h - 0.26, 0.16, FAM["cert"][1])
    text(x + 0.44, y + h - 0.42, w - 0.5, 0.32, ["Claim-matched certification"], size=12, bold=True, align=PP_ALIGN.LEFT)
    for (bx, by, bw, bh, t, d) in sub_boxes():
        box(bx, by, bw, bh, "cert", lw=1.1)
        text(bx, by + bh * 0.45, bw, bh * 0.45, [t], size=10, bold=True)
        text(bx, by + 0.04, bw, bh * 0.45, [d], size=9)
    x, y, w, h = OUTC
    icon(x + 0.22, y + h - 0.26, 0.15, FAM["out"][1])
    text(x + 0.40, y + h - 0.42, w - 0.42, 0.32, ["Outputs"], size=12, bold=True, align=PP_ALIGN.LEFT)
    for (bx, by, bw, bh, t) in out_boxes():
        box(bx, by, bw, bh, "out", lw=1.1)
        text(bx, by, bw, bh, t.split("\n"), size=8.5)
    box(*BAND, "band", lw=1.0)
    text(BAND[0], BAND[1], BAND[2], BAND[3], [BAND_TEXT], size=9)
    A, B = BOXES["input"], BOXES["gen"]
    line(A[0] + A[2], center_y(A), B[0], center_y(B), head=True)
    G = BOXES["gen"]
    subs = sub_boxes()
    bus_x = CERT[0] + 0.09
    yc = center_y(G)
    ys = [s[1] + s[3] / 2 for s in subs]
    line(G[0] + G[2], yc, bus_x, yc)
    line(bus_x, min(ys), bus_x, max(ys))
    dot(bus_x, yc)
    merge_x = CERT[0] + CERT[2] - 0.09
    for s, yy in zip(subs, ys):
        line(bus_x, yy, s[0], yy, head=True)
        line(s[0] + s[2], yy, merge_x, yy)
    line(merge_x, min(ys), merge_x, max(ys))
    gy = center_y(BOXES["gate"])
    dot(merge_x, gy)
    Gt = BOXES["gate"]
    line(merge_x, gy, Gt[0], gy, head=True)
    line(Gt[0] + Gt[2], gy, OUTC[0], gy, head=True)
    notes = slide.notes_slide.notes_text_frame
    notes.text = ("Figure 1. Architecture of VERDICT. Candidate rules proposed from a small table (or by an LLM) are routed "
                  "to a test that matches what each rule claims, corrected jointly with Benjamini-Hochberg, and emitted as "
                  "certified or advisory rules with their evidence metadata.")
    prs.save(os.path.join(OUT, "fig1_architecture_editable.pptx"))


if __name__ == "__main__":
    render_mpl()
    render_pptx()
    print("ok")
