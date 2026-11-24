"""Render the PAI results (results_summary.json) as one PNG table to share with the team.

    ~/mamba_envs/pai/bin/python make_table_png.py    # -> pai_results_table.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
for _m in ("baseline", "paifix"):
    for _b in (5, 1):
        _rows = [S[f"{_m}_beam{_b}_pope_{_v}_tok10"] for _v in ("random", "popular", "adversarial")]
        S[f"{_m}_beam{_b}_pope_average_tok10"] = {k: (sum(r[k] for r in _rows) / 3 if k != "yes_ratio" else None)
                                                  for k in ("accuracy", "precision", "recall", "f1", "fpr", "yes_ratio")}

METHODS = [("baseline", "LLaVA-1.5-7B"), ("paifix", "LLaVA-1.5-7B + PAI")]  # PAI = paifix (official code with the first-token fix)
DECODINGS = [(5, "5-beam"), (1, "Greedy")]
VARIANTS = ["random", "popular", "adversarial", "average"]
POPE_COLS = [("accuracy", "Acc", True), ("precision", "Prec", True), ("recall", "Rec", True),
             ("f1", "F1", True), ("fpr", "FPR", False), ("yes_ratio", "Yes %", None)]
CHAIR_COLS = [("CHAIRs", "CHAIR_s", False), ("CHAIRi", "CHAIR_i", False), ("recall", "Recall", True),
              ("avg_words", "Words", None)]

INK, MUTED, RULE, BAND, HEAD = "#1A1A1A", "#5B6573", "#C9CED6", "#F3F5F8", "#00274C"


GREEN, RED = "#1E8E3E", "#C5221F"


def fmt(key, v):
    if v is None:
        return "\u2013"
    return f"{v:.0f}" if key == "avg_words" else f"{v * 100:.1f}"


def fmt_delta(key, d):
    """(+x) green, (-x) red, (0.0) grey; percentage points, or words for the Words column."""
    d = round(d) if key == "avg_words" else round(d * 100, 1)
    if d == 0:
        return ("(0)" if key == "avg_words" else "(0.0)"), MUTED
    s = f"{d:+.0f}" if key == "avg_words" else f"{d:+.1f}"
    return f"({s.replace('-', chr(8722))})", GREEN if d > 0 else RED


def rows_for(keys, cols):
    """Row 1: LLaVA values; row 2: PAI values with (delta vs LLaVA)."""
    base, pai = S[keys[0]], S[keys[1]]
    r1 = [(fmt(c, base[c]), None) for c, _ in cols]
    # delta of the numbers as displayed, so "89 -> 88" always reads (-1)
    shown = lambda c, v: round(v) if c == "avg_words" else round(v * 100, 1) / 100
    r2 = [(fmt(c, pai[c]), None if pai[c] is None else fmt_delta(c, shown(c, pai[c]) - shown(c, base[c])))
          for c, _ in cols]
    return [(METHODS[0][1], r1), (METHODS[1][1] + " (\u0394)", r2)]


def draw_table(ax, title, header, groups, col_x, widths):
    """groups: list of (group label, [(row label, [(value, (delta, color) or None)])])"""
    ax.set_axis_off()
    y = 0.0
    lines = []
    ax.text(0, y, title, fontsize=13, weight="bold", color=HEAD, va="top")
    y -= 0.9
    ax.text(0, y, header[0], fontsize=10, weight="bold", color=MUTED, va="top")
    for x, h in zip(col_x[1:], header[1:]):
        ax.text(x + 0.25, y, h, fontsize=10, weight="bold", color=MUTED, va="top", ha="center")
    y -= 0.55
    lines.append(y)
    for glabel, rows in groups:
        y -= 0.25
        ax.text(0, y, glabel, fontsize=10, weight="bold", color=INK, va="top", style="italic")
        y -= 0.62
        for r, (rlabel, cells) in enumerate(rows):
            if r % 2 == 1:
                ax.add_patch(plt.Rectangle((-0.1, y - 0.5), widths + 0.2, 0.62, color=BAND, zorder=0, lw=0))
            ax.text(0.15, y, rlabel, fontsize=10, color=INK, va="top")
            for x, (val, delta) in zip(col_x[1:], cells):
                ax.text(x + 0.2, y, val, fontsize=10, color=INK, va="top", ha="right")
                if delta:
                    ax.text(x + 0.27, y + 0.02, delta[0], fontsize=8.5, color=delta[1], va="top", ha="left")
            y -= 0.62
        lines.append(y + 0.05)
    for ly in lines:
        ax.plot([-0.1, widths + 0.1], [ly, ly], color=RULE, lw=0.8)
    ax.set_xlim(-0.2, widths + 0.2)
    ax.set_ylim(y - 0.2, 0.3)
    return y


def main():
    pope_cols = [(c, h) for c, h, _ in POPE_COLS]
    chair_cols = [(c, h) for c, h, _ in CHAIR_COLS]
    pope_groups = [(f"{dname}, {v}", rows_for([f"{m}_beam{b}_pope_{v}_tok10" for m, _ in METHODS], pope_cols))
                   for b, dname in DECODINGS for v in VARIANTS]
    chair_groups = [(dname, rows_for([f"{m}_beam{b}_chair_tok512" for m, _ in METHODS], chair_cols))
                    for b, dname in DECODINGS]

    fig = plt.figure(figsize=(12, 12.0))
    fig.patch.set_facecolor("white")
    ax1 = fig.add_axes([0.03, 0.215, 0.94, 0.77])
    step = 1.4
    pope_x = [0] + [3.7 + step * k for k in range(len(pope_cols))]
    width = pope_x[-1] + step
    draw_table(ax1, "POPE", ["Method"] + [h for _, h in pope_cols], pope_groups, pope_x, width)
    ax2 = fig.add_axes([0.03, 0.015, 0.94, 0.17])
    chair_x = [0] + [3.7 + step * k for k in range(len(chair_cols))]
    draw_table(ax2, "CHAIR", ["Method"] + [h for _, h in chair_cols], chair_groups, chair_x, width)
    out = HERE / "results" / "pai_results_table.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
