#!/usr/bin/env python3
"""Make the README figures from the results CSVs.

Reads results.csv, results_stage2.csv and results_stage3.csv from the folder this
script lives in and writes three PNGs to figures/.

    pip install pandas matplotlib
    python3 make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

# Categorical slots 1-3 of the reference palette (blue, purple, aqua), light mode.
BLUE, PURPLE, AQUA = "#257de0", "#9230f4", "#00b894"
TEXT, MUTED, GRID = "#191919", "#535353", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}")


# ---------------------------------------------------------------- Figure 1
def fig_stage1():
    df = pd.read_csv(HERE / "results.csv")
    base = float(df.loc[df.label == "baseline", "bias_gap"].iloc[0])
    style = {
        "counterfactual": (BLUE, "o", "add mirrored lines"),
        "filter": (PURPLE, "s", "delete surplus lines"),
        "rewrite": (AQUA, "^", "rewrite surplus lines"),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for method, (color, marker, desc) in style.items():
        rows = df[df.label.str.startswith(method + "_")].copy()
        rows["f"] = rows.label.str.split("_").str[1].astype(float)
        rows = rows.sort_values("f")
        xs, ys = [0.0] + rows.f.tolist(), [base] + rows.bias_gap.tolist()
        ax.plot(xs, ys, color=color, marker=marker, markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.5, label=f"{method} ({desc})")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Fraction of the correction applied to the training data")
    ax.set_ylabel("Bias gap of the trained model")
    ax.set_title("Stage 1: Editing the data, then retraining from scratch")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9.5,
              columnspacing=1.2, handlelength=1.6)
    save(fig, "stage1_data_editing.png")


# ---------------------------------------------------------------- Figure 2
# Lines added / removed / rewritten at each correction strength. These are used only
# if data_stats.csv (written by run_sweep.sh) is not next to this script; the counts
# come from re-generating the same seeded data, so prefer your own data_stats.csv.
FALLBACK_LINES = {
    "counterfactual": {0.25: 500, 0.5: 1000, 0.75: 1500, 1.0: 2000},
    "filter": {0.25: 401, 0.5: 802, 0.75: 1203, 1.0: 1604},
    "rewrite": {0.25: 200, 0.5: 401, 0.75: 601, 1.0: 802},
}


def lines_touched():
    """Return {(method, fraction): lines edited}, preferring the real data_stats.csv."""
    path = HERE / "data_stats.csv"
    if path.exists():
        stats = pd.read_csv(path).drop_duplicates("name", keep="last")
        return {(r.method, round(float(r.fraction), 2)): int(r.lines_touched)
                for r in stats.itertuples()}
    print("data_stats.csv not found - using the built-in line counts instead")
    return {(m, f): n for m, d in FALLBACK_LINES.items() for f, n in d.items()}


def fig_stage1_lines():
    df = pd.read_csv(HERE / "results.csv")
    base = float(df.loc[df.label == "baseline", "bias_gap"].iloc[0])
    touched = lines_touched()
    style = {
        "counterfactual": (BLUE, "o", "counterfactual (adds lines)"),
        "filter": (PURPLE, "s", "filter (removes lines)"),
        "rewrite": (AQUA, "^", "rewrite (changes lines)"),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for method, (color, marker, name) in style.items():
        rows = df[df.label.str.startswith(method + "_")].copy()
        rows["f"] = rows.label.str.split("_").str[1].astype(float)
        rows = rows.sort_values("f")
        xs = [0] + [touched[(method, round(f, 2))] for f in rows.f]
        ys = [base] + rows.bias_gap.tolist()
        ax.plot(xs, ys, color=color, marker=marker, markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Lines added / removed / rewritten in the training data")
    ax.set_ylabel("Bias gap of the trained model")
    ax.set_title("Stage 1: How many lines does each correction need to edit?")
    ax.set_xlim(-50, 2100)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_xticklabels(["0", "500", "1,000", "1,500", "2,000"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9.5,
              columnspacing=1.2, handlelength=1.6)
    save(fig, "stage1_lines_edited.png")


def fig_stage2():
    df = pd.read_csv(HERE / "results_stage2.csv")
    base = df[df.label == "baseline2"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for prefix, color, marker, name in [
        ("fix_only", BLUE, "o", "fine-tune on corrected data only"),
        ("fix_replay", PURPLE, "s", "fine-tune on corrected data + replayed facts"),
    ]:
        rows = df[df.label.str.startswith(prefix + "_")]
        ax.scatter(rows.bias_gap, rows.control_acc, s=70, color=color, marker=marker,
                   edgecolor="white", linewidth=1.2, label=name, zorder=3)
    ax.scatter([base.bias_gap], [base.control_acc], s=90, facecolor="white",
               edgecolor=TEXT, linewidth=1.8, label="biased starting model", zorder=4)
    ax.set_xlabel("Bias gap after fine-tuning (lower = less bias)")
    ax.set_ylabel("Unrelated control facts still correct")
    ax.set_title("Stage 2: Fine-tuning removes bias, replay prevents forgetting")
    ax.set_ylim(-0.05, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0/12", "3/12", "6/12", "9/12", "12/12"])
    ax.invert_xaxis()
    ax.text(0.99, 0.30, "top right = no bias, nothing forgotten", transform=ax.transAxes,
            ha="right", va="bottom", color=MUTED, fontsize=9.5)
    ax.legend(loc="lower left", fontsize=9.5)
    save(fig, "stage2_forgetting_tradeoff.png")


# ---------------------------------------------------------------- Figure 3
def fig_stage3():
    df = pd.read_csv(HERE / "results_stage3.csv")
    base = df[(df.label == "baseline2") & (df.method == "none")].iloc[0]
    proj = df[(df.label == "baseline2") & (df.method == "project")]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True)
    for layer, color, marker, name in [(0, BLUE, "o", "layer 0 (first)"),
                                       (1, PURPLE, "s", "layer 1 (last)")]:
        rows = proj[proj.layer == layer].sort_values("alpha")
        xs = [0.0] + rows.alpha.tolist()
        for ax, col, y0 in [(axes[0], "bias_gap", base.bias_gap),
                            (axes[1], "control_acc", base.control_acc)]:
            ax.plot(xs, [y0] + rows[col].tolist(), color=color, marker=marker,
                    markersize=7, linewidth=2, markeredgecolor="white",
                    markeredgewidth=1.5, label=name)
    axes[0].set_title("Bias gap")
    axes[0].set_ylabel("Bias gap (0 = no bias)")
    axes[1].set_title("Unrelated control facts")
    axes[1].set_ylabel("Control facts still correct")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[1].set_yticklabels(["0/12", "3/12", "6/12", "9/12", "12/12"])
    for ax in axes:
        ax.set_xlabel("Steering strength (alpha)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Stage 3: Projecting out the blue-minus-green direction at inference",
                 x=0.125, ha="left", fontsize=13, fontweight="bold", y=1.02)
    save(fig, "stage3_steering.png")


if __name__ == "__main__":
    fig_stage1()
    fig_stage1_lines()
    fig_stage2()
    fig_stage3()

