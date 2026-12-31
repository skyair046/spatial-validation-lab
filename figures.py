"""Render Experiment 2 from saved CSV files, without retraining."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from benchmark import INPUTS, LAYOUTS, PROTOCOLS, SIDE, paired

INK = "#142f43"
MUTED = "#456072"
LINE = "#cedce3"
RANDOM = "#00756f"
BLOCK = "#b24a1d"
BLUE = "#2c648f"


def label(fig, x, y, text, size=11, color=INK, bold=False, align="left"):
    fig.text(x, y, text, size=size, color=color, weight="bold" if bold else "normal",
             ha=align, va="center")


def plot_results(rows, path):
    """Means and per-scene paired differences, never fold-level error bars."""
    groups = [(layout, inputs, paired(rows, layout, inputs) * 100)
              for layout in LAYOUTS for inputs in INPUTS]
    count = len(groups[0][2])
    delta = [scores[:, 0] - scores[:, 1] for _, _, scores in groups]
    fig = plt.figure(figsize=(13.8, 5.5), facecolor="white")
    label(fig, .032, .91, "How much does the validation split change the score?", 20, bold=True)
    unit = "scene" if count == 1 else "scenes"
    label(fig, .032, .82, f"Random forest   /   {count} synthetic {unit}   /   "
          "9 equal folds   /   Mean out-of-fold balanced accuracy", 12, MUTED)
    for x, text, color, align in [
        (.032, "Layout", MUTED, "left"), (.187, "Inputs", MUTED, "left"),
        (.396, "Random", RANDOM, "right"), (.483, "Block", BLOCK, "right"),
        (.534, "Random minus block (pp)", MUTED, "left"), (.966, "Mean", MUTED, "right"),
    ]:
        label(fig, x, .702, text, 11, color, True, align)
    ax = fig.add_axes([.534, .155, .345, .49])
    lower = min(-2, np.floor(min(min(x) for x in delta)) - 1)
    upper = max(14, np.ceil(max(max(x) for x in delta)) + 1)
    ax.set(xlim=(lower, upper), ylim=(-.5, 3.5), yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(0, upper + .01, 4))
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=4)
    ax.grid(axis="x", color=LINE, lw=.75)
    ax.axvline(0, color=MUTED, lw=1)
    for i, (layout, inputs, scores) in enumerate(groups):
        y = .155 + (3.5 - i) * .49 / 4
        if i % 2 == 0:
            label(fig, .032, y, "Spatial" if layout == "spatial" else "Shuffled", 12, bold=True)
        important = inputs == "signals+xy"
        label(fig, .187, y, "Signals + XY" if important else "Signals", 11, INK, important)
        for x, score, color in zip((.396, .483), scores.mean(axis=0), (RANDOM, BLOCK)):
            label(fig, x, y, f"{score:.2f}%", 12, color, important, "right")
        d = delta[i]
        mean = d.mean()
        label(fig, .966, y, f"{mean:+.2f}", 12, INK, important, "right")
        offset = np.linspace(-.23, .23, len(d)) if len(d) > 1 else np.zeros(1)
        ax.plot([d.min(), d.max()], [3 - i] * 2, color=LINE, lw=2, zorder=2)
        ax.scatter(d, 3 - i + offset, s=23, c=BLUE, alpha=.73, linewidths=0, zorder=3)
        ax.scatter(mean, 3 - i, marker="D", s=67, color=INK, edgecolors="white", zorder=4)
    for y in (.645, .40, .155):
        fig.add_artist(plt.Line2D([.032, .97], [y, y], transform=fig.transFigure, color=LINE, lw=.8))
    label(fig, .032, .048, "Dots: paired differences per scene.   Diamond: mean difference.   "
          "pp: percentage points.   Shuffling keeps signal–label pairs intact.", 10.5, MUTED)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def distance_errors(bins, layout="spatial", inputs="signals+xy"):
    chosen = [r for r in bins if r["layout"] == layout and r["inputs"] == inputs]
    intervals = sorted({(int(r["min_px"]), int(r["max_px"])) for r in chosen})
    values = []
    for lo, hi in intervals:
        selected = [r for r in chosen if int(r["min_px"]) == lo and int(r["max_px"]) == hi]
        values.append([np.mean([100 * int(r[p + "_errors"]) / int(r["cells"])
                                for r in selected]) for p in PROTOCOLS])
    return intervals, np.array(values)


def fold_grid(points, kind):
    """Hold-out pixels in one fold of the example map."""
    grid = np.zeros((SIDE, SIDE), dtype=int)
    for row in points:
        grid[int(row["y"]), int(row["x"])] = int(row[kind + "_fold"]) == 4
    return grid


def plot_overview(rows, demo, path):
    """A compact README plate: an example fold next to mean scores over all scenes."""
    points = [r for r in demo if r["layout"] == "spatial"]
    scores = paired(rows, "spatial", "signals+xy")
    means = scores.mean(axis=0)
    fig = plt.figure(figsize=(8.4, 2.18), facecolor="#f2f6f8")

    def text(x, y, content, size, color=INK, bold=False, align="left"):
        label(fig, x / 840, 1 - y / 218, content, size * .72, color, bold, align)

    text(23, 24, "Mean balanced accuracy", 15, INK, True)
    maps = "map" if len(scores) == 1 else "maps"
    text(817, 24, f"Random forest + coordinates   /   {len(scores)} synthetic {maps}",
         14, MUTED, align="right")
    fig.add_artist(plt.Line2D([.5, .5], [.20, .80], transform=fig.transFigure,
                              color=LINE, lw=.75))
    for i, (kind, color, title) in enumerate(zip(
        PROTOCOLS, (RANDOM, BLOCK), ("Random pixels", "Spatial blocks")
    )):
        grid = fold_grid(points, kind)
        x = 23 + i * 420
        ax = fig.add_axes([x / 840, 42 / 218, 135 / 840, 135 / 218])
        ax.imshow(grid, cmap=ListedColormap(["#d8e4eb", color]), vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_axis_off()
        text(x + 155, 83, title, 19, INK, True)
        text(x + 152, 127, f"{means[i]:.2%}", 40, color, True)
    text(23, 196, "Color marks 324 test pixels in one fold", 13, MUTED)
    text(817, 196, "9 folds per map  /  Seed 0, fold ID 4", 13, MUTED, align="right")
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_geometry(demo, bins, path):
    count = len({r["seed"] for r in bins})
    points = [r for r in demo if r["layout"] == "spatial"]
    fig = plt.figure(figsize=(13.8, 5.75), facecolor="white")
    label(fig, .032, .915, "Scattered pixels or one missing square?", 20, bold=True)
    label(fig, .032, .828, "Same synthetic grid   /   Signals + XY   /   "
          "2,592 training and 324 test cells per fold   /   No buffer", 12, MUTED)
    for i, (kind, color, title) in enumerate(zip(
        PROTOCOLS, (RANDOM, BLOCK), ("A   Random pixels", "B   Spatial block")
    )):
        x = .032 + i * .262
        ax = fig.add_axes([x, .165, .232, .557])
        grid = fold_grid(points, kind)
        ax.imshow(grid, interpolation="nearest", cmap=ListedColormap(["#e4edf2", color]),
                  vmin=0, vmax=1)
        ax.set_axis_off()
        label(fig, x, .753, title, 12.5, color, True)
        distance = np.mean([float(row[kind + "_dist_px"]) for row in points])
        label(fig, x, .119, f"Mean nearest training cell: {distance:.2f} px", 10.5, INK)
    label(fig, .59, .753, "C   Error rate on matched cells", 12.5, INK, True)
    intervals, values = distance_errors(bins)
    ax = fig.add_axes([.62, .225, .343, .46])
    ax.spines[:].set_visible(False)
    ax.set_xlim(-.26, len(values) - .74)
    top = max(40, np.ceil((values.max() + 4) / 10) * 10)
    ax.set_ylim(0, top)
    ticks = np.arange(0, top + 1, 10)
    ax.set_yticks(ticks, [f"{n:.0f}%" for n in ticks])
    ax.set_xticks(range(len(intervals)),
                  [f"{a}" if a == b else f"{a}–{b}" for a, b in intervals])
    ax.tick_params(axis="both", length=0, pad=6, colors=MUTED, labelsize=10)
    ax.grid(axis="y", lw=.75, color=LINE)
    for j, (color, marker) in enumerate(((RANDOM, "o"), (BLOCK, "s"))):
        ax.plot(values[:, j], color=color, lw=2.1, marker=marker, markersize=6)
        for i, val in enumerate(values[:, j]):
            ax.annotate(f"{val:.1f}", (i, val), xytext=(0, 10 if j else -16),
                        textcoords="offset points", ha="center", color=color, fontsize=10.5)
    label(fig, .79, .119, "Distance to training under block CV (px)", 11, INK, align="center")
    unit = "scene" if count == 1 else "scenes"
    label(fig, .032, .043, "A–B: colour marks the test cells in fold 4, seed 0. "
          "Mean distances use all folds. "
          f"C: ordinary error rates over {count} {unit}, not balanced accuracy.",
          10.3, MUTED)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def render(folder):
    """Use the same saved values and seed order for fresh runs and CSV replays."""
    def read(file):
        with (folder / file).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    rows, demo = read("scores.csv"), read("seed0.csv")
    plot_overview(rows, demo, folder / "overview.png")
    plot_results(rows, folder / "comparison.png")
    plot_geometry(demo, read("distance.csv"), folder / "geometry.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("output/benchmark"))
    render(parser.parse_args().folder)
