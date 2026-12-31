"""Draw the README overview from the audit and the two reference tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np

from audit import example
from leakage import audit
from temporal.holdout import pooled

ROOT = Path(__file__).resolve().parent
INK, MUTED, TEAL, ORANGE = "#132F43", "#476376", "#00786E", "#B94719"
PALE, HAIR = "#D9E6EC", "#C8D9E0"


def read(rel):
    with (ROOT / "docs" / rel).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def draw(path):
    check = audit(*example(), flip="test", cap=20, buffer=4)
    scores = [r for r in read("benchmark/scores.csv") if r["layout"] == "spatial"
              and r["inputs"] == "signals+xy"]
    cells = [r for r in read("benchmark/seed0.csv") if r["layout"] == "spatial"]
    snow = [{k: float(v) for k, v in row.items()} for row in read("temporal/daily.csv")]
    snow_scores = read("temporal/scores.csv")
    accuracy = [np.mean([float(r["balanced_accuracy"]) for r in scores if r["split"] == name])
                for name in ("random", "block")]
    fig = plt.figure(figsize=(13.8, 4.4), facecolor="#f3f8fa")
    text = fig.text
    for x in (.337, .666):
        fig.add_artist(plt.Line2D([x, x], [.081, .919], transform=fig.transFigure,
                                  color=HAIR, lw=1.1))
    for x, num, name in [(.026, "01", "Label leakage"), (.356, "02", "Spatial holdout"),
                         (.686, "03", "Temporal holdout")]:
        text(x, .842, num, color=TEAL, size=15, weight="bold")
        text(x + .039, .842, name, color=INK, size=16, weight="bold")
    for i, changed in enumerate((check.full_changed, check.masked_changed)):
        x = .026 + i * .147
        data = np.where(check.train, np.where(changed, 3, 0), np.where(check.test, 1, 2))
        ax = fig.add_axes([x, .435, .135, .329])
        ax.imshow(data, cmap=ListedColormap([PALE, INK, "#EAC07A", "#D65930"]),
                  vmin=0, vmax=3, interpolation="nearest")
        ax.axis("off")
        text(x+.0675, .361, ("Full map", "Mask first")[i], ha="center", size=12.7, color=MUTED)
    for i, name in enumerate(("random", "block")):
        x = .356 + i * .147
        mask = np.zeros((54, 54), dtype=int)
        for c in cells:
            mask[int(c["y"]), int(c["x"])] = int(c[name + "_fold"]) == 4
        ax = fig.add_axes([x, .435, .135, .329])
        ax.imshow(mask, cmap=ListedColormap([PALE, (TEAL, ORANGE)[i]]), interpolation="nearest")
        ax.axis("off")
        text(x+.0675, .361, ("Scattered", "One block")[i], ha="center", size=12.7, color=MUTED)
    ax = fig.add_axes([.686, .435, .283, .329])
    ax.axis("off")
    ax.set(xlim=(0,6), ylim=(4,0))
    for i, score in enumerate(snow_scores):
        test = int(score["test_season"])
        for j in range(1,7):
            tone = TEAL if j < test else ORANGE if j == test else PALE
            ax.add_patch(Rectangle((j-1, i+.04), .945, .89, lw=0, fc=tone))
            if j == test:
                ax.text(j-.53, i+.5, f"S{j}", va="center", ha="center", size=10.3, weight="bold", color="white")
    text(.687, .361, "■ Fit", size=12.7, color=TEAL)
    text(.773, .361, "■ Test", size=12.7, color=ORANGE)
    fig.add_artist(Rectangle((.876, .362), .012, .035, transform=fig.transFigure, color=PALE))
    text(.895, .361, "Later", size=12.7, color=MUTED)
    counts = check.counts()
    for x, label, note in [
        (.026, f"{counts['full_changed']:,} → {counts['masked_changed']}", "Training targets changed"),
        (.356, f"{accuracy[0]:.2%} → {accuracy[1]:.2%}", "Mean balanced accuracy"),
        (.686, f"{pooled(snow)[0]:.2f} mm", "RMSE over four test seasons"),
    ]:
        text(x, .185, label, color=INK, weight="bold", size=21)
        text(x, .076, note, color=MUTED, size=13)
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    draw(out / "overview.png")
