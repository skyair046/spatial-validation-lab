"""Reproduce a spatial label-leakage experiment without downloading data."""

import argparse
import csv
from pathlib import Path

import numpy as np

from leakage import audit

SCOPES = {"test": "test area only", "buffer": "buffer only", "all": "test area + buffer"}
WIDTHS = (0, 2, 4, 8, 12, 16, 20)


def example():
    """Two classes, an undulating boundary and an isolated lens. No real coordinates."""
    row, col = np.indices((124, 160))
    horizon = 58 + 16 * np.sin(col / 22) + 9 * np.sin(col / 11)
    labels = (row < horizon) | ((col - 113) ** 2 + (row - 92) ** 2 < 18**2)
    test = (row >= 20) & (row < 103) & (col >= 48) & (col < 108)
    return labels, test


def sweep(labels, test, widths, cap):
    for width in widths:
        for scope in SCOPES:
            result = audit(labels, test, buffer=width, cap=cap, flip=scope)
            yield {"buffer_px": width, "cap_px": cap, "flip": scope, **result.counts()}


def draw(result, buffer, cap, flip, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    ink, secondary = "#122f43", "#486172"
    palette = ["#dce8ed", "#193950", "#ffc45a", "#d24630", "#1a8379", "#b7c4cc"]
    cmap = ListedColormap(palette)
    background = np.where(result.test, 1, 2)

    def field(content):
        return np.where(result.train, content, background)

    c = result.counts()
    n = c["train"]
    panels = [
        ("A   Use the full map", field(np.where(result.full_changed, 3, 0)),
         c["full_changed"], "changed", palette[3] if c["full_changed"] else ink),
        ("B   Mask before computing", field(np.where(result.masked_changed, 3, 0)),
         c["masked_changed"], "changed", ink),
        ("C   Check distance reliability", field(np.where(result.reliable, 4, 5)),
         c["reliable"], "retained", palette[4]),
    ]
    fig = plt.figure(figsize=(13.8, 6.45), facecolor="white")
    fig.text(.032, .915, "Can unseen labels change training targets?", fontsize=21,
             fontweight="bold", color=ink)
    fig.text(.032, .853, f"Synthetic raster   /   Flip: {SCOPES[flip]}   /   "
             f"Buffer: {buffer} px   /   Distance cap: {cap} px   /   {n:,} training cells",
             fontsize=12, color=secondary)
    for i, (title, grid, count, verb, color) in enumerate(panels):
        left = .032 + i * .318
        ax = fig.add_axes([left, .243, .3, .5])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        ax.set_axis_off()
        fig.text(left, .766, title, color=ink, fontsize=13, fontweight="bold")
        fig.text(left, .184, f"{count:,} {verb}  ({count / n:.2%})",
                 fontsize=14, fontweight="bold", color=color)

    key = ["Unchanged", "Test area", "Buffer", "Changed", "Retained", "Excluded"]
    handles = [Patch(facecolor=c, label=k) for k, c in zip(key, palette)]
    fig.legend(handles=handles, ncol=len(key), loc="center", bbox_to_anchor=(.5, .108),
               frameon=False, fontsize=11, handlelength=1.25, labelcolor=ink)
    fig.text(.5, .028, "A and B use identical training cells. C is a separate filter, "
             "not a change in model accuracy.", ha="center", color=secondary, fontsize=11)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffer", type=int, default=4, help="buffer width in pixels")
    parser.add_argument("--cap", type=int, default=20, help="distance cap in pixels")
    parser.add_argument("--flip", choices=SCOPES, default="test", help="which labels to flip")
    parser.add_argument("--out", type=Path, default=Path("output"), help="output directory")
    args = parser.parse_args()
    labels, test = example()
    try:
        result = audit(labels, test, buffer=args.buffer, cap=args.cap, flip=args.flip)
    except ValueError as exc:
        parser.error(str(exc))

    c = result.counts()
    print(f"Flip: {SCOPES[args.flip]} | buffer={args.buffer} px | cap={args.cap} px")
    for key, label in [("full_changed", "Full map"), ("masked_changed", "Train only"),
                       ("reliable", "Reliable targets")]:
        print(f"{label:17} {c[key]:>6,} / {c['train']:,}  ({c[key] / c['train']:.2%})")
    if c["masked_changed"]:
        raise RuntimeError("Non-training labels affected a training-only target.")

    args.out.mkdir(parents=True, exist_ok=True)
    draw(result, args.buffer, args.cap, args.flip, args.out / "audit.png")
    widths = sorted(set(WIDTHS) | {args.buffer})
    rows = list(sweep(labels, test, widths, args.cap))
    with (args.out / "sweep.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out / 'audit.png'} and {args.out / 'sweep.csv'}")


if __name__ == "__main__":
    main()
