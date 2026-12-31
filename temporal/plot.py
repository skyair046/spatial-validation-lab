"""Draw the chronological split, per-season errors and four held-out traces."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

INK, SLATE, TEAL, AMBER = "#132F43", "#486577", "#00796F", "#BF531C"
PALE, RULE = "#E0EBF0", "#CDDEE6"


def draw(scores, daily, path):
    fig = plt.figure(figsize=(12.4, 7.1), facecolor="#F5F9FB")
    text = fig.text
    text(.038, .924, "One more season, one new test", color=INK, size=20, weight="bold")
    text(.963, .928, "Synthetic snow   /   365 days per season", color=SLATE, size=13, ha="right")
    text(.038, .83, "Seasons available at each fit", size=14, weight="bold", color=INK)
    text(.52, .83, "Test error  /  RMSE in mm", size=14, weight="bold", color=INK)
    matrix = fig.add_axes([.038, .51, .405, .245])
    matrix.set(xlim=(-.1, 6), ylim=(4, 0))
    matrix.axis("off")
    bars = fig.add_axes([.52, .51, .44, .245])
    bars.set(xlim=(-14, max(max(s["hbv_rmse_mm"], s["calendar_rmse_mm"]) for s in scores) * 1.2),
             ylim=(4, 0))
    bars.axis("off")
    for r, score in enumerate(scores):
        k = score["test_season"]
        for s in range(1, 7):
            color = TEAL if s < k else AMBER if s == k else PALE
            matrix.add_patch(Rectangle((s - 1, r + .09), .92, .82, color=color, linewidth=0))
            matrix.text(s - .54, r + .5, f"S{s}", color="white" if s <= k else SLATE,
                        ha="center", va="center", size=11, weight="bold" if s == k else "normal")
        bars.text(-12, r+.5, f"S{k}", color=INK, weight="bold", va="center", size=12)
        for offset, key, color in [(.31, "hbv_rmse_mm", TEAL), (.72, "calendar_rmse_mm", SLATE)]:
            value = score[key]
            bars.barh(r + offset, value, left=0, height=.26, color=color)
            bars.text(value + 1.55, r + offset, f"{value:.2f}", fontsize=10.5, color=color,
                      weight="bold" if color == TEAL else "normal", va="center")
    for x, color, label in [(.038, TEAL, "Fit"), (.13, AMBER, "Test"), (.232, SLATE, "Not used yet"),
                             (.52, TEAL, "HBV"), (.65, SLATE, "Past calendar mean")]:
        swatch = PALE if label == "Not used yet" else color
        fig.add_artist(Rectangle((x, .777), .010, .018, transform=fig.transFigure, color=swatch))
        text(x + .017, .777, label, color=color, size=11.5)
    text(.038, .429, "Daily solid snow  /  mm of water equivalent", size=14, weight="bold", color=INK)
    ax = fig.add_axes([.086, .108, .874, .275], facecolor="none")
    n = len(daily)
    d = n // len(scores)
    ax.set(xlim=(0, n), ylim=(0, max(max(row[k] for k in ("target_mm", "hbv_mm", "calendar_mm"))
                                       for row in daily) * 1.09))
    ax.set_xticks([d * (i + .5) for i in range(len(scores))],
                  [f"Season {s['test_season']}" for s in scores])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=.75)
    ax.tick_params(length=0, pad=8, colors=SLATE, labelsize=11)
    ax.spines[:].set_visible(False)
    for x in range(d, n, d):
        ax.axvline(x, color=RULE, lw=1.15)
    for key, label, color, stroke, width in [
        ("target_mm", "Target", INK, "-", 2.0),
        ("hbv_mm", "HBV", TEAL, "-", 1.65),
        ("calendar_mm", "Calendar", SLATE, "--", 1.3),
    ]:
        ax.plot([row[key] for row in daily], color=color, lw=width, ls=stroke, label=label)
    handles = [Line2D([], [], c=l.get_color(), ls=l.get_linestyle(), lw=2.3,
                      label=l.get_label()) for l in ax.lines if not l.get_label().startswith("_")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.965, .44), frameon=False,
               labelcolor=SLATE, ncol=3, columnspacing=1.2, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
