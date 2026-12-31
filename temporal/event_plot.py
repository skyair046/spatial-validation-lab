"""Optional: regenerate the README figure using the 12-day reference."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .check import ROOT, DOCS, compare, event, numeric_output

INK, DIM = "#122e43", "#456377"
MELT, RELEASE, ICE, WATER = "#007974", "#b84b1f", "#245678", "#6cced4"


def figure():
    reference = numeric_output(DOCS / "octave-event.csv")
    _, _, output = compare([event()], reference)
    steps = output[0]
    days = range(1, len(steps) + 1)
    fig = plt.figure(figsize=(12, 5.65), facecolor="#f4f8fa")
    fig.text(.036, .905, "From snowfall to soil input", color=INK, fontsize=20, weight="bold")
    fig.text(.96, .913, "Synthetic event   /   12 days", ha="right", color=DIM, fontsize=13)
    for ix, title in enumerate(("Water in the pack  ·  mm", "Daily fluxes  ·  mm/day")):
        left = .036 + .49 * ix
        fig.text(left, .786, title, fontsize=14, color=INK, weight="bold")
        ax = fig.add_axes([left+.034, .28, .404, .36], facecolor="none")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7e4eb")
        ax.set_xlim(.35, 12.65)
        ax.set_xticks(list(days))
        ax.tick_params(labelsize=10, length=0, colors=DIM, pad=5)
        for d in (3, 5):
            ax.axvspan(d-.48, d+.48, color="#f8dfa8", alpha=.6, linewidth=0, zorder=0)
            ax.get_xticklabels()[d-1].set_weight("bold")
            ax.get_xticklabels()[d-1].set_color(INK)
        if not ix:
            ice = [s.solid for s in steps]
            ax.bar(days, ice, width=.65, color=ICE, label="Solid snow")
            ax.bar(days, [s.liquid for s in steps], bottom=ice, width=.65, color=WATER,
                   label="Retained liquid")
            ax.set(ylim=(0, 27), yticks=[0, 5, 10, 15, 20, 25])
        else:
            ax.bar([d-.18 for d in days], [s.melt for s in steps], width=.34, color=MELT, label="Melt")
            ax.bar([d+.18 for d in days], [s.release for s in steps], width=.34,
                   color=RELEASE, label="Release to soil")
            ax.set(ylim=(0, 17), yticks=[0, 4, 8, 12, 16])
        ax.legend(ncol=2, frameon=False, bbox_to_anchor=(0, 1.02), loc="lower left",
                  handlelength=1, handletextpad=.5, columnspacing=1.3, borderaxespad=0,
                  fontsize=11.5, labelcolor=DIM)
    fig.text(.036, .103, f"Day 3    {steps[2].melt:g} mm melted", weight="bold", color=MELT, size=14)
    fig.text(.036, .048, "All of it stayed in the snowpack.", color=DIM, size=12)
    fig.text(.526, .103, f"Day 5    {steps[4].release:.2f} mm released", weight="bold",
             color=RELEASE, size=14)
    fig.text(.526, .048, "Rain filled the pack. No snow melted.", color=DIM, size=12)
    out = ROOT / "output" / "temporal" / "parity"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "event.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()
