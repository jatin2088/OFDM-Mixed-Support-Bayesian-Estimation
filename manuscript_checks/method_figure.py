"""Draw the support retrieval schematic directly as a vector PDF."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw(output: Path) -> None:
    plt.rcParams.update(
        {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42}
    )
    figure, axis = plt.subplots(figsize=(7.1, 1.95))
    figure.subplots_adjust(left=0, bottom=0, right=1, top=1)
    axis.set(xlim=(0, 7.1), ylim=(0, 1.95))
    axis.axis("off")
    ink = "#142838"
    edge = "#4d6474"

    def box(x, y, width, height, title, detail, fill):
        axis.add_patch(
            FancyBboxPatch(
                (x, y), width, height, boxstyle="round,pad=0.035,rounding_size=0.055",
                linewidth=0.8, edgecolor=edge, facecolor=fill, zorder=2,
            )
        )
        axis.text(x + width / 2, y + height * 0.62, title, ha="center", va="center",
                  fontsize=10, color=ink, zorder=3)
        axis.text(x + width / 2, y + height * 0.28, detail, ha="center", va="center",
                  fontsize=8.5, color=ink, zorder=3)

    def arrow(start, end):
        axis.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=9,
                color=edge, linewidth=0.85, shrinkA=0, shrinkB=0, zorder=1,
            )
        )

    box(0.09, 0.39, 1.02, 0.60, "Pilot data", r"$\mathbf{y},\, \sigma^2,\,\mathbf{C}$", "#f6f8fa")
    box(1.37, 1.37, 1.94, 0.46, "Always retained",
        " Small masks and all intervals", "#ecf2f6")
    box(1.37, 0.74, 1.94, 0.46, "Nominal precision ranking",
        "All subsets of its top eight", "#edf6f2")
    box(1.37, 0.11, 1.94, 0.46, "Robust EM residual ranking",
        "All subsets of its top eight", "#edf6f2")
    box(3.68, 0.64, 1.25, 0.64, "Union of masks", "Remove duplicates", "#f6f8fa")
    box(5.24, 0.64, 1.76, 0.64, "Posterior channel mean",
        "Mixed prior and three powers", "#ecf2f6")
    arrow((1.15, 0.75), (1.335, 0.96))
    arrow((1.15, 0.65), (1.335, 0.34))
    for source_height, target_height in ((1.60, 1.15), (0.97, 0.97), (0.34, 0.77)):
        arrow((3.35, source_height), (3.645, target_height))
    arrow((4.97, 0.96), (5.205, 0.96))

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, metadata={"Title": "OFDM interference support retrieval", "CreationDate": None})
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
