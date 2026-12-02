"""
High-resolution (600 dpi, transparent background) versions of two poster equation images,
typeset in Computer Modern like the originals:

    poster_variables.png    the variable list next to the model equations (9.26 x 3.60 in on the poster)
    poster_constraints.png  the fitting constraints box (4.73 x 4.86 in on the poster)

Output: results/dupavg/poster_option2/
Usage (from the CF_Math folder): python analysis/poster_equation_images.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "dupavg", "poster_option2")
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                     "axes.formatter.use_mathtext": True, "text.color": "#000000"})
DPI = 600


def variables():
    rows = [(r"$t$", "Time"),
            (r"$S$", r"Population of SA at time $t$"),
            (r"$P$", r"Population of PA at time $t$"),
            (r"$r_s$", "Intrinsic per-capita growth rate of SA"),
            (r"$r_p$", "Intrinsic per-capita growth rate of PA"),
            (r"$K_s$", "Carrying capacity of SA"),
            (r"$K_p$", "Carrying capacity of PA"),
            (r"$\alpha_{sp}$", "Competitive effect of PA on SA"),
            (r"$\alpha_{ps}$", "Competitive effect of SA on PA")]
    fig = plt.figure(figsize=(9.26, 3.60))
    n = len(rows)
    for i, (sym, desc) in enumerate(rows):
        y = 1 - (i + 0.5) / n
        fig.text(0.055, y, sym, fontsize=29, ha="center", va="center")
        fig.text(0.13, y, desc, fontsize=28, ha="left", va="center")
    path = os.path.join(OUT, "poster_variables.png")
    fig.savefig(path, dpi=DPI, transparent=True)
    plt.close(fig)
    return path


def constraints():
    fig = plt.figure(figsize=(4.73, 4.86))
    fig.text(0.02, 0.93, r"$\mathbf{Constraints}$", fontsize=32, ha="left", va="center")
    fig.text(0.02, 0.76, r"$r_s,\ r_p \geq 0$", fontsize=32, ha="left", va="center")
    fig.text(0.02, 0.62, r"$\alpha_{sp}\,\alpha_{ps} < 1$", fontsize=32, ha="left", va="center")
    fig.text(0.02, 0.43, r"$\dfrac{\alpha_{sp} K_p}{K_s} < 1$", fontsize=32, ha="left", va="center")
    fig.text(0.60, 0.43, r"$S^* > 0$", fontsize=32, ha="left", va="center")
    fig.text(0.02, 0.17, r"$\dfrac{\alpha_{ps} K_s}{K_p} < 1$", fontsize=32, ha="left", va="center")
    fig.text(0.60, 0.17, r"$P^* > 0$", fontsize=32, ha="left", va="center")
    path = os.path.join(OUT, "poster_constraints.png")
    fig.savefig(path, dpi=DPI, transparent=True)
    plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for p in (variables(), constraints()):
        print("Saved", p)
