import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from baseline_model import calculate_stability
import numpy as np


def plot_phase_portrait(ratio, K_s, K_p, r_s, r_p, alpha_sp, alpha_ps,
                        equilibria, out_dir):
    """
    Draws a phase portrait for the Lotka-Volterra competition model:
      dS/dt = r_s * S * (1 - (S + alpha_sp * P) / K_s)
      dP/dt = r_p * P * (1 - (P + alpha_ps * S) / K_p)

    Shows:
      - Streamplot of the vector field
      - S- and P-nullclines
      - All fixed points, coloured by feasibility and stability
    """

    # --- plot bounds: a bit beyond the larger carrying capacity ---
    max_K = max(K_s, K_p)
    ax_max = max_K * 1.4
    S_grid = np.linspace(0, ax_max, 300)
    P_grid = np.linspace(0, ax_max, 300)
    SS, PP = np.meshgrid(S_grid, P_grid)

    # --- vector field ---
    dS = r_s * SS * (1 - (SS + alpha_sp * PP) / K_s)
    dP = r_p * PP * (1 - (PP + alpha_ps * SS) / K_p)

    fig, ax = plt.subplots(figsize=(6.8, 5))

    # Streamlines colored by speed |(dS/dt, dP/dt)|. Log scale, because speed
    # falls to 0 at every fixed point and is large far from them.
    speed = np.hypot(dS, dP)
    positive = speed[speed > 0]
    vmin = max(np.percentile(positive, 2), positive.max() * 1e-4)
    norm = LogNorm(vmin=vmin, vmax=positive.max())
    speed_cmap = LinearSegmentedColormap.from_list(
        "speed_grey", ["#d7d6d2", "#7a7973", "#1f1e1c"])   # one hue, light = slow, dark = fast
    strm = ax.streamplot(
        S_grid, P_grid, dS, dP,
        density=1.2, linewidth=0.9, color=np.clip(speed, vmin, None),
        cmap=speed_cmap, norm=norm, arrowsize=0.9
    )
    cbar = fig.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Speed |(dS/dt, dP/dt)|  (abundance per year, log scale)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # --- nullclines ---
    # S-nullcline (dS/dt = 0, S > 0): P = (K_s - S) / alpha_sp
    if alpha_sp != 0:
        P_null_S = (K_s - S_grid) / alpha_sp
        mask_s = (P_null_S >= 0) & (S_grid >= 0)
        ax.plot(S_grid[mask_s], P_null_S[mask_s],
                color="#2166ac", lw=1.8, label="S-nullcline")

    # P-nullcline (dP/dt = 0, P > 0): P = K_p - alpha_ps * S
    P_null_P = K_p - alpha_ps * S_grid
    mask_p = (P_null_P >= 0) & (S_grid >= 0)
    ax.plot(S_grid[mask_p], P_null_P[mask_p],
            color="#d6604d", lw=1.8, label="P-nullcline")

    # axes as trivial nullclines
    ax.axhline(0, color="#2166ac", lw=1.0, ls="--", alpha=0.5)
    ax.axvline(0, color="#d6604d", lw=1.0, ls="--", alpha=0.5)

    # --- fixed points ---
    marker_styles = {
        "Extinction":  ("o", 80),
        "SA-only":     ("s", 80),
        "PA-only":     ("^", 80),
        "Coexistence": ("D", 90),
    }

    stability_color = {
        "Stable":                    "#1a9850",
        "Unstable":                  "#d73027",
        "Saddle":                    "#f46d43",
        "Inconclusive / Non-hyperbolic": "#984ea3",
    }

    plotted_fps = []
    for name, values in equilibria.items():
        if values is None:
            continue
        S_fp, P_fp = values
        feasible = S_fp >= 0 and P_fp >= 0

        _, stab = calculate_stability(
            S_fp, P_fp, r_s, r_p, K_s, K_p, alpha_sp, alpha_ps
        )

        marker, size = marker_styles.get(name, ("o", 80))
        color = stability_color.get(stab, "grey")
        edgecolor = "black" if feasible else "grey"
        alpha_val = 1.0 if feasible else 0.35

        ax.scatter(S_fp, P_fp, s=size, marker=marker,
                   color=color, edgecolors=edgecolor,
                   linewidths=1.2, zorder=5, alpha=alpha_val)

        label_text = f"{name}\n({stab})"
        if not feasible:
            label_text += "\n[infeasible]"

        # nudge labels so they don't overlap the marker
        offset_S = ax_max * 0.03
        offset_P = ax_max * 0.03
        ax.annotate(
            label_text,
            xy=(S_fp, P_fp),
            xytext=(S_fp + offset_S, P_fp + offset_P),
            fontsize=6.5,
            color="black" if feasible else "grey",
            va="bottom",
        )
        plotted_fps.append((name, stab, feasible))

    # --- legend patches for stability colours ---
    legend_elements = [
        mpatches.Patch(color="#1a9850", label="Stable"),
        mpatches.Patch(color="#d73027", label="Unstable"),
        mpatches.Patch(color="#f46d43", label="Saddle"),
        mpatches.Patch(color="#984ea3", label="Inconclusive"),
        plt.Line2D([0], [0], color="#2166ac", lw=1.8, label="S-nullcline"),
        plt.Line2D([0], [0], color="#d6604d", lw=1.8, label="P-nullcline"),
    ]
    ax.legend(handles=legend_elements, fontsize=7, loc="upper right",
              framealpha=0.85)

    ax.set_xlim(0, ax_max)
    ax.set_ylim(0, ax_max)
    ax.set_xlabel("S (SA population)", fontsize=10)
    ax.set_ylabel("P (PA population)", fontsize=10)
    ax.set_title(
        f"Phase Portrait  |  Kp/Ks = {ratio:.4g}\n"
        f"αsp={alpha_sp:.4f}, αps={alpha_ps:.4f}, "
        f"Ks={K_s:.4f}, Kp={K_p:.4f}, rs={r_s:.3g}, rp={r_p:.3g}",
        fontsize=9
    )
    ax.set_aspect("equal")

    fname = os.path.join(out_dir, f"phase_portrait_ratio_{ratio}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")