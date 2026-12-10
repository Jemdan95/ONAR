"""Draw the maximum-posterior spectrum and retained ensemble samples."""
import corner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .model import abmag_to_fnu_mjy
from .retrieval import LIMITS

LABELS = [r"$T_{\rm eff}$ (K)", r"$R$ ($R_J$)", r"$\log g$ (cgs)",
          r"$f_{\rm sed}$", r"$M_{\rm cloud}$ (solar)"]


def draw(folder):
    spec = pd.read_csv(folder / "spectrum.csv")
    obs = pd.read_csv(folder / "photometry.csv")
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    wave = spec.wavelength_um * 1000
    for part, color, style in (("total", "black", "-"), ("thermal", "#d95f02", "--"),
                               ("reflected", "#1b9e77", "--")):
        ax.plot(wave, spec[f"{part}_contrast"], style, color=color,
                lw=2.4 if part == "total" else 2, label=f"Best-fit {part}")

    points = []
    for row in obs.itertuples():
        value, error = row.value, row.sigma
        if not row.kind.startswith("contrast"):
            # Figure 16 uses the best-fit band flux / band contrast for display.
            stellar_flux = row.flux_mjy / row.contrast
            if not np.isfinite(stellar_flux) or stellar_flux <= 0:
                raise ValueError(f"Invalid band stellar normalization for {row.band}")
            if row.kind == "abmag":
                value = abmag_to_fnu_mjy(row.value)
                error = np.array([[value - abmag_to_fnu_mjy(row.value + row.sigma)],
                                  [abmag_to_fnu_mjy(row.value - row.sigma) - value]])
            value, error = value / stellar_flux, error / stellar_flux
        points.append(value)
        x = row.wavelength_um * 1000
        ax.errorbar(x, value, yerr=error, uplims=row.kind in LIMITS, fmt="o",
                    color="#377eb8", ms=5, capsize=3, zorder=4)
        ax.annotate(str(row.band), (x, value), xytext=(0, 9), textcoords="offset points",
                    ha="center", rotation=35, fontsize=8)
    if min(points) > 0:
        ax.set_yscale("log")
        ax.set_ylim(min(1e-11, min(points) / 3), max(max(points), spec.total_contrast.max()) * 4)
    ax.set_xlim(min(450, obs.wavelength_um.min() * 950),
                max(1650, obs.wavelength_um.max() * 1050))
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel(r"Planet-star contrast, $F_p/F_\star$")
    ax.set_title(" + ".join(c.upper() for c in ("vis", "nir") if c in set(obs.channel)))
    ax.legend(fontsize=9)
    fig.savefig(folder / "spectrum.png", dpi=200)
    plt.close(fig)

    with np.load(folder / "chain.npz", allow_pickle=False) as saved:
        # emcee starts its thinned slice at discard + thin - 1.
        keep = slice(int(saved["burn"]) + int(saved["thin"]) - 1, None, int(saved["thin"]))
        chain = saved["chain"][keep][np.isfinite(saved["log_prob"][keep])]
    fig = corner.corner(chain, labels=LABELS, show_titles=True, title_fmt=".2g",
                        bins=max(4, min(30, int(np.sqrt(len(chain)) / 2))),
                        plot_contours=len(chain) >= 250, plot_density=len(chain) >= 250,
                        plot_datapoints=True, data_kwargs={"alpha": 0.6, "ms": 2})
    fig.savefig(folder / "corner.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
