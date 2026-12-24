"""Figure 1: one sample of the quartic model and two rescaled windows."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
paper = here  # the figure sits next to the tex
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif",
                     "mathtext.fontset": "cm", "font.size": 9})

pts = np.loadtxt(os.path.join(here, "sample_points.csv"), delimiter=",")
z = pts[:, 0] + 1j * pts[:, 1]
N, t, W = 1500, 1.0, 5.0


def rho(x):
    return (2.0 + 8.0 * t * abs(x) ** 2) / (2 * np.pi)


centres = [0.0 + 0.0j, 0.48 + 0.0j]
fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.35), gridspec_kw={"wspace": 0.12})
ax[0].plot(z.real, z.imag, ".", ms=1.3, color="black")
R = np.sqrt(0.5)
th = np.linspace(0, 2 * np.pi, 400)
ax[0].plot(R * np.cos(th), R * np.sin(th), "-", lw=0.6, color="0.45")
for k, x0 in enumerate(centres):
    rad = W / np.sqrt(N * rho(x0))
    ax[0].plot(x0.real + rad * np.cos(th), x0.imag + rad * np.sin(th), "-", lw=0.9, color="black")
    ax[0].text(x0.real, x0.imag + rad + 0.04, "AB"[k], ha="center", va="bottom", fontsize=9,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    w = (z - x0) * np.sqrt(N * rho(x0))
    w = w[np.abs(w) <= W]
    print("window", "AB"[k], "points", len(w), "area", round(np.pi * W * W, 1))
    ax[k + 1].plot(w.real, w.imag, ".", ms=4.0, color="black")
    ax[k + 1].plot(W * np.cos(th), W * np.sin(th), "-", lw=0.7, color="black")
    ax[k + 1].set_title(["(b) window A rescaled", "(c) window B rescaled"][k], fontsize=9)
ax[0].set_title("(a) the gas and two windows", fontsize=9)
for a in ax:
    a.set_aspect("equal")
    a.axis("off")
fig.savefig(os.path.join(paper, "fig_windows.pdf"), bbox_inches="tight", pad_inches=0.02)
