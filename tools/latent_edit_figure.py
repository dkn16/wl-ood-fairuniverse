"""Figure of the latent-space edit (latent_edit.py output): (a) observed map, (b) map decoded from the edited latent, (c) their
difference, all smoothed with a 2-px Gaussian inside the mask.
    python latent_edit_figure.py <latent_edit .npz> <out stem>          -> <out stem>.pdf and .png"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

INK, MUTED, GRID = "#222220", "#6b6a65", "#d9d8d3"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f7cfcd", "#e34948", "#a32322"])
BLOCK = 88


def smooth(img, mask, sigma=2.0):
    """Gaussian smoothing normalised inside the mask (no leakage of the zeros outside it); NaN outside."""
    w = ndimage.gaussian_filter(mask.astype(float), sigma); s = ndimage.gaussian_filter(img * mask, sigma) / np.maximum(w, 1e-3)
    return np.where(mask, s, np.nan)


def block_ps(img, mask, grid, nb=10):
    ky, kx = np.meshgrid(np.fft.fftfreq(BLOCK), np.fft.fftfreq(BLOCK), indexing="ij"); k = np.hypot(kx, ky); edges = np.linspace(0, 0.5, nb + 1)
    ps = []
    for r, c in grid:
        f = np.abs(np.fft.fft2(img[r:r + BLOCK, c:c + BLOCK] * mask[r:r + BLOCK, c:c + BLOCK])) ** 2
        ps.append([f[(k >= edges[i]) & (k < edges[i + 1]) & (k > 0)].mean() for i in range(nb)])   # the block mean (k = 0) excluded
    return np.mean(ps, 0), edges


def main():
    d = np.load(sys.argv[1]); stem = sys.argv[2]
    o, e, cov = d["orig"], d["edit"], d["covered"]; diff = o - e
    import os; sys.path.insert(0, os.environ.get("WL_PIPELINE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wlpkg", "pipeline")))
    import fm_common as C; grid = C.fixed_block_grid()   # the 20 fixed blocks (needs FM_DATA_DIR for the mask)
    so, se, sd = smooth(o, cov), smooth(e, cov), smooth(diff, cov)
    lim = np.nanpercentile(np.abs(np.concatenate([so[cov], se[cov]])), 99.5); dl = np.nanpercentile(np.abs(sd[cov]), 99.5)

    plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "font.family": "sans-serif"})
    fig = plt.figure(figsize=(7.0, 3.4), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 0.025])
    pexp = lambda v: f"{v / 10 ** np.floor(np.log10(v)):.1f}$\\times$10$^{{{int(np.floor(np.log10(v)))}}}$"
    pdf = "mode" in d.files and str(d["mode"]).startswith("pdf")
    titles = [(f"(a) Observed map: latent amplitude {(float(d['amp']) - float(d['target'])) / float(d['sigma']):+.1f}$\\sigma$ "
               f"(p = {pexp(float(d['p']))}), latent PDF p = {pexp(float(d['p_pdf']))}") if pdf else
              (f"(a) Observed map: latent amplitude {float(d['amp']):.4f}, expected {float(d['target']):.4f} "
               f"({(float(d['amp']) - float(d['target'])) / float(d['sigma']):+.1f}$\\sigma$, p = {pexp(float(d['p']))})"),
              (f"(b) Decoded from the latent with matched amplitude and PDF: p = {float(d['p_edit']):.2f} and {float(d['p_pdf_edit']):.2f}" if pdf else
               f"(b) Decoded from the edited latent: amplitude {float(d['amp_edit']):.4f} (p = {float(d['p_edit']):.2f})"),
              "(c) Difference (a) $-$ (b)"]
    for i, (img, cmap, vmin, vmax, unit) in enumerate([(so, SEQ, -lim, lim, "$\\kappa$"), (se, SEQ, -lim, lim, "$\\kappa$"), (sd, DIV, -dl, dl, "$\\Delta\\kappa$")]):
        ax = fig.add_subplot(gs[i, 0]); cm = cmap.copy(); cm.set_bad("#f0efec")
        im = ax.imshow(img.T, origin="lower", cmap=cm, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
        ax.set_title(titles[i], loc="left", fontsize=8, color=INK); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[i, 1])); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=2, colors=MUTED); cb.set_label(unit, fontsize=8)
    fig.savefig(stem + ".pdf"); fig.savefig(stem + ".png", dpi=200); print("wrote", stem + ".pdf/.png")


if __name__ == "__main__":
    main()
