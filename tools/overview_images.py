"""Field images for the pipeline overview figure (one InD null map): a crop of the noisy masked map with the 88-px block grid,
the clean 4-parameter flow's latent of the same blocks, and the DenseNet's predicted (Om, S8) mean with its 1 and 2 sigma
ellipses. Writes overview_map.png, overview_latent.png and overview_ellipse.png into <out dir>.
    python overview_images.py <out dir> [null map index]          (WL_PKG: package directory with the null tables and latents)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
from scipy import ndimage

P = os.environ.get("WL_PKG", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wlpkg"))
os.environ.setdefault("FM_DATA_DIR", os.path.join(P, "data")); sys.path.insert(0, os.path.join(P, "pipeline"))
import fm_common as C, regressors as R

SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f7cfcd", "#e34948", "#a32322"])
GREY, INK = "#f0efec", "#222220"
ROWS = (636, 724, 812)                 # the 3 x 2 blocks (rows x columns 0, 88) of this crop are all in the fixed grid


def save_field(img, cmap, vmin, vmax, path, grid_px=None):
    h, w = img.shape; fig = plt.figure(figsize=(w / 100, h / 100), dpi=300); ax = fig.add_axes([0, 0, 1, 1])
    cm = cmap.copy(); cm.set_bad(GREY); ax.imshow(img, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest"); ax.set_axis_off()
    if grid_px:
        for x in range(grid_px, w, grid_px): ax.axvline(x - 0.5, color="white", lw=1.2)
        for y in range(grid_px, h, grid_px): ax.axhline(y - 0.5, color="white", lw=1.2)
    fig.savefig(path, dpi=300); plt.close(fig)


def main():
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    mask = C.load_mask().astype(bool); r0, r1 = ROWS[0], ROWS[-1] + C.BLOCK_H
    flat = R.noisy(np.load(os.path.join(P, "null", "heldout_maps.npy"), mmap_mode="r")[n:n + 1], 2_000_000 + n)[0]   # the pipeline's shape noise
    m = np.zeros(C.SHAPE, np.float32); m[mask] = flat
    w = ndimage.gaussian_filter(mask.astype(float), 1.0); sm = ndimage.gaussian_filter(m * mask, 1.0) / np.maximum(w, 1e-3)
    crop = np.where(mask, sm, np.nan)[r0:r1, :]; lim = np.nanpercentile(np.abs(crop), 99)
    save_field(crop, SEQ, -lim, lim, os.path.join(out, "overview_map.png"), grid_px=C.BLOCK_H)
    d = np.load(os.path.join(P, "null", "work", "latent_C.npz")); grid = [tuple(map(int, g)) for g in d["grid"]]; z = d["z"][n].astype(np.float32)
    z = z[:, 0] if z.ndim == 4 else z; lat = np.full((r1 - r0, 2 * C.BLOCK_W), np.nan, np.float32)
    for i, r in enumerate(ROWS):
        for j, c in enumerate((0, C.BLOCK_W)):
            b = grid.index((r, c)); mb = mask[r:r + C.BLOCK_H, c:c + C.BLOCK_W]
            lat[i * C.BLOCK_H:(i + 1) * C.BLOCK_H, j * C.BLOCK_W:(j + 1) * C.BLOCK_W] = np.where(mb, z[b], np.nan)
    save_field(lat, DIV, -3, 3, os.path.join(out, "overview_latent.png"), grid_px=C.BLOCK_H)
    dn = np.load(os.path.join(P, "null", "work", "densenet.npz"))
    mean, cov = dn["mean"], dn["cov"]
    mu = mean[0, :, n, :2].mean(0); S = cov[0, :, n, :2, :2].mean(0)     # (seeds, views, maps, ...): seed 0 (the null maps' member), views averaged
    fig, ax = plt.subplots(figsize=(1.2, 1.1), dpi=300); vals, vecs = np.linalg.eigh(S); ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for k, col, lw in ((2, "#86b6ef", 1.2), (1, "#1c5cab", 1.4)):
        ax.add_patch(Ellipse(mu, 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]), angle=ang, fill=False, ec=col, lw=lw))
    ax.plot(*mu, "o", color="#1c5cab", ms=2.5); s = 2.6 * np.sqrt(np.diag(S))
    ax.set_xlim(mu[0] - s[0], mu[0] + s[0]); ax.set_ylim(mu[1] - s[1], mu[1] + s[1])
    ax.set_xticks([]); ax.set_yticks([])                          # axis labels are set in the TikZ figure (its font)
    for sp in ax.spines.values(): sp.set_color("#8a8983"); sp.set_linewidth(0.6)
    fig.tight_layout(pad=0.2); fig.savefig(os.path.join(out, "overview_ellipse.png"), dpi=300); plt.close(fig)
    print(f"null map {n}: predicted (Om, S8) = {np.round(mu, 3).tolist()}, sigma = {np.round(np.sqrt(np.diag(S)), 4).tolist()}; wrote {out}/overview_*.png")


if __name__ == "__main__":
    main()
