"""
Synthetic distortions of simulated convergence maps, for a discriminator trained to tell "simulation as generated" from "the same
simulation distorted" (6 Oct, user's go-ahead). Families mimic the challenge text ("alternative physical models", "variations in
simulation fidelity", observational systematics) without knowledge of the real OoD classes; strengths are log-uniform from subtle
to obvious (strength in [0, 1] maps to [lo, hi] log-uniformly), so the discriminator learns a graded response.

  spectral     ps_tilt        multiply Fourier amplitudes by (k / k_20px)^alpha, variance restored        alpha +-[0.02, 0.25]
               band_small     power of wavelengths < 8 px scaled by 1 + a                                  a +-[0.05, 0.5]
               band_large     power of wavelengths > 100 px scaled by 1 + a                                a +-[0.1, 0.8]
  fidelity     smooth         Gaussian smoothing                                                           sigma [0.4, 2.5] px
               gaussianise    mix with a Gaussian field of the same power spectrum (random phases)         f [0.1, 0.7]
               nonlinear      kappa -> kappa + eps (kappa^2 - <kappa^2>) / sigma, variance restored        eps +-[0.01, 0.15]
               clip_peaks     clip the top p % of pixels                                                   p [0.1, 5] %
               add_peaks      1-6 Gaussian bumps of 2-8 sigma, radius 1.5-6 px
  observation  noise_level    shape-noise sigma x (1 +- a)                                                 a [0.03, 0.3]
               noise_gradient noise sigma varying linearly along the strip by +-a                          a [0.1, 0.6]
               noise_student  Student-t shape noise, variance matched                                      nu [3, 12]
               aniso_smooth   Gaussian smoothing along one axis only (PSF-like)                            sigma [0.5, 2.5] px
               mask_pattern   additive pattern along the mask edges, a x map sigma                         a +-[0.05, 1]
  mixing       mix            (1 - f) kappa + f kappa' of another simulation, variance restored            f [0.05, 0.5]
All operate on the noiseless map (zero outside the mask); the noise families return a spec for add_noise().
"""
import numpy as np
from scipy import ndimage
import fm_common as C

H, W = C.SHAPE
FAMILIES = ["ps_tilt", "band_small", "band_large", "smooth", "gaussianise", "nonlinear", "clip_peaks", "add_peaks",
            "noise_level", "noise_gradient", "noise_student", "aniso_smooth", "mask_pattern", "mix"]
_K = None


def kgrid():
    global _K
    if _K is None:
        ky, kx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij"); _K = np.hypot(kx, ky).astype(np.float32)
    return _K


def logu(lo, hi, s):
    return lo * (hi / lo) ** s


def match_std(new, old, mask):
    a, b = new[mask], old[mask]; return new * (b.std() / (a.std() + 1e-12))


def fourier(m, filt, mask):
    return (np.fft.ifft2(np.fft.fft2(m) * filt).real * mask).astype(np.float32)


def distort(m, mask, rng, family, s=None, other=None):
    """m: (H, W) float32 noiseless map, zero outside mask (bool). Returns (map, noise_spec)."""
    s = rng.random() if s is None else s; sign = rng.choice([-1.0, 1.0]); k = kgrid(); spec = {}
    if family == "ps_tilt":
        alpha = sign * logu(0.02, 0.25, s); filt = np.where(k > 0, (np.maximum(k, 1e-6) / (1 / 20)) ** alpha, 1.0); m = match_std(fourier(m, filt, mask), m, mask)
    elif family == "band_small":
        a = sign * logu(0.05, 0.5, s); filt = 1 + a / (1 + np.exp(np.clip(-(k - 1 / 8) / (1 / 40), -50, 50))); m = fourier(m, filt, mask)
    elif family == "band_large":
        a = sign * logu(0.1, 0.8, s); filt = 1 + a / (1 + np.exp(np.clip(-(1 / 100 - k) / (1 / 400), -50, 50))); m = fourier(m, filt, mask)
    elif family == "smooth":
        m = (ndimage.gaussian_filter(m, logu(0.4, 2.5, s)) * mask).astype(np.float32)
    elif family == "gaussianise":
        f = logu(0.1, 0.7, s); F = np.fft.fft2(m); g = np.fft.ifft2(np.abs(F) * np.exp(2j * np.pi * rng.random(F.shape))).real.astype(np.float32) * mask
        g = match_std(g, m, mask); m = match_std((1 - f) * m + f * g, m, mask)
    elif family == "nonlinear":
        eps = sign * logu(0.01, 0.15, s); sd = m[mask].std(); u = m / sd; u2 = u * u; m = match_std((sd * (u + eps * (u2 - u2[mask].mean())) * mask).astype(np.float32), m, mask)
    elif family == "clip_peaks":
        thr = np.quantile(m[mask], 1 - logu(0.1, 5, s) / 100); m = np.minimum(m, thr).astype(np.float32) * mask
    elif family == "add_peaks":
        sd = m[mask].std(); yy, xx = np.nonzero(mask); m = m.copy()
        for _ in range(rng.integers(1, 7)):
            j = rng.integers(len(yy)); amp = logu(2, 8, rng.random()) * sd; r = logu(1.5, 6, rng.random()); y0, x0 = yy[j], xx[j]
            ys, xs = slice(max(0, y0 - 20), min(H, y0 + 21)), slice(max(0, x0 - 20), min(W, x0 + 21)); gy, gx = np.mgrid[ys, xs]
            m[ys, xs] += (amp * np.exp(-0.5 * ((gy - y0) ** 2 + (gx - x0) ** 2) / r ** 2)).astype(np.float32) * mask[ys, xs]
    elif family == "noise_level":
        spec["level"] = 1 + sign * logu(0.03, 0.3, s)
    elif family == "noise_gradient":
        spec["gradient"] = sign * logu(0.1, 0.6, s)
    elif family == "noise_student":
        spec["student"] = logu(3, 12, s)
    elif family == "aniso_smooth":
        m = (ndimage.gaussian_filter1d(m, logu(0.5, 2.5, s), axis=int(rng.integers(2))) * mask).astype(np.float32)
    elif family == "mask_pattern":
        a = sign * logu(0.05, 1.0, s) * m[mask].std() / C.NOISE_SIGMA; edge = (mask & ~ndimage.binary_erosion(mask, iterations=4)).astype(np.float32); field = ndimage.gaussian_filter(edge, 4)
        m = (m + a * C.NOISE_SIGMA * field / field.max() * mask).astype(np.float32)
    elif family == "mix":
        f = logu(0.05, 0.5, s); m = match_std((1 - f) * m + f * match_std(other, m, mask), m, mask)
    else:
        raise ValueError(family)
    return m, spec


def add_noise(m, mask, rng, spec=None, sigma=C.NOISE_SIGMA):
    spec = spec or {}; sig = np.full((H, 1), sigma * spec.get("level", 1.0), np.float32)
    if "gradient" in spec:
        sig = sig * (1 + spec["gradient"] * (2 * np.arange(H, dtype=np.float32)[:, None] / (H - 1) - 1))
    if "student" in spec:
        nu = spec["student"]; n = rng.standard_t(nu, size=(H, W)).astype(np.float32) * np.sqrt((nu - 2) / nu)
    else:
        n = rng.standard_normal((H, W), dtype=np.float32)
    return (m + n * sig * mask).astype(np.float32)
