# Flow-matching latent statistics for out-of-distribution detection of weak-lensing convergence maps

Packaged inference pipeline for the FAIR Universe Weak Lensing ML Uncertainty Challenge, Phase 2 (OoD detection task).
One score per map, computed from that map and the trained models / null tables in this directory only — no information from
other test maps enters a score (no transductive step, no test-set fitting).

## Usage

```
conda activate <env>          # python >= 3.10, pytorch (CUDA), numpy, scipy, scikit-learn, kymatio
python predict.py --maps <maps.npy> --out result.json [--work <dir>] [--gpus 4]
```

`maps.npy` is the challenge's map format: an array `(N, 132019)` of the observed pixels of each `1424 x 176` map (float16 or
float32) under the survey mask `data/WIDE12H_bin2_2arcmin_mask.npy`, as in `WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy`.
The maps are assumed to carry the survey's shape noise (as the public test maps do). Output: `result.json =
{"ood_scores": [...]}`, one score per map, higher = more anomalous.

Runtime: about 4 s per map on four A100s (the three reverse-ODE integrations dominate: 100 midpoint steps for each of the two
noisy-data flows and 50 for the clean-signal flow, on 20 blocks of 88 x 88 pixels); the steps are resumable in `<work>`. Memory:
< 20 GB per GPU.

## Method

The detector compares each map with the simulated in-distribution (InD) population through twelve statistics, each with its own
null model, combined by Fisher's method. Three conditional flow-matching models trained on the public training simulations
(two with shape noise added, one on the noiseless signal) provide the central statistics: a flow maps a masked 88 x 88 block of the map to a latent that is white Gaussian
noise for InD maps, given the map's cosmological / nuisance parameters as predicted by regressors; anomalies show up as
non-white latents.

Steps per map (`predict.py`):

1. **Regressors** (`pipeline/regressors.py`). A 4-member DenseNet ensemble (4 seeds x 4 flips, full-covariance Gaussian
   head) predicts (Ωm, S8, T_AGN, f0); a 4-member deep-ensemble CNN predicts (Ωm, S8). Outputs: the parameter predictions
   used as flow conditioning and as covariates, the seed-0 DenseNet predicted covariance (10 features), and the ensemble
   epistemic variance. Two further DenseNets (same recipe, realisation split of seed 0) see only the masked Gaussian low-pass
   (σ = 3 px) of the noisy map or its complement (`regressors.split_run`, `models/densenet_split/`); the difference of their
   predictions is the split-information statistic.
2. **Flows** (`pipeline/compute_latent_ps.py`, `fm_common.py`, `conditional_unet.py`). Two flow-matching models
   (x-prediction, UNet), one conditioned on the four DenseNet parameters, one on the two ensemble parameters. The map is cut
   into 20 fixed 88 x 88 blocks (98.2 % of the observed pixels; the mask is an input channel), each block is pushed from
   t = 0.95 to t = 0 along the reverse probability-flow ODE (100 midpoint steps) from the interpolant `0.95 x + 0.05 ε` with a
   per-map seeded ε. The latent `z` of all blocks is saved. A third flow (`fm_cond4_xpred_clean_v1`, conditioned on the four
   DenseNet parameters) was trained on noiseless blocks: the observation, whose shape noise has σ_n = 0.9156 in the flow's units,
   is exactly its interpolant at t = 1 / (1 + σ_n) = 0.522 (x_t = 0.522 x_obs, no added noise), integrated to the noise end in
   50 midpoint steps.
3. **Features** (`pipeline/features.py`): latent power spectrum (62 rings averaged over blocks, 11 log bands, divided by the
   masked-white reference), `||z||²/n` pixel-weighted over the 20 blocks (both flows), one-point histogram of the latent
   (40 bins, √counts), phase statistics (phase uniformity, coherence, phase-only-field moments), orientation-averaged
   normalised second-order scattering coefficients (J = 7, L = 8) on 176-px fields stitched from the latent blocks, and the
   log power of the raw map in the two largest-scale bands (≥ 176 px, 88–176 px), which the 88-px flow cannot see; `||z||²/n` of
   the clean-signal flow (`C_z2`); the split-information difference SI = θ(low-pass) − θ(high-pass) (4 parameters) (`features.extend`).
4. **Score** (`pipeline/score.py`). Twelve statistics against the null set (`null/features.npz`, 6,464 training simulations processed
   by this same pipeline: 2,020 *clean* maps — 20 realisations of all 101 cosmologies that no model trained on — which supply the
   empirical p-values, plus 4,444 random (cosmology, realisation) pairs over the other 236 realisations, each conditioned by the
   DenseNet member that never trained on its realisation, which widen the parameter coverage of the fits and covariances to all
   256 nuisance settings; the flows showed no in-sample bias on such maps):

   | statistic | null model | p-value |
   |---|---|---|
   | latent PS (clean-signal flow) | Ledoit-Wolf Mahalanobis, 11 bands | upper tail |
   | `‖z‖²/n`, clean-signal flow and cosmology flow | quadratic fit in the 4 predicted parameters (removes the residual dependence of the amplitude on the parameters); residual | two-sided |
   | latent PDF (clean-signal flow); phase, scattering (nuisance flow) | Ledoit-Wolf Mahalanobis | upper tail |
   | large-scale map PS (2 bands) | quadratic fit in the predicted (Ωm, S8); Mahalanobis of the residuals | upper tail |
   | DenseNet predicted covariance | quadratic fit in the prediction; standardised residuals; Mahalanobis | upper tail |
   | ensemble epistemic variance | quadratic fit in the predicted (Ωm, S8); standardised residual | upper tail |
   | large-scale / small-scale coupling: slope, across the 20 blocks, of the block's `‖z‖²/n` on the large-scale κ at the block (map smoothed over 88 px) — the position-dependent power the block flow cannot see | quadratic fit in the 4 predicted parameters; standardised residual | two-sided |
   | mask-edge statistic: mean of the nuisance-flow latent within 6 px of a masked / block-border pixel minus the interior mean — additive patterns correlated with the mask (synthetic benchmark: the other ten see 21 % of them, this 60 %) | quadratic fit in the 4 predicted parameters; standardised residual | two-sided |
   | split information: SI, the parameters inferred from the low-pass map minus those from the high-pass map — an alternative model can mimic a parameter shift at one range of scales but not consistently at both | quadratic fit in the seed-0 DenseNet prediction; standardised residuals; Mahalanobis; calibrated on the clean null maps + the 4,444 fold-0 extension maps of `null/si_null.npz` (unseen by the split regressors and by seed 0) | upper tail |

   p-values are empirical ranks among the null maps with an exponential tail beyond the null's range; the score is
   Σ −log p over the twelve statistics (`WL_STATS=final_c`, the default — leaderboard 0.7409; `final` (nuisance-flow latent PS / PDF),
   `eleven_c`, `eleven`, `ten`, `nine` reproduce earlier
   versions — `eleven` uses the nuisance flow's `‖z‖²/n` and no SI; `final_c` additionally takes the latent PS and one-point PDF
   from the clean-signal flow instead of the nuisance flow, 10 Oct). `WL_COMBINE=fisher_max:<λ>` adds λ times the largest −log p.
   **Final method (11 Oct): `WL_STATS=final_c` with `WL_AMP_ORDER=3`, both the defaults** — the ‖z‖²/n amplitude statistics (clean
   nuisance flow, cosmology flow) are fitted on the 4 predicted parameters with a cubic instead of a quadratic polynomial; the order was
   chosen on the null alone (10-fold cross-validated residual scatter −3 to −4 %, one-standard-error rule), every other fitted
   statistic keeps the quadratic (flat or unstable). `WL_AMP_ORDER=2` reproduces the 0.7409 leaderboard file exactly. Null maps enter their own calibration out of sample (10-fold for the Mahalanobis
   statistics). The null maps use the seed-0 DenseNet for conditioning / covariates (the only member that did not train on
   those skies); scored maps use the 4-seed ensemble.

Design choices and their motivation (all decided on the InD null, never on test labels): the nuisance-conditioned flow
removes the dependence of the latent on T_AGN / f0 that the cosmology-only flow leaves (its `‖z‖²/n` is kept as a second,
differently informed amplitude statistic); the conditional calibration of `‖z‖²/n` brings its InD scatter to the sampling
floor √(2/n) of a map with n = 129,959 observed latent values; 20 blocks instead of 17 narrow that null by 11–14 %; the
large-scale map PS covers the scales the block flow is blind to; the regressor uncertainties re-weight borderline maps; the
clean-signal flow's `‖z‖²/n` has a 27 % narrower conditional null than the noisy flow's (the observation needs no added interpolant
noise); the split-information statistic is nearly independent of the others on the null (correlation ≤ 0.10) and was the largest
single gain on the synthetic-shift benchmark (+0.014).

## Contents

```
predict.py                 driver (regressors -> flows -> features -> score)
build_null.py              how null/ was built from the public training data (not needed for inference)
pipeline/                  regressors.py, features.py, score.py (package code) + the research modules they import, verbatim:
                           fm_common.py, conditional_unet.py, compute_latent_ps.py, analyze_latent_ps.py, latent_pdf.py,
                           latent_phase.py, latent_scattering.py, largescale_ps.py, combine_largescale.py, ps_weighting_sweep.py,
                           densenet/ (DenseNet model code), bnn/ (ensemble CNN model code)
models/fm_cond4_xpred_v1   nuisance-conditioned flow (config.json, raw_step60000.pt)
models/fm_cond_xpred_v2    cosmology-conditioned flow
models/fm_cond4_xpred_clean_v1  clean-signal flow (config.json, ema_step60000.pt)
models/densenet_split/low3_s0, high3_s0   low-pass / high-pass DenseNets (args.json, norm.json, best_model.pt, variant.json)
models/densenet/seed0-3    DenseNet members (args.json, norm.json, best_model.pt), clip_range.json
models/bnn/seed0-3         ensemble CNN members (norm.json, best_model.pt)
data/                      survey mask
null/features.npz          calibration tables: 2,020 clean held-out + 4,444 random training simulations (clean flag); features_2020.npz = clean only
null/si_null.npz           SI calibration maps: 4,444 fold-0 extension maps (SI, seed-0 prediction)
build_final_tables.py      how C_z2 / SI were added to the null and test tables (9 Oct); final_eval.py: package-native evaluation
```

Training code and the full research log (every experiment, including the negative results) are in the project directory
`wl_flowmatching/` (flows, statistics) and `wl_bnn_smile/` (regressors); `sync_from_research.sh` lists the files copied here.
