# Flow-matching latent statistics for OoD detection of weak-lensing maps

Code of our submission to the FAIR Universe Weak Lensing ML Uncertainty Challenge, Phase 2 (out-of-distribution detection on
HSC-like convergence maps). Each map is scored on its own: fourteen test statistics built around conditional flow-matching models,
each with an empirical p-value against simulated in-distribution (InD) maps processed by the same pipeline, combined by Fisher's
method. No information is shared between test maps.

| version | statistics | flows, integration | score (public test set) |
|---|---|---|---|
| **submitted model** (`GU_477_2`) | 14 | B, A, C, U: AB2 with 4 / 7 / 7 / 2 steps, bf16 GroupNorm | **0.7621** (final-evaluation Codabench page) |
| light 12-statistic model (`G_477`) | 12 | B, A, C: AB2 with 4 / 7 / 7 steps, bf16 GroupNorm | 0.7408 (final-evaluation page; 3 h 21 min on the L40S) |
| full-step 12-statistic method (`final_c3`) | 12 | B, A, C: 100 / 100 / 50 midpoint steps | 0.7468 (public leaderboard) |
| full-step 14-statistic method | 14 | B, A, C, U: 100 / 100 / 50 / 50 midpoint steps | 0.7615 (public leaderboard) |

The full-step methods need about 25 GPU-seconds per map (≈ 70 GPU-hours for the 10,000 test maps), far beyond the final evaluation's
single-GPU budget; the light versions integrate the same flows in a few second-order Adams–Bashforth steps, with null tables rebuilt
from latents of the same integrator, and run in ≈ 3–4 h on one L40S.

![Pipeline overview](docs/overview.png)

*Pipeline overview, with fields from one in-distribution null map: the observed map (a crop with its 88-px blocks) goes to the
parameter regressors and the flow matching models; the predicted parameters condition the flows and are the covariates of the
calibration fits; the regressor outputs, the latent vectors z and the map itself give the three groups of statistics, whose p-values
against the null maps are combined into the OoD score. Source: `docs/overview.tex` (field images from `tools/overview_images.py`).*

## Method

- **Regressors.** A DenseNet with a full-covariance Gaussian head predicts (Ωm, S8, T_AGN, f0) — 4 seeds trained on disjoint
  realisation folds, × 4 flips; a 4-member deep ensemble predicts (Ωm, S8); two more DenseNets see only a masked Gaussian low-pass
  (σ = 3 px) of the noisy map or its complement.
- **Flows.** Conditional flow-matching UNets (x-prediction) on 20 fixed 88 × 88 blocks per map (98.2 % of the observed pixels, mask
  as an input channel), integrated along the reverse probability-flow ODE to a latent that is white noise for InD maps:
  **B** nuisance flow and **A** cosmology-only flow, trained on noisy blocks and started from the interpolant 0.95 x + 0.05 ε;
  **C** clean-signal flow and **U** unconditional clean-signal flow, trained on noiseless blocks, for which the noisy observation is
  exactly the interpolant at t = 0.522 (x_t = 0.522 x_obs, no added noise). B and C are conditioned on the DenseNet's four parameters
  for the map itself, A on the ensemble's (Ωm, S8), U on nothing.
- **Light integration.** `--method ab2` (`wlpkg/pipeline/fm_common.py`): second-order Adams–Bashforth on the velocity, one network
  evaluation per step (Euler first step); `FM_GN_BF16=1`: GroupNorm on bf16 activations (autocast otherwise runs it in fp32, which made
  the UNet memory-bound; 1.25× faster, outputs changed by 1.6e-3).
- **Statistics** (`wlpkg/pipeline/features.py`, `score.py`, `WL_STATS=final_cu`): latent power spectrum, ‖z‖²/n and one-point PDF
  (C); phase statistics, scattering coefficients, large-/small-scale coupling slope, mask-edge mean and latent PDF (B); ‖z‖²/n (A);
  ‖z‖²/n (U); large-scale map power; the DenseNet's predicted covariance; the ensemble epistemic variance; the split-information
  difference of the low- and high-pass regressors.
- **Calibration.** Parameter dependences removed by polynomial fits on the predicted parameters (cubic for the C and A amplitudes,
  order 4 for U's — orders chosen by cross-validated residual scatter on the null; quadratic otherwise), multivariate statistics reduced
  with a Ledoit–Wolf Mahalanobis distance; empirical p-values against 2,020 held-out simulations no model trained on (exponential tail
  beyond the null's range), fits and covariances also using 4,444 random training simulations; score = Σ −log p, unweighted.

## Layout

| path | contents |
|---|---|
| `submission/model.py` | the submitted Codabench entry point (`Model().predict(test_data)`), exactly as in the model ZIP |
| `submission/model_full.py` | the full-step 12-statistic entry point; template from which `light/build_light_zip.py` writes a light `model.py` |
| `wlpkg/pipeline/` | inference code, exactly as in the model ZIP: `regressors.py`, `compute_latent_ps.py` (flow latents), `fm_common.py` (integrators), `conditional_unet.py`, `features.py`, `score.py`, `latent_*.py`, `largescale_ps.py`, model definitions (`densenet/`, `bnn/`) |
| `wlpkg/vendor/` | kymatio 0.3.0 (BSD-3, licence included; not in the competition image) |
| `wlpkg/predict.py` | command-line driver of the full-step method (`--null_mode` builds null features) |
| `wlpkg/build_null.py`, `build_benchmark.py`, `build_final_tables.py`, `run_null_extra_interactive.sh` | null maps, synthetic-shift benchmark, SI calibration table |
| `wlpkg/models_configs/` | configurations of the shipped checkpoints (the weights are in the model ZIP) |
| `light/` | light version: `prepare_sets.py` (regressor outputs per map set), `run_light_ab2.sh` (flow latents + tables), `light_tables.py`, `light_eval.py` / `light_eval_u.py` (benchmark and public-test proxy), `build_light_zip.py` (+ `harden_model.py`), `local_ingestion_test.py`, `container_test.sh`, `proxy.py` |
| `training/flows/` | flow-matching training: `train_fm.py`, `fm_data.py`, `fm_common.py`, `conditional_unet.py`; `train_flows.sh` (the four flows), `submit_train_fm.sh` (Slurm auto-requeue) |
| `training/regressors/` | DenseNet (`densenet/`, the exact snapshot that trained the shipped members; commands in `training_commands.json`), 4-member ensemble (`bnn_ensemble/`), low- / high-pass variants (`train_variant.py`, `variant_infer.py`) |
| `training/benchmark/` | the 14 synthetic distortion families of the benchmark |
| `tools/` | diagnostics used for the light version: ODE-solver comparison, network profiling and speed tests, Codabench probe and timing submissions; the latent-space editing illustration (`latent_edit.py`, `latent_edit_figure.py`) and the overview's field images (`overview_images.py`) |
| `docs/` | the pipeline overview figure (`overview.png`, TikZ source `overview.tex`) |

## Requirements

Python ≥ 3.10, PyTorch ≥ 2.x with CUDA, numpy, scipy, scikit-learn (kymatio is vendored). Tested with the competition image
`ayaga3540/fair_universe:v1.0` (Python 3.12.3, torch 2.13.0+cu126, numpy 2.5.3, scipy 1.17.1, scikit-learn 1.9.1) and on NERSC
Perlmutter (A100). Training needs 4 GPUs per run; the light tables need ≈ 2 node-hours (4 A100s).

Paths: `WL_DATA` = the challenge's public data (training κ maps and labels, mask, public test maps); `WL_PKG` = the package
directory (default `wlpkg/`): its `pipeline/` code finds `models/`, `data/` (mask), `null/` and `work/` next to it, so the
checkpoints and tables are placed there; `WL_LIGHT` = light tables (default `work/light`); `WL_TEST` = the public test maps (default
`$WL_DATA/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy`). The training scripts are the snapshots that trained the shipped
models and keep their data paths as constants at the top (`DATA_DIR` in the `train_cnn.py` files, `BASE` in
`densenet/simulation_data.py`, `PUBLIC` in `wlpkg/build_null.py`, `FM_DATA_DIR` / `FM_RUNS_DIR` for the flows): set them to your
`$WL_DATA` and output directories.

## Prediction with the trained model

The model ZIP (`codabench_model_light_GU_477_2.zip`, 915 MB: this code + checkpoints + null tables) is what the final evaluation runs:

```bash
unzip codabench_model_light_GU_477_2.zip -d model
SAVE_SCORES=scores.npy python light/local_ingestion_test.py model <maps.npy> 0   # the organisers' ingestion: Model().predict on a read-only memmap
TMPDIR_TEST=/tmp python light/local_ingestion_test.py model <maps.npy> 64          # first 64 maps only
```

or in Python:

```python
import sys, numpy as np
sys.path.insert(0, "model"); from model import Model
scores = Model().predict(np.load("maps.npy", mmap_mode="r"))     # (N, 132019) observed pixels -> N scores, higher = more anomalous
```

Input: the challenge's format, an array (N, 132019) of the observed pixels of each 1424 × 176 map (with shape noise, as the test
maps). Runtime for 10,000 maps ≈ 3.6 h on one L40S (estimated from the 12-statistic model's measured 3 h 21 min) or ≈ 2.6 h on an
A100, peak memory ≈ 6 GB, ≈ 2 MB of temporary disk per map (chunks are sized to the free space). Options (environment): `WL_CHUNK` (maps per chunk), `WL_WORK_ROOT` (temporary directory),
`WL_KEEP_WORK=1` (keep the intermediate files), `WL_CPUS` (CPU budget). In the competition container:
`light/container_test.sh` (NERSC shifter; the docker equivalent is in its header).

## Reproducing the submission from scratch

1. **Regressors** (one GPU each).
   ```bash
   cd training/regressors/densenet       # DenseNet seeds 0-3 (exact command lines: training_commands.json, densenet_g32_seed0..3)
   python -u train_cnn.py --architecture densenet_g32 --loss gauss_full --n_params 4 --train_set phase2 --holdout_cosmo 0 \
       --val_frac .25 --seed $S --epochs 80 --batch_size 64 --lr 0.0004 --weight_decay 0.0003 --ema 0.998 --warmup 3 --flip \
       --precise_bn 50 --workers 6 --selection_metric lppd --eval_fp32 --pool_fp32 --resume auto --n_folds 4 --val_fold $S \
       --split_seed 42 --out_dir <runs>/densenet/seed$S
   cd ../bnn_ensemble                    # 4-member (Om, S8) ensemble, S = 0..3
   python -u train_cnn.py --loss gauss_full --seed $S --epochs 80 --batch_size 64 --lr 4e-4 --weight_decay 3e-4 --ema 0.998 \
       --warmup 3 --flip --precise_bn 50 --n_params 2 --holdout_cosmo 5 --train_set phase2 --workers 6 --resume auto --out_dir <runs>/bnn/seed$S
   cd ..                                 # low- / high-pass DenseNets of the split-information statistic (seed-0 recipe and fold)
   python train_variant.py low <runs>/densenet_split/low3_s0;  python train_variant.py high <runs>/densenet_split/high3_s0
   ```
2. **Flows** (4 GPUs, ≈ 7 h each; resumable):
   ```bash
   export FM_DATA_DIR=$WL_DATA FM_RUNS_DIR=<runs>/flows
   for r in fm_cond4_xpred_v1 fm_cond_xpred_v2 fm_cond4_xpred_clean_v1 fm_uncond_xpred_clean_v1; do bash training/flows/train_flows.sh $r; done
   ```
3. **Package directory.** Copy the checkpoints into `wlpkg/models/` (`densenet/seed{0..3}/{args.json,norm.json,best_model.pt}` +
   `clip_range.json`; `bnn/seed{0..3}/{norm.json,best_model.pt}`; `densenet_split/{low3_s0,high3_s0}/{args.json,norm.json,variant.json,best_model.pt}`;
   `fm_cond4_xpred_v1/` and `fm_cond_xpred_v2/` with `config.json` + `raw_step60000.pt`; `fm_cond4_xpred_clean_v1/` and
   `fm_uncond_xpred_clean_v1/` with `config.json` + `ema_step60000.pt`; the json files are also in `wlpkg/models_configs/`) and the
   mask `WIDE12H_bin2_2arcmin_mask.npy` into `wlpkg/data/`.
4. **Null and benchmark maps** (`cd wlpkg`):
   ```bash
   python build_null.py --extract          # null/heldout_maps.npy: the 2,020 held-out simulations (20 realisations x 101 cosmologies)
   python build_null.py --extract_random   # null/extra_maps_{a,b}.npy + clean_seed_{a,b}.npy: 4,444 random training simulations
   python build_null.py --extract_extra    # null/extra_maps.npy: the 4,444 fold-0 extension maps (calibration of the split statistic)
   python build_benchmark.py               # work/bench/maps.npy + meta.npz: held-out maps with one of 14 synthetic distortions
   ```
   The split statistic's calibration table `null/si_null.npz` comes from `build_final_tables.py --split fold0ext` followed by
   `--assemble`, with the seed-0 DenseNet's predictions on the fold-0 extension maps (`SEED0_FOLD0EXT`, from
   `training/regressors/variant_infer.py`).
5. **Regressor outputs per map set** (`null`, `extra_a`, `extra_b`, `bench`, `test`): `python light/prepare_sets.py`.
6. **Flow latents and tables of the submitted variant** (one 4-GPU node per part; ≈ 1 h each on A100s):
   ```bash
   export FM_GN_BF16=1 SPECS="B:ab2:4:Bg4 A:ab2:7:Ag7 C:ab2:7:Cg7 U:ab2:2:Ug2" VARIANTS="GU_477_2:Cg7:Ag7:Bg4:Ug2"
   PART=1 bash light/run_light_ab2.sh      # null, extra a/b, benchmark: latents, features, merged null table, u_null.npz
   PART=2 bash light/run_light_ab2.sh      # public test maps: latents and features
   ```
   `SPECS` lists `flow:method:steps:tag` latents to compute, `VARIANTS` `name:C tag:A tag:B tag[:U tag]` table sets to build
   (`$WL_LIGHT/<name>/`).
7. **Evaluation** (no test labels: benchmark detection rate and public-test proxy, `light/proxy.py`):
   `python light/light_eval_u.py GU_477_2` (14 statistics) or `python light/light_eval.py <variant>` (12).
8. **Model ZIP**: `python light/build_light_zip.py GU_477_2 ab2:4 ab2:7 ab2:7 --gn --u ab2:2` → `dist/codabench_model_light_GU_477_2.zip`;
   test it with `light/local_ingestion_test.py` (above). This reproduces the submitted ZIP file for file.

The full-step method: `python wlpkg/predict.py --maps <maps.npy> --out result.json --gpus 4` (with `WL_STATS=final_c`; the null
tables then come from `predict.py --null_mode` on the null sets, see `wlpkg/README.md`).

### The same chain as a recorded analysis (ASTRA / Lightcone)

`astra.yaml` and `training/astra.yaml` declare the chain above as inputs, outputs and decisions, one recipe per output, and
[`lc`](https://github.com/LightconeResearch/lightcone-cli) builds it and records what each file was made from
(`results/<universe>/.<output>.manifest.json`).

| project | outputs | recipe |
|---|---|---|
| `training/` | 14 checkpoints, one tar each: `densenet_seed0..3`, `bnn_seed0..3`, `densenet_lowpass`, `densenet_highpass` (one GPU each), `flow_b`, `flow_a`, `flow_c`, `flow_u` (4 GPUs each) | `training/astra_regressor.sh`, `training/astra_flow.sh` |
| repository root | `null_tables` (4 GPUs; steps 3-6 without the benchmark and public-test sets), `model` (step 8) | `light/astra_null_tables.sh`, `light/astra_model.sh` |

```bash
ln -s <directory of the challenge's public data> data/public    # once; git ignores the link
(cd training && lc materialize <cluster>)    # the checkpoints, from the public simulations
lc materialize <cluster>                     # null tables from those checkpoints, then the model ZIP
```

Both specs declare the public data by relative path, through `data/public`: `WIDE12H_bin2_2arcmin_kappa_newrealization.npy`,
`label_newrealization.npy` and `WIDE12H_bin2_2arcmin_mask.npy` (the files are not stored in the repository; the manifests record
their content hashes). The root project reads the checkpoints from `training/results/baseline/`. The decisions of the root record are the statistic
set (14 or 12) and the integration steps of the flows; `universes/baseline.yaml` holds those of the submitted model. For runs
longer than an allocation, export `WL_RUNS_DIR=<persistent directory>` before `lc compute launch`: training then resumes from
its last checkpoint when the recipe is run again. `WL_FLOW_STEPS`, `WL_REGRESSOR_EPOCHS` and `WL_NULL_LIMIT` shorten the
recipes for smoke tests.

## Diagnostics (`tools/`)

`solver_compare.sh` / `solver_analyse.py`: latents of the first 200 null maps with Euler, midpoint, AB2 and the x-prediction multistep
solver against the full-step reference; `flow_profile.py`, `flow_speed3.py`: GPU-time profile and speed options of one network
evaluation; `probe/model.py`: a Codabench submission that reports the evaluation machine and a GPU / CPU benchmark;
`timing/model.py`: a submission that runs the real pipeline on 32 and 160 maps and projects the full run time.

## Use of AI tools

The work used an AI coding agent (Claude, Anthropic) under the participant's direction. The participant conceived the method and its
statistics, set the research directions and constraints, and made all design decisions; the agent wrote and ran the training,
analysis and packaging code and kept the research log.
