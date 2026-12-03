#!/bin/bash
# Recipe of a regressor checkpoint output of training/astra.yaml: trains one regressor on one GPU and writes the files the pipeline
# loads as one tar, under the directory the package expects (densenet/seed<S>, bnn/seed<S>, densenet_split/{low3_s0,high3_s0}).
#   astra_regressor.sh --model densenet|bnn|lowpass|highpass --seed <S> --kappa <maps.npy> --labels <labels.npy> --mask <mask.npy> --out <ckpt.tar>
# The command lines are those of the README ("Reproducing the submission from scratch", step 1); the DenseNet's are the shipped
# members' (regressors/densenet/training_commands.json). The declared inputs are linked under the file names the scripts expect
# ($WL_DATA). Environment:
#   WL_RUNS_DIR           run directory root (default: a temporary directory, removed afterwards). On persistent storage the
#                         training resumes from <run>/last_checkpoint.pt when the recipe is run again.
#   WL_REGRESSOR_EPOCHS   epochs (default 80): for smoke tests.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || { echo "astra_regressor.sh: $1 needs a value" >&2; exit 2; }
  case $1 in
    --model) MODEL=$2;; --seed) SEED=$2;; --kappa) KAPPA=$2;; --labels) LABELS=$2;; --mask) MASK=$2;; --out) OUT=$2;;
    *) echo "astra_regressor.sh: unknown argument $1" >&2; exit 2;;
  esac; shift 2
done
OUT=$(realpath -m "$OUT")

T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/data"
ln -s "$(realpath "$KAPPA")" "$T/data/WIDE12H_bin2_2arcmin_kappa_newrealization.npy"
ln -s "$(realpath "$LABELS")" "$T/data/label_newrealization.npy"
ln -s "$(realpath "$MASK")" "$T/data/WIDE12H_bin2_2arcmin_mask.npy"
RUNS=${WL_RUNS_DIR:-$T/runs}; EPOCHS=${WL_REGRESSOR_EPOCHS:-80}
export WL_DATA=$T/data PYTHONDONTWRITEBYTECODE=1

case $MODEL in
  densenet)            # (Om, S8, T_AGN, f0), full-covariance Gaussian head; seed S validates on realisation fold S of 4
    D=densenet/seed$SEED; FILES="args.json norm.json best_model.pt"
    cd "$H/regressors/densenet"
    python -u train_cnn.py --architecture densenet_g32 --loss gauss_full --n_params 4 --train_set phase2 --holdout_cosmo 0 \
      --val_frac .25 --seed "$SEED" --epochs "$EPOCHS" --batch_size 64 --lr 0.0004 --weight_decay 0.0003 --ema 0.998 --warmup 3 --flip \
      --precise_bn 50 --workers 6 --selection_metric lppd --eval_fp32 --pool_fp32 --resume auto --n_folds 4 --val_fold "$SEED" \
      --split_seed 42 --out_dir "$RUNS/$D";;
  bnn)                 # member S of the (Om, S8) deep ensemble
    D=bnn/seed$SEED; FILES="norm.json best_model.pt"
    cd "$H/regressors/bnn_ensemble"
    python -u train_cnn.py --loss gauss_full --seed "$SEED" --epochs "$EPOCHS" --batch_size 64 --lr 4e-4 --weight_decay 3e-4 --ema 0.998 \
      --warmup 3 --flip --precise_bn 50 --n_params 2 --holdout_cosmo 5 --train_set phase2 --workers 6 --resume auto --out_dir "$RUNS/$D";;
  lowpass|highpass)    # split-information DenseNets: the seed-0 recipe and fold on the masked Gaussian low-pass (sigma 3 px) / its complement
    V=${MODEL%pass}; D=densenet_split/${V}3_s0; FILES="args.json norm.json variant.json best_model.pt"
    cd "$H/regressors"
    VARIANT_EPOCHS=$EPOCHS python -u train_variant.py "$V" "$RUNS/$D" "$SEED";;
  *) echo "astra_regressor.sh: unknown model $MODEL" >&2; exit 2;;
esac

for f in $FILES; do [ -f "$RUNS/$D/$f" ] || { echo "astra_regressor.sh: $RUNS/$D/$f was not written" >&2; exit 1; }; done
mkdir -p "$(dirname "$OUT")"
tar -cf "$OUT" -C "$RUNS" $(for f in $FILES; do echo "$D/$f"; done)
