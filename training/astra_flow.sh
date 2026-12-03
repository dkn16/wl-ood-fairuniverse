#!/bin/bash
# Recipe of a flow checkpoint output of training/astra.yaml: trains one flow-matching model with flows/train_flows.sh and writes the
# two files the pipeline loads (config.json and the step-60000 weights) as one tar, under the run's directory name.
#   astra_flow.sh --run fm_cond4_xpred_v1 --weights raw|ema --kappa <maps.npy> --labels <labels.npy> --mask <mask.npy> --out <ckpt.tar>
# The declared inputs are linked under the file names fm_common.py expects. Environment:
#   WL_RUNS_DIR    run directory root (default: a temporary directory, removed afterwards). On persistent storage the training
#                  resumes from <run>/last_checkpoint.pt when the recipe is run again.
#   WL_FLOW_STEPS  training steps (default 60000); CKPT_EVERY, WL_FLOW_GPUS (default 4): for smoke tests.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || { echo "astra_flow.sh: $1 needs a value" >&2; exit 2; }
  case $1 in
    --run) RUN=$2;; --weights) WEIGHTS=$2;; --kappa) KAPPA=$2;; --labels) LABELS=$2;; --mask) MASK=$2;; --out) OUT=$2;;
    *) echo "astra_flow.sh: unknown argument $1" >&2; exit 2;;
  esac; shift 2
done
case $WEIGHTS in raw|ema) ;; *) echo "astra_flow.sh: --weights must be raw or ema" >&2; exit 2;; esac
OUT=$(realpath -m "$OUT")

T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/data"
ln -s "$(realpath "$KAPPA")" "$T/data/WIDE12H_bin2_2arcmin_kappa_newrealization.npy"
ln -s "$(realpath "$LABELS")" "$T/data/label_newrealization.npy"
ln -s "$(realpath "$MASK")" "$T/data/WIDE12H_bin2_2arcmin_mask.npy"
RUNS=${WL_RUNS_DIR:-$T/runs}; mkdir -p "$RUNS"; STEPS=${WL_FLOW_STEPS:-60000}

# OMP_NUM_THREADS=8 as in the runs that trained the shipped flows (the executor's default is 1)
FM_DATA_DIR=$T/data FM_RUNS_DIR=$RUNS STEPS=$STEPS NGPU=${WL_FLOW_GPUS:-4} OMP_NUM_THREADS=8 bash "$H/flows/train_flows.sh" "$RUN"

CKPT=${WEIGHTS}_step$STEPS.pt
[ -f "$RUNS/$RUN/$CKPT" ] || { echo "astra_flow.sh: $RUNS/$RUN/$CKPT was not written" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
tar -cf "$OUT" -C "$RUNS" "$RUN/config.json" "$RUN/$CKPT"
