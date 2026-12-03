#!/bin/bash
# Training of the four flow-matching models of the submission (settings as in their shipped config.json, wlpkg/models_configs/):
#   B  fm_cond4_xpred_v1         nuisance flow: noisy blocks, conditioned on (Om, S8, T_AGN, f0)
#   A  fm_cond_xpred_v2          cosmology-only flow: noisy blocks, conditioned on (Om, S8)
#   C  fm_cond4_xpred_clean_v1   clean-signal flow: noiseless blocks, conditioned on (Om, S8, T_AGN, f0)
#   U  fm_uncond_xpred_clean_v1  clean-signal unconditional flow: noiseless blocks, no conditioning
# All: x-prediction UNet (width 128), logit-normal time sampling, 60,000 steps, batch 64 per GPU, lr 2e-4, EMA 0.9995, 88 x 88 blocks;
# the shipped checkpoints are raw_step60000.pt (B, A) and ema_step60000.pt (C, U). Takes ~7 h on 4 A100s (resumable: rerun the same
# command; train_fm.py restarts from last_checkpoint.pt).
#   FM_DATA_DIR=<challenge public data> FM_RUNS_DIR=<output runs dir> bash train_flows.sh fm_cond4_xpred_v1
# (on a Slurm cluster wrap it in salloc / sbatch with 1 node and 4 GPUs; submit_train_fm.sh is the auto-requeue variant we used).
set -e
cd "$(dirname "$0")"
: "${FM_DATA_DIR:?set FM_DATA_DIR to the public data directory of the challenge}" "${FM_RUNS_DIR:?set FM_RUNS_DIR to the output directory}"
export FM_DATA_DIR FM_RUNS_DIR OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONDONTWRITEBYTECODE=1
RUN=$1; STEPS=${STEPS:-60000}
case $RUN in
  fm_cond4_xpred_v1)        ARGS="--cond cosmo_nuis --param x" ;;
  fm_cond_xpred_v2)         ARGS="--cond cosmo --param x" ;;
  fm_cond4_xpred_clean_v1)  ARGS="--cond cosmo_nuis --param x --noise_sigma 0" ;;
  fm_uncond_xpred_clean_v1) ARGS="--cond none --param x --noise_sigma 0" ;;
  *) echo "usage: bash train_flows.sh fm_cond4_xpred_v1 | fm_cond_xpred_v2 | fm_cond4_xpred_clean_v1 | fm_uncond_xpred_clean_v1"; exit 1 ;;
esac
echo "[$(date)] $RUN: $ARGS, $STEPS steps"
${TORCHRUN:-torchrun} --standalone --nproc_per_node=${NGPU:-4} train_fm.py $ARGS --name $RUN --steps $STEPS --batch_size 64 --workers 8 --ckpt_every ${CKPT_EVERY:-5000}
echo "[$(date)] done"
