#!/bin/bash
# One half of the extra null maps through the package on an interactive 4-GPU node (~3.5 h; resumable: rerun continues).
#   nohup setsid env PART=a salloc -A m4031 -C gpu -q interactive -t 04:00:00 -N 1 --gpus-per-node=4 -c 128 \
#         srun -N1 -n1 -c 128 --gpus=4 --gpu-bind=none bash run_null_extra_interactive.sh > logs/null_extra_a.log 2>&1 &
module load conda; conda activate diffuser
export OMP_NUM_THREADS=16
cd "$(dirname "$0")"
PART=${PART:?a or b}; if [ "$PART" = a ]; then SEED=2002020; else SEED=2004242; fi
echo "[$(date)] start on $(hostname), job ${SLURM_JOB_ID}, part $PART, noise seed base $SEED"
mkdir -p null/work_extra_$PART; cp null/clean_seed_$PART.npy null/work_extra_$PART/clean_seed.npy
python -u predict.py --maps null/extra_maps_$PART.npy --null_mode --noise_seed_base $SEED --work null/work_extra_$PART --gpus 4 --out /dev/null 2>&1 | grep --line-buffered -v "Warning\|warnings.warn"
echo "[$(date)] ALL DONE"
