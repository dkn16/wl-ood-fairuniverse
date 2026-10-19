#!/bin/bash
# Full training on the preempt queue (4 GPUs, auto-requeue + resume).
#   RUN=fm_uncond_vpred_v1 COND=none  PARAM=v sbatch submit_train_fm.sh
#   RUN=fm_cond_xpred_v1   COND=cosmo PARAM=x sbatch submit_train_fm.sh
#SBATCH -A m4031
#SBATCH -C gpu
#SBATCH -q preempt
#SBATCH -t 12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -J wl_fm
#SBATCH -o logs/fm_%j.out

export SLURM_CPU_BIND="cores"
export OMP_NUM_THREADS=8

# Optional queue hedge: PEER_JOB is a sibling submission of the same run in another QOS
# (e.g. preempt vs regular). Whichever starts first owns the run; the other yields.
if [ -n "${PEER_JOB:-}" ]; then
    peer_state=$(squeue -h -j "$PEER_JOB" -o %T 2>/dev/null)
    if [ "$peer_state" = "RUNNING" ] || [ "$peer_state" = "COMPLETING" ]; then
        echo "peer job $PEER_JOB is already running this run; exiting"; exit 0
    fi
    scancel "$PEER_JOB" 2>/dev/null && echo "cancelled pending peer job $PEER_JOB (state was '$peer_state')"
fi

module load conda
conda activate diffuser
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

RUN=${RUN:-fm_uncond_vpred_v1}; COND=${COND:-none}; PARAM=${PARAM:-v}; STEPS=${STEPS:-60000}; EXTRA=${EXTRA:-}
SCRIPT="$(pwd)/submit_train_fm.sh"

# Never rely on the time limit: 10 min before it (USR1), submit a continuation in the same
# QOS (it auto-resumes from last_checkpoint.pt) and stop this one. No-op if training finished.
continue_later() {
    echo "[$(date)] time limit approaching: submitting continuation of $RUN"
    next=$(RUN=$RUN COND=$COND PARAM=$PARAM STEPS=$STEPS EXTRA="$EXTRA" \
           sbatch --parsable -q "${SLURM_JOB_QOS#gpu_}" -t "${CONT_TIME:-06:00:00}" "$SCRIPT")
    echo "continuation job: $next"
    kill "$TRAIN_PID" 2>/dev/null; wait "$TRAIN_PID" 2>/dev/null
    exit 0
}
trap continue_later USR1

torchrun --standalone --nproc_per_node=4 train_fm.py \
    --cond $COND --param $PARAM --name $RUN --steps $STEPS \
    --batch_size 64 --workers 8 --ckpt_every ${CKPT_EVERY:-5000} $EXTRA &
TRAIN_PID=$!
wait "$TRAIN_PID"
