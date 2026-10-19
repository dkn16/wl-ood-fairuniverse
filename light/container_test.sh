#!/bin/bash
# The unzipped submission inside the competition image (ayaga3540/fair_universe:v1.0, shifter), one GPU, 4 logical CPUs, default temp
# directory, first $LIMIT public maps through the local ingestion stand-in. SUB: unzipped submission; OUT: saved scores.
# NERSC shifter; elsewhere the equivalent is  docker run --gpus 1 --cpus 4 -v ... ayaga3540/fair_universe:v1.0 python3 local_ingestion_test.py ...
L=$(cd "$(dirname "$0")" && pwd); T=${WL_TEST:-${WL_DATA:-$(dirname "$L")/data}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy}
C=$(python3 - <<'PY'
import os
cpus = sorted(os.sched_getaffinity(0)); out = []
for c in cpus:
    sib = sorted(int(x) for x in open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().replace("-", ",").split(","))
    if all(s in cpus for s in sib) and not set(sib) & set(out): out += sib
    if len(out) >= 4: break
print(",".join(map(str, out[:4])))
PY
)
mkdir -p $TMPD; echo "[$(date)] $(hostname), job ${SLURM_JOB_ID}; CPUs $C; submission $SUB; $LIMIT maps; threads ${THREADS:-default}"
# THREADS=host: force the thread pools a CPU-quota container would start (torch 128, OpenBLAS 64) onto the 4 CPUs
X=""; [ "$THREADS" = host ] && X="OMP_NUM_THREADS=128 OPENBLAS_NUM_THREADS=64"
/usr/bin/time -v env -i HOME=$HOME PATH=/usr/bin:/bin ${WL_CHUNK:+WL_CHUNK=$WL_CHUNK} ${WL_KEEP_WORK:+WL_KEEP_WORK=$WL_KEEP_WORK} ${WL_WORK_ROOT:+WL_WORK_ROOT=$WL_WORK_ROOT} TMPDIR_TEST=$TMPD SAVE_SCORES=$OUT $X taskset -c $C shifter --module=gpu --image=ayaga3540/fair_universe:v1.0 \
  python3 $L/local_ingestion_test.py $SUB $T $LIMIT 2>&1 | grep -v "Warning\|warn(" | grep -E "timing|wl-ood|GroupNorm|OK|test data|Elapsed|Maximum resident|Error|error|Traceback|File |assert|FAILED|line [0-9]"
echo "[$(date)] ALL DONE"
