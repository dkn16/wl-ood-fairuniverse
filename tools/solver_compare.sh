#!/bin/bash
# Solver comparison (16 Oct): first 200 null maps, same noise / start-noise seeds as the reference latents. FLOW=C or A.
REPO=$(cd "$(dirname "$0")/.." && pwd); P=${WL_PKG:-$REPO/wlpkg}; O=${WL_SOLVER_OUT:-$REPO/work/solver_cmp}; mkdir -p $O
export PYTHONPATH=$P/pipeline PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 FM_DATA_DIR=$P/data FM_RUNS_DIR=$P/models FM_BLOCKS=20 CUDA_VISIBLE_DEVICES=0
cd $P
for cfg in euler:20 midpoint:10 ab2:20 ab2:10; do IFS=: read m s <<< "$cfg"; out=$O/${FLOW}_${m}${s}.npz; rm -rf $O/_parts_${FLOW}_${m}${s}*
  if [ "$FLOW" = C ]; then python $P/pipeline/compute_latent_ps.py --name fm_cond4_xpred_clean_v1 --ckpt ema_step60000.pt --weights ema --xt_from_obs --t_start 0.522 --steps $s --method $m --logdet 0 --split file --maps null/heldout_maps.npy --noise_seed_base 2000000 --limit 200 --cond_file null/work/cond_dn0.npy --out $out > $O/${FLOW}_${m}${s}.log 2>&1
  else python $P/pipeline/compute_latent_ps.py --name fm_cond_xpred_v2 --ckpt raw_step60000.pt --weights raw --steps $s --method $m --logdet 0 --split file --maps null/heldout_maps.npy --noise_seed_base 2000000 --limit 200 --cond_file null/work/cond_bnn.npy --out $out > $O/${FLOW}_${m}${s}.log 2>&1; fi
  echo "$FLOW $m $s: $(ls $out 2>/dev/null && echo ok || tail -2 $O/${FLOW}_${m}${s}.log)"; done
