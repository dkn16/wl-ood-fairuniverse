#!/bin/bash
# Light latents (16 Oct) for every package set, then the light feature tables. PART=1: null + extra a/b + benchmark (8,484 maps);
# PART=2: public test (10,000). SPECS: flow:method:steps:tag ...; VARIANTS: name:Ctag:Atag:Btag ... (light_tables.py, one GPU each).
# Paths: WL_PKG = package directory: pipeline/ (code) with models/, data/ (mask), null/ and work/ next to it (default: the repository's
# wlpkg/, into which the assets are placed; the pipeline finds them relative to its own location); WL_TEST = the public
# test maps (default $WL_DATA/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy); tables go to $WL_LIGHT (light_tables.py). One node, 4 GPUs.
L=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$L"); P=${WL_PKG:-$REPO/wlpkg}; CODE=$P/pipeline
T=${WL_TEST:-${WL_DATA:-$REPO/data}/WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy}
export PYTHONPATH=$CODE:$P/vendor PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 FM_DATA_DIR=$P/data FM_RUNS_DIR=$P/models FM_BLOCKS=20 WL_PKG=$P
cd $P; echo "[$(date)] part $PART on $(hostname), job ${SLURM_JOB_ID}; specs $SPECS; variants $VARIANTS"
if [ "$PART" = 1 ]; then SETS="null/heldout_maps.npy:2000000:null/work:1 null/extra_maps_a.npy:2002020:null/work_extra_a:1 null/extra_maps_b.npy:2004242:null/work_extra_b:1 work/bench/maps.npy::work/bench:0"; LSETS=null,extra_a,extra_b,bench
  [ -n "$NO_BENCH" ] && { SETS=${SETS% work/bench*}; LSETS=null,extra_a,extra_b; }     # NO_BENCH=1: the null tables alone
else SETS="$T::work/public_test:0"; LSETS=test; fi
declare -A NAME=([B]=fm_cond4_xpred_v1 [A]=fm_cond_xpred_v2 [C]=fm_cond4_xpred_clean_v1 [U]=fm_uncond_xpred_clean_v1)
for s in $SETS; do IFS=: read m nb w nm <<< "$s"; [ "$nm" = 1 ] && cdn=cond_dn0.npy || cdn=cond_dn4ens.npy; nbarg=""; [ -n "$nb" ] && nbarg="--noise_seed_base $nb"
  for sp in $SPECS; do IFS=: read f meth st tag <<< "$sp"
    case $f in A) ck="--ckpt raw_step60000.pt --weights raw"; cf=cond_bnn.npy;; B) ck="--ckpt raw_step60000.pt --weights raw"; cf=$cdn;;
               C) ck="--ckpt ema_step60000.pt --weights ema --xt_from_obs --t_start 0.522"; cf=$cdn;;
               U) ck="--ckpt ema_step60000.pt --weights ema --xt_from_obs --t_start 0.522"; cf=""; [[ $w == *extra* ]] && continue;; esac   # unconditional: no conditioning, not needed on the extra null sets
    torchrun --standalone --nproc_per_node=4 $CODE/compute_latent_ps.py --name ${NAME[$f]} $ck --steps $st --method $meth --logdet 0 --split file --maps $m $nbarg ${cf:+--cond_file $w/$cf} --out $w/latent_$tag.npz 2>&1 | grep -v "Warning\|rank [123]" | tail -1
    [ -f $w/latent_$tag.npz ] || echo "FAILED $w $tag"; done
  echo "[$(date)] $w latents done"; done
g=0; for v in $VARIANTS; do IFS=: read name ct at bt ut <<< "$v"
  ( CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=32 LIGHT_SETS=$LSETS python $L/light_tables.py $name $ct $at $bt $ut 2>&1 | tail -6 ) & g=$((g + 1)); done; wait
echo "[$(date)] ALL DONE"
