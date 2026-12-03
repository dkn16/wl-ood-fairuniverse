#!/bin/bash
# Recipe of the `null_tables` output of astra.yaml: the calibration tables of a light variant, rebuilt from a set of trained
# checkpoints, as one tar (null_features.npz, u_null.npz, si_null.npz). The steps are those of the README ("Reproducing the
# submission from scratch", 3-6) without the benchmark and public-test sets, which only the evaluation needs:
#   package directory from the checkpoints -> null maps (build_null.py) -> regressor outputs (prepare_sets.py) -> SI calibration
#   table (build_final_tables.py, variant_infer.py) -> flow latents and feature tables (run_light_ab2.sh PART=1, light_tables.py)
#   astra_null_tables.sh --integration ab2_477 --u-steps two --kappa <maps.npy> --labels <labels.npy> --mask <mask.npy>
#                        --checkpoint <ckpt.tar> [--checkpoint ...] --out <null_tables.tar>
# One node with 4 GPUs. Environment:
#   WL_WORK_DIR    where the package directory is built (default: a temporary directory). About 20 GB.
#   WL_NULL_LIMIT  keep only the first N maps of every null set: for smoke tests.
set -euo pipefail
L=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$L"); CKPTS=()
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || { echo "astra_null_tables.sh: $1 needs a value" >&2; exit 2; }
  case $1 in
    --integration) INTEG=$2;; --u-steps) USTEPS=$2;; --kappa) KAPPA=$2;; --labels) LABELS=$2;; --mask) MASK=$2;;
    --checkpoint) CKPTS+=("$(realpath "$2")");; --out) OUT=$2;;
    *) echo "astra_null_tables.sh: unknown argument $1" >&2; exit 2;;
  esac; shift 2
done
OUT=$(realpath -m "$OUT")

# flow_integration, u_flow_steps: flow:method:steps:tag of every latent, and the variant's tags (C, A, B, U)
case $INTEG in
  ab2_477) SPECS="B:ab2:4:Bg4 A:ab2:7:Ag7 C:ab2:7:Cg7"; TAGS=Cg7:Ag7:Bg4; GN=1;;
  *) echo "astra_null_tables.sh: flow_integration=$INTEG is excluded in astra.yaml" >&2; exit 2;;
esac
case $USTEPS in
  two) SPECS="$SPECS U:ab2:2:Ug2"; TAGS=$TAGS:Ug2;;
  *) echo "astra_null_tables.sh: u_flow_steps=$USTEPS is excluded in astra.yaml" >&2; exit 2;;
esac

T=$(mktemp -d ${WL_WORK_DIR:+-p "$WL_WORK_DIR"}); trap 'rm -rf "$T"' EXIT
PKG=$T/pkg; mkdir -p "$PKG/models" "$PKG/data" "$PKG/null" "$T/public"
# the pipeline locates models/, data/ and null/ next to itself, so it is copied, not linked
cp -r "$R/wlpkg/pipeline" "$R/wlpkg/vendor" "$PKG/"; cp "$R/wlpkg/build_null.py" "$R/wlpkg/build_final_tables.py" "$PKG/"
for c in "${CKPTS[@]}"; do tar -xf "$c" -C "$PKG/models"; done
cp "$R/wlpkg/models_configs/densenet/clip_range.json" "$PKG/models/densenet/"
ln -s "$(realpath "$MASK")" "$PKG/data/WIDE12H_bin2_2arcmin_mask.npy"
ln -s "$(realpath "$KAPPA")" "$T/public/WIDE12H_bin2_2arcmin_kappa_newrealization.npy"
ln -s "$(realpath "$LABELS")" "$T/public/label_newrealization.npy"
ln -s "$(realpath "$MASK")" "$T/public/WIDE12H_bin2_2arcmin_mask.npy"
export WL_PKG=$PKG WL_DATA=$T/public WL_LIGHT=$T/light PYTHONDONTWRITEBYTECODE=1 FM_BLOCKS=20

echo "[$(date +%T)] null maps"
(cd "$PKG" && python build_null.py --extract --extract_random --extract_extra)
if [ -n "${WL_NULL_LIMIT:-}" ]; then
  python - "$PKG/null" "$WL_NULL_LIMIT" <<'EOF'
import sys, numpy as np
from pathlib import Path
d, n = Path(sys.argv[1]), int(sys.argv[2])
for f in ("heldout_maps", "extra_maps", "extra_maps_a", "extra_maps_b", "clean_seed_a", "clean_seed_b"):
    a = np.load(d / f"{f}.npy")[:n]; np.save(d / f"{f}.npy", a); print(f"smoke test: null/{f}.npy cut to {len(a)} maps")
EOF
fi

echo "[$(date +%T)] regressor outputs (GPUs 0-2) and the SI calibration set (GPU 3)"
pids=()
g=0; for s in null extra_a extra_b; do python "$L/prepare_sets.py" $s --gpu $g & pids+=($!); g=$((g + 1)); done
( cd "$PKG" && python build_final_tables.py --split fold0ext --gpu 3 &&
  WL_VARIANT_OUT=$T/variant python "$R/training/regressors/variant_infer.py" "$PKG/models/densenet/seed0" \
    --maps "$PKG/null/extra_maps.npy" --noise_seed_base 2002020 --tag fold0ext --gpu 3 &&
  SEED0_FOLD0EXT=$T/variant/seed0/infer_fold0ext.npz python build_final_tables.py --si_null ) & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

echo "[$(date +%T)] flow latents and feature tables"
FM_GN_BF16=$GN SPECS="$SPECS" VARIANTS="v:$TAGS" NO_BENCH=1 PART=1 bash "$L/run_light_ab2.sh"

for f in "$T/light/v/null_features.npz" "$T/light/v/u_null.npz" "$PKG/null/si_null.npz"; do
  [ -f "$f" ] || { echo "astra_null_tables.sh: $f was not written" >&2; exit 1; }
done
mkdir -p "$T/out" "$(dirname "$OUT")"
cp "$T/light/v/null_features.npz" "$T/light/v/u_null.npz" "$PKG/null/si_null.npz" "$T/out/"
tar -cf "$OUT" -C "$T/out" null_features.npz si_null.npz u_null.npz
echo "[$(date +%T)] $OUT"
