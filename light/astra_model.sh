#!/bin/bash
# Recipe of the `model` output of astra.yaml: the Codabench model ZIP of a light variant, as one file.
# Maps the decisions of astra.yaml onto build_light_zip.py's arguments and lays the declared inputs out as the $WL_PKG / $WL_LIGHT
# trees that script reads (in a temporary directory; the submission is staged there too, only the ZIP reaches --out).
#   astra_model.sh --statistics fourteen|twelve --integration ab2_477 --u-steps two --mask <mask.npy>
#                  --null-tables <null_tables.tar> --checkpoint <ckpt.tar> [--checkpoint ...] --out <model.zip>
# The checkpoint tars are the outputs of training/astra.yaml (one directory of wlpkg/models each); the null tables are the
# `null_tables` output (astra_null_tables.sh), built from those same checkpoints.
set -euo pipefail
L=$(cd "$(dirname "$0")" && pwd); R=$(dirname "$L"); CKPTS=()
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || { echo "astra_model.sh: $1 needs a value" >&2; exit 2; }
  case $1 in
    --statistics) STAT=$2;; --integration) INTEG=$2;; --u-steps) USTEPS=$2;; --mask) MASK=$2;;
    --null-tables) TABLES=$(realpath "$2");; --checkpoint) CKPTS+=("$(realpath "$2")");; --out) OUT=$2;;
    *) echo "astra_model.sh: unknown argument $1" >&2; exit 2;;
  esac; shift 2
done

# flow_integration: AB2 steps of the B / A / C flows; they must be those the null tables were built with (astra_null_tables.sh)
case $INTEG in
  ab2_477) STEPS="ab2:4 ab2:7 ab2:7"; TAG=477;;
  *) echo "astra_model.sh: flow_integration=$INTEG is excluded in astra.yaml" >&2; exit 2;;
esac
# statistic_set (+ u_flow_steps, which only enters the 14-statistic model): the variant name and the U-flow arguments
case $STAT in
  fourteen)
    case $USTEPS in
      two) U=2;;
      *) echo "astra_model.sh: u_flow_steps=$USTEPS is excluded in astra.yaml" >&2; exit 2;;
    esac
    VARIANT=GU_${TAG}_$U; UARGS="--u ab2:$U";;
  twelve) VARIANT=G_$TAG; UARGS="";;
  *) echo "astra_model.sh: unknown statistic_set=$STAT" >&2; exit 2;;
esac

T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/pkg/models" "$T/pkg/data" "$T/pkg/null" "$T/light/$VARIANT"
for c in "${CKPTS[@]}"; do tar -xf "$c" -C "$T/pkg/models"; done
cp "$R/wlpkg/models_configs/densenet/clip_range.json" "$T/pkg/models/densenet/"
ln -s "$(realpath "$MASK")" "$T/pkg/data/WIDE12H_bin2_2arcmin_mask.npy"
tar -xf "$TABLES" -C "$T/light/$VARIANT"                       # null_features.npz, u_null.npz (read only by the 14-statistic model), si_null.npz
mv "$T/light/$VARIANT/si_null.npz" "$T/pkg/null/si_null.npz"

# bf16 GroupNorm (--gn) belongs to the ab2_477 tables: they were built with FM_GN_BF16=1
WL_PKG=$T/pkg WL_LIGHT=$T/light WL_DIST=$T/dist python "$L/build_light_zip.py" "$VARIANT" $STEPS --gn $UARGS
mkdir -p "$(dirname "$OUT")"
mv "$T/dist/codabench_model_light_$VARIANT.zip" "$OUT"
