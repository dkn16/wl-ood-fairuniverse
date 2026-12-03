#!/bin/bash
# Recipe of the `model` output of astra.yaml: the Codabench model ZIP of a light variant, as one file.
# Maps the decisions of astra.yaml onto build_light_zip.py's arguments and lays the declared inputs out as the $WL_PKG / $WL_LIGHT
# trees that script reads (links in a temporary directory; the submission is staged there too, only the ZIP reaches --out).
#   astra_model.sh --statistics fourteen|twelve --integration ab2_477 --u-steps two --checkpoints <models dir> --mask <mask.npy>
#                  --si-null <si_null.npz> --null-features <null_features.npz> --u-null <u_null.npz> --out <model.zip>
set -euo pipefail
L=$(cd "$(dirname "$0")" && pwd)
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || { echo "astra_model.sh: $1 needs a value" >&2; exit 2; }
  case $1 in
    --statistics) STAT=$2;; --integration) INTEG=$2;; --u-steps) USTEPS=$2;; --checkpoints) CKPT=$2;; --mask) MASK=$2;;
    --si-null) SI=$2;; --null-features) FEAT=$2;; --u-null) UNULL=$2;; --out) OUT=$2;;
    *) echo "astra_model.sh: unknown argument $1" >&2; exit 2;;
  esac; shift 2
done

# flow_integration: AB2 steps of the B / A / C flows. The null tables are specific to the integrator; only 4 / 7 / 7 is a declared input.
case $INTEG in
  ab2_477) STEPS="ab2:4 ab2:7 ab2:7"; TAG=477;;
  *) echo "astra_model.sh: flow_integration=$INTEG has no declared null tables (excluded in astra.yaml)" >&2; exit 2;;
esac
# statistic_set (+ u_flow_steps, which only enters the 14-statistic model): the variant name and the U-flow arguments
case $STAT in
  fourteen)
    case $USTEPS in
      two) U=2;;
      *) echo "astra_model.sh: u_flow_steps=$USTEPS has no declared u_null table (excluded in astra.yaml)" >&2; exit 2;;
    esac
    VARIANT=GU_${TAG}_$U; UARGS="--u ab2:$U";;
  twelve) VARIANT=G_$TAG; UARGS="";;
  *) echo "astra_model.sh: unknown statistic_set=$STAT" >&2; exit 2;;
esac

T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/pkg/data" "$T/pkg/null" "$T/light/$VARIANT"
ln -s "$(realpath "$CKPT")" "$T/pkg/models"
ln -s "$(realpath "$MASK")" "$T/pkg/data/WIDE12H_bin2_2arcmin_mask.npy"
ln -s "$(realpath "$SI")" "$T/pkg/null/si_null.npz"
ln -s "$(realpath "$FEAT")" "$T/light/$VARIANT/null_features.npz"
if [ "$STAT" = fourteen ]; then ln -s "$(realpath "$UNULL")" "$T/light/$VARIANT/u_null.npz"; fi

# bf16 GroupNorm (--gn) belongs to the ab2_477 tables: they were built with FM_GN_BF16=1
WL_PKG=$T/pkg WL_LIGHT=$T/light WL_DIST=$T/dist python "$L/build_light_zip.py" "$VARIANT" $STEPS --gn $UARGS
mkdir -p "$(dirname "$OUT")"
mv "$T/dist/codabench_model_light_$VARIANT.zip" "$OUT"
