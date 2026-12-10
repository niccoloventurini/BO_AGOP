#!/usr/bin/env bash
# Quick comparison of RFM variants (2 seeds) on datasets where the metric matters most.
# Usage (from src/Open_ML_Dataset):  bash run_variants.sh   -> results in results_variants/
set -u
OUT=results_variants
SEEDS=0-1
DATASETS="isolet superconduct cpu_act pol Ailerons elevators MiamiHousing2016 Brazilian_houses wine_quality"
COMMON="--datasets $DATASETS --seeds $SEEDS --ard_lr 0.05 --save_predictions --out_dir $OUT"

# baseline (thesis settings): reuse the runs already in results/ for seeds 0-1, compute only what is missing
for d in $DATASETS; do
  mkdir -p $OUT/$d
  cp -n results/$d/*_seed[01].json $OUT/$d/ 2>/dev/null
  cp -n results/$d/*_seed[01].npz  $OUT/$d/ 2>/dev/null
done
uv run python benchmark.py $COMMON
uv run python benchmark.py $COMMON --models GP-RFM --gp_stage mle

run_variant () {   # $1 = tag, rest = options
  local tag=$1; shift
  uv run python benchmark.py $COMMON --tag $tag "$@"
  uv run python benchmark.py $COMMON --tag $tag --models GP-RFM --gp_stage mle "$@"
}
run_variant rel     --spd_floor relative
run_variant rel_med --spd_floor relative --rfm_gamma median
uv run python benchmark.py $COMMON --tag rel_med_ls50 --models GP-RFM-ARD-each-it \
    --spd_floor relative --rfm_gamma median --ard_ls_max 50

uv run python aggregate.py --results_dir $OUT
