#!/usr/bin/env bash
# Launch the BO grid of the thesis in a tmux session: one window per (problem, kernel), each window runs
# d in DIMS (default 5,10,15; thesis: DIMS=10,30,50) x seeds 0-4 sequentially, THREADS threads per window.
# DEVICE=cpu (default, CUDA_VISIBLE_DEVICES= so nothing goes to the GPU) or DEVICE=cuda (all windows share the GPU).
# All arguments are passed to run_bo.py (same options as the OpenML benchmark).
#
#   bash src/BO/run_bo_grid.sh --budget 1000                                 # thesis configuration (fixed code)
#   bash src/BO/run_bo_grid.sh --ard_lr 0.05 --spd_floor relative --rfm_gamma median --ard_ls_max 50 \
#        --y_norm always --tag v2                                            # OpenML configuration
#   THREADS=4 KERNELS="MahalanobisLaplace" PROBLEMS=deterministic bash src/BO/run_bo_grid.sh
#   DEVICE=cuda bash src/BO/run_bo_grid.sh --budget 1500 --tag b1500                    # on the GPU
#
# With Matern and --matern_ls one (thesis; default is gamma since 2026-12-16), --rfm_gamma median is replaced by fixed.
# Interrupted runs: launch the same command again (finished cases are skipped, unfinished ones resumed).
# Follow: tmux attach -t <session printed at start>   (Ctrl-b n / p: next / previous window, Ctrl-b d: detach)
set -euo pipefail
EXTRA="$*"
THREADS=${THREADS:-2}
DEVICE=${DEVICE:-cpu}
DIMS=${DIMS:-5,10,15}
SEEDS=${SEEDS:-0-4}
PROBLEMS=${PROBLEMS:-"gp_sample deterministic"}
KERNELS=${KERNELS:-"MahalanobisLaplace LaplaceSquared Matern"}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SESSION=${SESSION:-bo_$(date +%m%d_%H%M)}

tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session $SESSION already exists"; exit 1; }
tmux new-session -d -s "$SESSION" -n info "echo session $SESSION: DEVICE=$DEVICE run_bo.py $EXTRA; bash"
for problem in $PROBLEMS; do
  for kernel in $KERNELS; do
    opts="$EXTRA"
    # Matern: the median bandwidth needs --matern_ls gamma (default of run_bo.py since 2026-12-16); with
    # --matern_ls one (thesis) fall back to a fixed gamma
    if [[ "$kernel" == "Matern" && "$opts" == *"--matern_ls one"* ]]; then opts="${opts//--rfm_gamma median/--rfm_gamma fixed}"; fi
    if [[ "$DEVICE" == "cpu" ]]; then envs="CUDA_VISIBLE_DEVICES="; else envs="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"; fi
    cmd="cd $ROOT && $envs uv run python src/BO/run_bo.py --problems $problem --kernel $kernel \
--dims $DIMS --seeds $SEEDS --threads $THREADS --device $DEVICE $opts; echo DONE; bash"
    tmux new-window -t "$SESSION" -n "${problem:0:3}_${kernel:0:7}" "$cmd"
  done
done
echo "started tmux session $SESSION ($(tmux list-windows -t "$SESSION" | wc -l) windows). Attach: tmux attach -t $SESSION"