#!/bin/bash
# Run one Python job on one GPU of the training box and log its output.
#   gpu_run.sh GPU LOGNAME python-args...
# e.g. gpu_run.sh 0 m2 train_jax.py --model 2 --seed 0 --out ~/neural_canvas_train/runs/m2
# Start it inside tmux (one window per job) so it survives a dropped connection.
set -o pipefail
GPU=$1; NAME=$2; shift 2
ROOT=~/neural_canvas_train
mkdir -p "$ROOT/logs"
cd "$ROOT/code/training" || exit 1
# The system LD_LIBRARY_PATH points at an older CUDA; JAX must use the CUDA libraries in its venv.
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES="$GPU" XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$ROOT/.venv/bin/python" "$@" 2>&1 | tee "$ROOT/logs/$NAME.log"
echo "EXIT $? $(date -Is)" >> "$ROOT/logs/$NAME.log"
