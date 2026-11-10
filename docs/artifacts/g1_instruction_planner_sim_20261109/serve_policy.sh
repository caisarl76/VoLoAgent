#!/usr/bin/env bash
# Isaac-GR00T PolicyServer for the trash subtask checkpoint on :15558, GPU 0 (simulation run, 2026-11-10).
# Same wrapper as the 2026-10-06 bottle runs (serve_pnp_bottle_offline.py: offline Cosmos-Reason2-2B shim),
# run from the isaac-gr00t-2a08eec venv. Usage: serve_policy.sh LOGFILE   (stop it with kill -INT on its group)
set -euo pipefail
LOG=${1:?log file}
cd /home/jihun/work/GR00T-WholeBodyControl
exec env -u XDG_CACHE_HOME CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1 \
  PYTHONPATH=/mnt/data/jihun/code/isaac-gr00t-2a08eec \
  setsid /mnt/data/jihun/venvs/isaac-gr00t-2a08eec/bin/python -u gear_sonic/scripts/serve_pnp_bottle_offline.py \
  --model-path /mnt/data/jihun/g1_models/pnp_trash_subtasks_n17_20260828/checkpoint-20000 \
  --embodiment-tag UNITREE_G1_SONIC --device cuda:0 --host 127.0.0.1 --port 15558 > "$LOG" 2>&1
