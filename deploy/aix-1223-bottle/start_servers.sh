#!/usr/bin/env bash
# Workstation: start the VLM (GPU 0, :8301) and the policy/VLA server (GPU 1, :5571) in tmux, offline.
# Commands are the ones session voloagent-57 used (its NOTES.md section b), with the policy also in tmux.
set -euo pipefail
python3 - <<'PY' || { echo "GPU not usable: reboot first (nvidia driver mismatch?)" >&2; exit 1; }
import subprocess, sys
r = subprocess.run(["/home/jihun/work/lerobot/.venv/bin/python", "-c", "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"], capture_output=True, text=True)
print("torch cuda:", r.stdout.strip()); sys.exit(0 if r.stdout.startswith("True 2") else 1)
PY
mountpoint -q /mnt/data || { echo "/mnt/data is not mounted" >&2; exit 1; }
# Preflight (added 2026-12-16). The policy server ran out of memory with 9.0 GiB free on a 12 GB card and loads on an
# empty one, so GPU 1 must be nearly empty. NEED_MIB is a guess between those two points: raise or lower it if needed.
NEED_MIB=${NEED_MIB:-10000}
if ! pgrep -f 'sonic_policy_server.py.*--port 5571' >/dev/null; then
  FREE=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
  if [ "$FREE" -lt "$NEED_MIB" ]; then
    echo "GPU 1 has $FREE MiB free, the policy server needs about $NEED_MIB. Stop these first:" >&2
    for p in $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader); do ps -o pid=,lstart=,args= -p "$p" | cut -c1-200 >&2; done
    exit 1
  fi
fi
# A tmux session left by a failed start would make the lines below skip that server without a message.
pgrep -f g1_local_vlm_server.py >/dev/null || tmux kill-session -t vlm 2>/dev/null || true
pgrep -f 'sonic_policy_server.py.*--port 5571' >/dev/null || tmux kill-session -t policy 2>/dev/null || true
ENVV='env -u XDG_CACHE_HOME HF_HOME=/mnt/data/cache/huggingface HF_HUB_OFFLINE=1'
tmux has-session -t vlm 2>/dev/null || {
  tmux new-session -d -s vlm -c /home/jihun/work/VoLoAgent/.worktrees/g1-harness
  tmux send-keys -t vlm "$ENVV CUDA_VISIBLE_DEVICES=0 /home/jihun/work/lerobot/.venv/bin/python -u scripts/g1_local_vlm_server.py --model /home/jihun/snap/alacritty/common/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17 --served-name qwen3-vl-4b --host 0.0.0.0 --port 8301 --min-free-gb 9 2>&1 | tee /tmp/vlm_8301.log" Enter
}
tmux has-session -t policy 2>/dev/null || {
  tmux new-session -d -s policy -c /home/jihun/work/lerobot/examples/g1_dex3_training
  tmux send-keys -t policy "$ENVV CUDA_VISIBLE_DEVICES=1 /home/jihun/work/lerobot/.venv/bin/python -u sonic_policy_server.py --policy-path /mnt/data/jihun/g1_models/wbt_groot_handover261015_he_full/pretrained_model --port 5571 --backbone-dtype bfloat16 --noise-scale 0 2>&1 | tee /tmp/sonic_policy_server_5571.log" Enter
}
echo "started. Wait for:  'serving qwen3-vl-4b on http://0.0.0.0:8301/v1'  and  'ready on port 5571'"
echo "watch:  tail -f /tmp/vlm_8301.log /tmp/sonic_policy_server_5571.log"
