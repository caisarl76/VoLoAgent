#!/usr/bin/env bash
# 222 handover loop panes. Every command is TYPED, NOT RUN: press Enter in pane-title order
# T0 -> T1 -> T2 -> k -> rec -> T3 -> T4.   Usage: handover_panes.sh [trials] [loop-folder-on-pc2]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
S=g1-handover; P222=pc2_222; WS=192.168.0.62
TRIALS=${1:-10}
LOOP=${2:-'~/GR00T-WholeBodyControl-loop-repro1029-20261208'}
PY='~/GR00T-WholeBodyControl-harness-20261022/venv/bin/python'
CLI="PYTHONPATH=\$PWD $PY -m vlm_orchestrator.harness.g1.cli --profile session-profile.yaml --endpoint ipc:///tmp/volo-g1-harness.sock"
NAME=handover-$(date +%m%d-%H%M)
SDK='thirdparty/unitree_sdk2/thirdparty/lib/aarch64'
pane() {
  if tmux list-windows -t "$S" -F '#W' | grep -qx "$1"; then tmux split-window -t "$S:$1"
  else tmux new-window -t "$S" -n "$1"; tmux set-option -w -t "$S:$1" pane-border-status top; tmux set-option -w -t "$S:$1" pane-border-format " #{pane_title} "; fi
  tmux select-pane -t "$S:$1" -T "$2"; tmux send-keys -t "$S:$1" "$3"; tmux select-layout -t "$S:$1" tiled
}
tmux has-session -t "$S" 2>/dev/null && { echo "tmux session $S exists: tmux kill-session -t $S" >&2; exit 1; }
tmux new-session -d -s "$S" -n ws -x 220 -y 60
tmux send-keys -t "$S:ws" "tail -f /tmp/sonic_policy_server_5571.log /tmp/vlm_8301.log" Enter
pane 222 T0 "ssh -t $P222 'cd ~/GR00T-WholeBodyControl && .venv_camera/bin/python -u -m gear_sonic.camera.composed_camera --ego-view-camera realsense --realsense-enable-depth --port 5555'"
pane 222 T1 "ssh -t $P222 'cd ~/GR00T-WholeBodyControl-deploy-20261027/gear_sonic_deploy && { conda deactivate 2>/dev/null; source scripts/setup_env.sh; export LD_PRELOAD=\$PWD/$SDK/libddsc.so:\$PWD/$SDK/libddscxx.so; just run g1_deploy_onnx_ref enP8p1s0 policy/sonic_v1_1/model_decoder.onnx reference/example/ --obs-config policy/sonic_v1_1/observation_config.yaml --encoder-file policy/sonic_v1_1/model_encoder.onnx --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type zmq_manager --output-type all --zmq-host localhost --harness-planner-hold; }'"
pane 222 T2 "ssh -t $P222 'cd $LOOP && grep policy_host: session-profile.yaml && rm -f /tmp/volo-g1-harness.sock && PYTHONPATH=\$PWD $PY -u -m gear_sonic.scripts.run_vla_inference --harness-endpoint ipc:///tmp/volo-g1-harness.sock --harness-profile session-profile.yaml --camera-host 127.0.0.1 --camera-port 5555 2>&1 | tee harness-\$(date +%H%M%S).log'"
# k goes through send_k_once.py: it sends k only when the harness reports controller_running false.
pane 222 k "ssh $P222 'cd $LOOP && PYTHONPATH=\$PWD $PY -u -' < $HERE/send_k_once.py; sleep 3; ssh $P222 'cd $LOOP && $CLI status'"
pane 222 rec "ssh -t $P222 'cd $LOOP && PYTHONPATH=\$PWD $PY -u g1_record_telemetry.py telemetry-$NAME.npz --seconds 1800 2>&1 | tee recorder-$NAME.log'"
pane 222 T3 "ssh -t $P222 'cd $LOOP && $CLI loop --session-dir sessions/$NAME --trials $TRIALS --vlm-base-url http://$WS:8301/v1 --vlm-model qwen3-vl-4b'"
pane 222 T4 "ssh -t $P222 'cd $LOOP && $CLI verdict --session-dir sessions/$NAME'"
echo "session $S ready, loop session name $NAME.  Open:  tmux attach -t $S   (window 222)"
