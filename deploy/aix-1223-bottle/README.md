# AIX 2026-12-23: bottle handover scripts (robot .222)

The scripts used for the bottle handover at the AI-Experience Day rehearsal (2026-12-18) and event (2026-12-23).
The loop is the one in [the runbook](../../docs/instructions/g1-autonomous-loop-runbook.md). These scripts only start it in a fixed order.
Paths are the lab workstation's (192.168.0.62) and PC2 .222's. Change them before you use the scripts on another machine.

| File | Runs on | What it does |
|---|---|---|
| `start_servers.sh` | workstation | Starts the VLM (GPU 0, :8301) and the s08 policy server (GPU 1, :5571) in tmux sessions `vlm` and `policy`, offline. It stops first if GPU 1 is not nearly empty. |
| `handover_panes.sh [trials] [loop folder on PC2]` | workstation | Makes tmux session `g1-handover` with panes T0 camera, T1 SONIC deploy, T2 harness, k, rec, T3 loop, T4 verdicts. The commands are typed, not run. |
| `send_k_once.py` | PC2 (k pane) | Sends `k` to the harness key port only when the harness reports `controller_running: false`. A second `k` would stop SONIC. |
| `summarize_session.py <session folder>` | workstation | Prints verdicts and delays (seen->start, episode, seen->offer, offer->taken) as a Markdown table. |
| `pipeline-explainer.html` | browser | A one-page explanation of the parts of the pipeline. |

Order: `start_servers.sh`, wait for `serving qwen3-vl-4b` and `ready on port 5571`, then `handover_panes.sh 10`, `tmux attach -t g1-handover`,
and press Enter in pane order T0 -> T1 -> T2 -> k -> rec -> T3 -> T4.

Safety rules of the event:
- A person starts SONIC and the controller. Keep the robot on a gantry or rope during tests.
- Stop SONIC only with `O` in the T1 pane. Do not stop it with `stop=true`, a second `k`, or by killing the process.

Self-checks (no robot needed): `python send_k_once.py --self-check` and `python summarize_session.py --self-check`.
