# Instruction planner chain in simulation (2026-11-10, definition of done item 3)

SIMULATION FIXTURE ONLY. The scene is empty: no table, apple or bin. The run proves the chain: plan, Enter,
the skills, resumable PAUSED stops, Enter retry, `d`, and the next skill starting from the held pause. It does not
qualify the checkpoint, and nothing is grasped.

"throw the apple away" ran through `cli task`. The native executor, the trash GR00T checkpoint, the rendered head
camera and the real VLM (for both the plan and the completion checks) were all in the loop. Result:
`completed`, exit 0. All four skills started in order, with one Enter retry, and all four were marked done with `d`.
There were 5 stops, each a confirmed PAUSED hold, with no `cancel` and no `INTERRUPTED`.

## Stack

| Part | What ran |
|---|---|
| CLI | VoLoAgent `ba170ea` (branch HEAD) plus this folder's uncommitted files. Run as `PYTHONPATH=<VoLoAgent> .worktrees/g1-autonomous-loop/.venv/bin/python -m vlm_orchestrator.harness.g1.cli --profile trash-subtasks.sim.yaml --endpoint ipc:///tmp/g1-planner-sim-<uuid>.sock task --instruction "throw the apple away" --vlm-model Qwen/Qwen3.6-27B --vlm-base-url http://127.0.0.1:34002/v1 --vlm-no-thinking --evidence-dir runs/task-01/evidence` with the default `--stop-margin-s 5.0`. |
| Profile | `trash-subtasks.sim.yaml`: `configs/g1/trash-subtasks.example.yaml` plus one line, `limits.manipulation_deadline_s: 30.0`. The CLI and the native executor loaded the same file. sha256 `7119d327fb403092ebf29c572b711c2e05de88f8edc1ea2e1818079bfb8078e2`, which the native status reported and the runner matched. Stop budget: 30 − 5 = 25 s. |
| Native executor | `.worktrees/g1-loop-native` at `e8715311a20e` (unmodified), `python -m gear_sonic.scripts.run_vla_inference --harness-profile trash-subtasks.sim.yaml`, with the Isaac-GR00T client from `~/work/Isaac-GR00T` (`2a08eec`) |
| Deploy | `g1_deploy_onnx_ref` from the native worktree (sha256 `584026dbe91dc12a5992ad0a870827b1bfbba462d038d19dc60aa0da04da0e6a`), `--harness-planner-hold`, `--dds-domain 37`, SONIC `policy/sonic_v1_1` from `~/work/GR00T-WholeBodyControl` |
| Policy | Isaac-GR00T PolicyServer on 127.0.0.1:15558, GPU 0, serving `/mnt/data/jihun/g1_models/pnp_trash_subtasks_n17_20260828/checkpoint-20000`, embodiment `UNITREE_G1_SONIC`. `serve_policy.sh` starts it from the `/mnt/data/jihun/venvs/isaac-gr00t-2a08eec` venv through `gear_sonic/scripts/serve_pnp_bottle_offline.py` (untracked in GR00T-WholeBodyControl `52d2600`, sha256 prefix `e68b221f8df5584d`), the same wrapper as the 10-06 bottle runs. Log: `runs/policy-server.log`. |
| Simulator | `task_sim_worker.py` runs the native default scene (`scene_43dof.xml`, robot include inlined) with nothing added except the `d435_head` camera on `torso_link` (from the s10 fixture's `d435i_head.json`). The camera is rendered at 640×480, about 32 Hz, and published as `ego_view` on :11555. Grounded startup comes from the s10 fixture (band release + reset). MuJoCo runs on DDS domain 37, headless EGL, with the snap EGL variables stripped. |
| VLM | `Qwen/Qwen3.6-27B` on the H100 through the existing tunnel `http://127.0.0.1:34002/v1`, with thinking off. It was queried only, used for the plan and for every completion check. The brief's :8301 was not used, by user decision; that server is down. |

Runs were made on 2026-11-10, 15:34–15:42 KST (probe 15:34:57, task 15:36:09–15:37:36, walk 15:40:15–15:41:37), on GPU 0. Each run brought up its own simulator, deploy and native process. The policy server stayed up across the three runs.

## Step 3: resuming on the real native code (`runs/probe-01`)

These were raw RPCs through `G1Client`, with a heartbeat thread (`run_task_sim.py --mode probe`, `probe.json`):

| RPC | Phase after | Notes |
|---|---|---|
| `claim_control` (from IDLE) | — | accepted |
| `start_manipulation approach_brown_table` | MANIPULATING | epoch 2 |
| `pause_manipulation` (after 4 s) | PAUSED | epoch 3. Fresh confirmed hold 0.14 s later. |
| `release_control` | PAUSED | owner null, hold confirmed |
| `claim_control` **from PAUSED** | — | accepted |
| `start_manipulation pick_apple` **from that PAUSED hold** | MANIPULATING | new execution, epoch 4 |
| `pause_manipulation`, `release_control` | PAUSED | hold confirmed |

The native code accepts both. No NOT_READY retries were needed.

## Step 4: the run (`runs/task-01`)

Operator input: the driver waited for each prompt line, then 3.0 s, then wrote the next answer. Answers sent, in order:
`""` (Enter: start), `""` (Enter: retry), `d`, `d`, `d`, `d`. That is the same as the pipe
`printf '\n\nd\nd\nd\nd\n'` with a 3 s pause before each line. Two more scripted `d` answers were not needed.

`task-stdout.log`:

```
0. approach_brown_table  approach brown table
1. pick_apple  pick the apple
2. turn_left_approach_trash_bin  turn left and approach the trash bin
3. put_in_trash_bin  put it in to the trash bin
Enter to start, q to end
approach_brown_table stopped: The target object (brown table) is not visible in the current scene, ... (resumable)
Enter to retry, d to mark done, q to end                                    <- Enter (retry)
approach_brown_table stopped: The target object (brown table) is not visible ... (resumable)
Enter to retry, d to mark done, q to end                                    <- d
pick_apple stopped: The apple is not visible in the scene, ... (resumable)  <- d
turn_left_approach_trash_bin stopped: Planner stop budget reached (resumable) <- d
put_in_trash_bin stopped: The robot's grippers are empty and no trash bin is visible ... (resumable) <- d
{"outcome": "completed", "reason": "put_in_trash_bin marked done by operator", "operator_marked": [0, 1, 2, 3], ...}
```

Stop causes:
- Four stops were monitor `failure`. The VLM saw an empty floor and judged the skill impossible, about 1.0–1.4 s after the frame.
- One stop was the planner stop budget. During `turn_left_approach_trash_bin` the VLM answered `in_progress` 15 times.

VLM latency per completion check was 1.0–1.7 s.

## Pass list (Step 6): `check_run.py runs/task-01` → `runs/task-01/checks.json`

| Item | Result | Evidence |
|---|---|---|
| Plan printed; nothing moved before Enter | **pass** | All 4 plan lines came before `Enter to start` (`driver-events.jsonl` console_line). Enter came 3.0 s after the prompt, and the first RPC (`claim_control`) 5 ms after Enter. Pelvis moved 2.4 mm during the wait (standing sway). One right-hand joint moved 0.37 rad in the first 0.6 s of the wait: the deploy's own post-startup hand ramp finishing (it began before the prompt, `ground-truth.jsonl`), with no harness RPC. The native phase was IDLE (`result.json` status_before). |
| All four skills started in order | **pass** | `skill_start` across the 5 sessions: approach_brown_table, approach_brown_table (the retry), pick_apple, turn_left_approach_trash_bin, put_in_trash_bin. This matches `plan.json`. |
| At least one Enter retry | **pass** | `task.jsonl` answers: start, retry, done, done, done, done. Session 2 restarted approach_brown_table. |
| Every stop: `pause_manipulation`, then a confirmed PAUSED hold with the hands not reset, and the next session starts from that execution | **pass** | See the table below. All 5 sessions sent `pause_manipulation` and logged `status` PAUSED with `hold_confirmed` true 0.08–0.16 s later. `resume_check` problem was null each time, and the task's `recheck` was ok each time (5/5 used). Each next session's first status was PAUSED, hold confirmed, with the previous execution_id and epoch; its `start_manipulation` started from it. |
| No `cancel` / `INTERRUPTED` on the resumable stops | **pass** | No `cancel` request, and no INTERRUPTED or FAULT status, in any session's `events.jsonl`. No falls: `automatic_resets` 0, pelvis height ≥ 0.778 m. |
| Walking table | recorded | See below. |

Per-stop detail. Hand joints are measured Dex3 positions from `ground-truth.jsonl`, as the largest change over 14 joints. The first column runs from 50 ms before the pause to 0.5 s after the hold; the second from 0.5 s after the hold to the next start.

| Session | Skill | Stop | Hold confirmed | Next session's first status | Hand change pause→hold | Hand change hold→next start |
|---|---|---|---|---|---|---|
| e9141428 | approach_brown_table | failure | yes | PAUSED, exec 0c3e890e, epoch 3 | 0.200 rad (see note) | 0.020 rad |
| 9e18f08e | approach_brown_table | failure | yes | PAUSED, exec b935705c, epoch 5 | 0.002 | 0.003 |
| beb39033 | pick_apple | failure | yes | PAUSED, exec 259d3c9b, epoch 7 | 0.001 | 0.003 |
| 964337d1 | turn_left_approach_trash_bin | stop budget (25 s) | yes | PAUSED, exec c0282827, epoch 9 | 0.043 | 0.016 |
| fcaac442 | put_in_trash_bin | failure | yes | (last; the task completed on `d`) | 0.013 | — |

**Hands not reset.** During `turn_left_approach_trash_bin` the policy closed the right hand to about `[0.01, -0.70, -0.70, 1.00, 1.50, 1.00, 1.49]` rad. It stayed there through that stop, the next session and the last stop (`right_hand_q_before_pause` / `right_hand_q_at_hold` in `checks.json`). A standing reset with `open_hands` would have opened it.

Note on the first stop: at the pause, 1.7 s into the first skill, the right hand was still moving from the deploy's startup posture toward the policy's open-hand target. In the hold it kept converging to that last commanded target (one joint 0.365 → 0.165 rad, toward its target of about 0). It was not reset.

## Walking (Step 5): `walk_measure.py`

Each span runs from the native `started_at` to the confirmed PAUSED hold. Pelvis ground truth is sampled at 20 Hz. "Turned" is the yaw summed in each direction: + is left (counter-clockwise from above), − is right.

`runs/task-01/walk.json` (the chain run):

| Skill | Duration | Path | Net displacement | Net yaw | Turned left / right |
|---|---|---|---|---|---|
| approach_brown_table (1st) | 1.69 s | 0.036 m | 0.008 m | +1.8° | +2.5° / −0.7° |
| approach_brown_table (retry) | 1.67 s | 0.022 m | 0.004 m | +1.4° | +1.8° / −0.5° |
| turn_left_approach_trash_bin | 25.17 s | 2.883 m | 0.323 m | −149.2° | +489.0° / −638.2° |

In the chain run the VLM failed the approach skill on its first frame, so that skill walked for only 1.7 s. To see what an approach does when nothing stops it, `runs/walk-01` (`--mode walk`) ran the two walking skills back to back with raw RPCs. Each ran for the 25 s stop budget, then paused, with no VLM. The second started from the first one's PAUSED hold.

`runs/walk-01/walk.json`:

| Skill | Duration | Path | Net displacement | Net yaw | Turned left / right |
|---|---|---|---|---|---|
| approach_brown_table | 25.14 s | 1.883 m | 0.353 m | −686.2° | +8.2° / −694.4° |
| turn_left_approach_trash_bin | 25.10 s | 2.373 m | 0.245 m | −935.6° | +16.9° / −952.5° |

In this empty scene, neither walking skill walks anywhere. Both spin in place, mostly clockwise (to the right, even for "turn left"), at about 28–38°/s. The pelvis stays within about 0.35 m of where the skill started. In the chain run, turn_left spun right about 630° and then back left about 490°. The robot did not fall in any run. This is out-of-distribution behaviour (no table or bin in view). It does not predict what the skills do in the recorded scene. It does show that nothing but the stop budget or the operator stops a VLA walking skill (PR #11's "walking is unbounded"): over 25 s, the path was 1.9–2.9 m and the rotation up to 2.6 turns.

## What did not go to plan

- **The VLM fails the skills almost at once on empty frames.** It answered `failure` on the first frame for approach, pick and put. The `d` path was therefore exercised by failure stops, and the stop-budget path only once (turn_left). This is expected in an empty scene (design, Known gaps). It is why walk-01 was added for the approach measurement.
- **Brief vs. run.** The brief names the :8301 VLM. The run used the H100 Qwen3.6-27B on :34002 with `--vlm-no-thinking`, as decided by the user (:8301 is down and serves images only).
- **Shutdown noise.** `mujoco.log` ends with `EGLError EGL_NOT_INITIALIZED` tracebacks from the renderer's `__del__` at exit. They come after the run and are harmless.
- **Port check.** The first task attempt refused to start because the probe's sockets were still in TIME_WAIT. The launcher's free-port check now sets SO_REUSEADDR, as ZMQ does. No run was lost.

## Files

- `trash-subtasks.sim.yaml`: the simulation profile, which both processes load.
- `serve_policy.sh`: the PolicyServer launch on :15558 / GPU 0.
- `run_task_sim.py`: stack bring-up and the three modes: `probe` (Step 3), `task` (Step 4, with the scripted operator) and `walk` (walking only).
- `task_sim_worker.py`: MuJoCo with the default scene, the head camera and the ground-truth log.
- `walk_measure.py`: the walking table (Step 5). `check_run.py`: the pass list (Step 6).
- `runs/<run>/`:
  - `result.json` (stack versions, statuses, owned process exit codes);
  - `driver-events.jsonl` (launches, console lines and answers, probe RPCs);
  - `ground-truth.jsonl` (20 Hz sim state);
  - the `mujoco`, `sonic` and `native` logs, `scene.xml` and `simulator-*.json`.
- `runs/task-01/` also has:
  - `task-stdout.log`, `checks.json` and `walk.json`;
  - `evidence/task-c16ddf63…/` with `plan.json`, `task.jsonl`, `task.json`, and the 5 session directories (`events.jsonl`, `result.json`, and every monitor frame JPEG; 20 in total);
  - `runs/probe-01/probe.json` and `runs/walk-01/probe.json` (the RPC steps); `runs/walk-01/walk.json`.
- Nothing was pruned. The folder is about 9.4 MB.

## Reproduce

Off-repo dependency: `task_sim_worker.py` imports `grounded_startup` and `scene_fixture` from `/home/jihun/work/.enpire-runtime/g1-bottle-sim-20261006`.

```
# from the VoLoAgent root; GPU 0 needs about 8 GB free (policy 5.7 GB, SONIC and renderer about 2 GB)
docs/artifacts/g1_instruction_planner_sim_20261109/serve_policy.sh /tmp/policy-server.log &   # wait for "ready and listening"
for mode in probe task walk; do
  PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python \
    docs/artifacts/g1_instruction_planner_sim_20261109/run_task_sim.py --mode $mode --output OUT-$mode
done
python3 docs/artifacts/g1_instruction_planner_sim_20261109/check_run.py OUT-task
python3 docs/artifacts/g1_instruction_planner_sim_20261109/walk_measure.py OUT-task   # or OUT-walk
```

Stop the server afterwards (SIGINT to its process). All processes from these runs were stopped. Afterwards :15558 and :11555–11580 were free, and GPU 0 had no compute process (2124 MiB, the display baseline).
