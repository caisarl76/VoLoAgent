# G1 instruction planner — design (2026-11-09)

Section 2 of the VoLo-on-G1 integration. It builds on the trash subtask skills
from PR #11 (`configs/g1/trash-subtasks.example.yaml`).

## Intent

The operator types a plain instruction like "throw the apple away". The robot
should then run the matching sequence of trained skills, while the operator
stays in charge: the operator checks the plan before anything moves, and steps
in whenever a skill fails.

This is the first step toward a high-level manager that decides what the
robot does next. Here the instruction always names the object. Once this works
on the robot, the next step is instructions like "clean up the table", where
the VLM looks at the camera to choose the object (a perception module for the
high-level manager). That step is a separate project, but this one should not
make it harder: the planner is a VLM call, so the camera image can be added to
it later.

## Goals

1. **Plan.** Turn an instruction that names one of the five trained objects
   into a four-skill plan, using a VLM:

   `approach_brown_table` → `pick_<object>` → `turn_left_approach_trash_bin` → `put_in_trash_bin`

   Example: "throw the apple away" uses `pick_apple`.
2. **Refuse unknown objects (expected VLM behaviour, not a guarantee).** The
   VLM is asked to refuse an instruction naming an object with no pick skill
   (e.g. "throw the banana away"), and a refusal sends nothing to the robot.
   The code cannot detect the VLM mapping "banana" to `pick_apple`: the
   operator's check of the printed plan before Enter is the guard against a
   wrong accepted plan. The real-VLM trial measures how well the VLM refuses;
   it does not guarantee it.
3. **Confirm before moving.** Print the plan and wait for the operator to press
   Enter before the robot moves.
4. **Stop on failure.** When a skill fails, the robot stops and holds, and the
   run waits for the operator. The operator then chooses one of:
   - **Enter**: run the failed skill again, then continue with the rest of the plan.
   - **`d`**: the operator marks the failed skill as done, and the run continues
     with the next skill.
   - **End the run.**
5. **Prove it without the robot.**
   - The planner, against the real VLM.
   - The whole operator flow, against a stand-in (fake) executor in tests.
   - The whole chain, in simulation.

## Non-goals

- Choosing the object from the camera ("clean up the table"). That is the next
  project.
- Automatic retries, or having the VLM choose a different skill after a
  failure. Recovery is section 4.
- Better failure detection. That is section 3. Here, "failed" means whatever
  the harness already stops on: the 120 s manipulation deadline, a VLM
  `failure` or `unavailable` verdict, a heartbeat loss, an executor restart, and
  so on.
- Interacting with objects in simulation. The simulation does not need a
  table, objects or a bin.
- Turning right. The bin is always on the left for this test.
  `turn_right_approach_trash_bin` stays registered but is never planned.

## Anti-goals

Any of these makes the work a failure, even if the code runs:

- The robot moves before the operator has pressed Enter on a printed plan.
- A plan reaches the harness with a skill that is skipped, reordered or
  unknown.
- A wrong object reaches the robot unseen. The printed plan names the object
  before Enter, so the operator can catch a wrong pick skill.
- A skill the operator never confirmed (Enter or `d`) is treated as done after
  a stop.
- Changes to the shared skill-registry format, or to the native executor.

## What exists today

- **`execute --plan-file`** in `vlm_orchestrator/harness/g1/cli.py`:
  - reads `{"version": 1, "skills": [{"skill_id", "params"}]}`;
  - validates each call with `validate_skill_call`;
  - runs the plan with `HarnessRunner.run_sequence`.
- **One run is one session.** `_run_session` (`runner.py`) handles the whole run:
  - claims the lease and runs the skills;
  - on any `MissionInterrupted`, cancels and leaves a planner hold
    (`_cancel_and_release`);
  - releases the lease and returns `MissionResult` (completed, interrupted or
    fault).

  There is no retry and no resume today.
- **Skill completion.** `_manipulate` asks the VLM completion monitor whether a
  skill is done:
  - `complete`: the skill pauses into a confirmed hold (`completion_action: hold`)
    or resets standing.
  - `failure` or `unavailable`: interrupts the run.
  - The 120 s deadline also interrupts.
- **Hold between skills.** A `hold` skill leaves `_held_execution` set, so the
  next `start_manipulation` starts from that hold with the hands kept.
- **Operator console.** `OperatorConsole` (`loop.py`) is the Enter-only console
  used by the handover loop. On purpose, it never reads what was typed.
- **VLM call.** `_vlm_call(args, profile)` builds an OpenAI-compatible call. The
  local VLM server on :8301 currently serves Qwen3-VL-4B.

  Note (2026-11-10): the :8301 server (qwen3-vl-4b) rejects text-only requests, so the planner eval and the simulation used the H100 Qwen3.6-27B (tunnel :34002) with `--vlm-no-thinking`, per the user; see `docs/artifacts/g1_instruction_planner_20261109/README.md`.

## What was decided, and by whom

| Decision | Source |
|---|---|
| First instruction is "throw the apple away"; plan is the four skills above | user |
| Bin always on the left for the test | user |
| Named-object instructions first; camera-chosen object ("clean up the table") afterwards | user |
| Print the plan; operator presses Enter to start | user |
| On a skill failure, stop and wait for the operator | user |
| After the stop, Enter resumes at the failed skill (it does not restart the plan) | user |
| Operator can mark a stopped skill done (`d`) and continue with the next one; this is also how the simulation moves past skills | user |
| Simulation first, before the robot; no object interaction in simulation | user |
| A skill that fails while running leaves the controller `PAUSED` (via `pause_manipulation`) instead of `INTERRUPTED` (via `cancel`), so Enter and `d` can start a new session without the controller keyboard | user (confirmed 2026-11-09, after the builder check found `INTERRUPTED` refuses `claim_control`) |
| The code does not match the instruction's words against the pick skill (that would refuse synonyms like "mug"); the operator's check of the printed plan is the guard | my call |
| Resume is offered only for listed causes plus a verified session/execution/hold state, else end-only; a planner stop budget runs ahead of the native deadline; resumed sessions seed `_held_execution` for the bounded busy retry; the stopped skill is tracked by plan index | my call (from the 2026-11-09 design review) |
| In simulation, the hold between skills is the confirmed `PAUSED` hold after each stop and `d`; the monitor-`complete` hold path is covered by fake-executor tests | my call |
| The planner is a text-only call to the existing VLM endpoint (:8301 today), through `_vlm_call` | my call |
| The VLM returns the whole plan in the existing plan JSON format; code accepts it only if it is exactly the fixed four-skill shape, with a pick skill from the profile | my call |
| The bin side is fixed to left in the planner's template, not made a setting | my call (YAGNI; add a setting when the bin moves) |
| A new CLI subcommand, rather than new flags on `execute` | my call |
| The accepted plan is written to the evidence directory as a plan file that `execute --plan-file` can rerun | my call |

## Behaviour

### Planning

1. The VLM gets:
   - the instruction;
   - the registered skill ids and their prompts;
   - the required shape of the plan.

   It returns plan JSON, or a refusal.
2. The code accepts the plan only if all of these hold:
   - it parses as the existing plan schema;
   - it has exactly four skills: `approach_brown_table`, then one `pick_*` skill
     registered in the profile, then `turn_left_approach_trash_bin`, then
     `put_in_trash_bin`;
   - every `params` is empty.

   Anything else is a refusal. That includes an unreachable VLM, malformed
   JSON, a different shape, `turn_right_…`, and a skill that isn't registered.
   A refusal exits non-zero before any RPC that moves the robot, and the
   operator sees the reason.
3. The planner prints the accepted plan: skill ids and their prompts, in order.

### Running

- The operator presses Enter to start, or ends the run without moving.
- The skills run through the existing runner path (lease, heartbeat, monitor,
  hold between skills, evidence). Nothing in this section changes how a single
  skill runs.

### Stop and resume

Why the stop has to change: in the native controller (`harness_control.py`),
`cancel` and `pause_manipulation` both go through `interrupt()`, which stops
the policy and requests a planner hold at the measured joints with the hands
kept. They differ only in the phase left behind:
- `cancel` leaves `INTERRUPTED`. `claim_control` refuses that phase, and only
  the controller keyboard's `i` clears it. In standing mode, `i` also
  straightens the robot and opens the hands, so a held object would drop.
- `pause_manipulation` leaves `PAUSED`, which `claim_control` and
  `start_manipulation` accept, once the hold is confirmed.

**The planner's stop budget comes before the native deadline.** The native
controller interrupts a skill on its own once `manipulation_deadline_s` has
passed since the execution started (`harness_control.py`, the
`policy_or_task_timeout` check), and that leaves `INTERRUPTED`. The runner
uses the same deadline today, so the two race, on the robot as well as in
simulation. The planner run therefore stops a skill at its own budget:
`manipulation_deadline_s` minus a margin. The margin must cover:
- one status poll;
- the `pause_manipulation` RPC (`rpc_timeout_s`);
- the controller's next tick.

The builder picks the margin, with a floor of a few seconds. The native
deadline is then only a backstop. A stop the native controller makes on its
own (`policy_or_task_timeout`, including a policy stall past
`policy_deadline_s`) is end-only.

**When a skill stops the run, resume is offered only if two things hold.**

1. **The cause is on the explicit list of resumable causes:**
   - the planner's stop budget was reached;
   - the completion monitor returned `failure`;
   - the completion monitor returned `unavailable` because of the VLM itself:
     the call failed or timed out within the decision limit, or its reply
     couldn't be parsed.

   `unavailable` is not resumable when the cause is the input or identity.
   Today `G1CompletionMonitor._check` returns `unavailable` for:
   - a frame that is stale, repeated, past `camera_max_age_s`, or from another
     execution (`stale_or_repeated_frame_or_execution`);
   - an image that can't be decoded;
   - a decision past `decision_expiry_s`.

   Some of these share a reason string with VLM failures today
   (`invalid_image_or_response`, `vlm_error_or_expired_decision`). The monitor
   must report distinct reasons, so the planner can resume on VLM-side causes
   only. The outcomes don't change, only the reason strings. Check that nothing
   matches on the old strings (the handover monitors, tests, evidence readers).
   Relabelling the existing strings is not enough.
   `VLMFailureHandler.step` (`failure_handlers/vlm.py`) catches the exceptions
   from the VLM call and returns `None`, so the monitor never sees the cause.
   The monitor must record the cause itself. One way: its own `_bounded_call`,
   which the handler calls, stores the exception before re-raising it.

   An exception raised by the monitor is end-only.

   Every other cause is end-only, even when the controller still reports
   `MANIPULATING`. That includes:
   - heartbeat failure or lease loss;
   - an executor restart or an ownership change;
   - "Manipulation state changed" and stale decisions;
   - camera expiry;
   - `FAULT` or `INTERRUPTED`;
   - a stop during `reset_standing` or a walk;
   - Ctrl-C.

   A heartbeat error is raised by `_check` before it looks at the phase, so the
   phase alone cannot tell these apart.
2. **The current state is verified** right before `pause_manipulation`:
   - the lease is still this session's (no heartbeat error queued);
   - the status shows this session as owner;
   - the status shows the same `runtime_id`, `execution_id` and `inference_epoch`
     as the running skill;
   - the phase is `MANIPULATING`.

   After `pause_manipulation`, the acknowledgement must show:
   - `PAUSED`;
   - the same execution, with a higher epoch;
   - a fresh confirmed hold (`_wait_paused_hold`).

   Only then is control released, and the stop recorded as resumable, together
   with the paused `Execution`.

If any check fails, or anything is uncertain, the stop falls back to today's
`cancel` path and is end-only. The console then offers only "end the run", and
says why.

This applies only to the planner subcommand. `execute`, `run`, `autopilot` and
`loop` keep `cancel`.

When a skill stops the run:

1. The console prints which skill stopped (from the plan index the planner set
   before starting it), the cause, and whether it can be resumed.
2. For a resumable stop, the controller is left `PAUSED`, holding with the
   hands kept.
3. The operator fixes the scene, then chooses (Enter and `d` only for a
   resumable stop):
   - **Enter**: run the plan again, starting at the skill that stopped.
   - **`d`**: run the plan again, starting at the skill after it. If the
     stopped skill was the last one, the run is complete. The robot is left in
     the paused hold, and no standing reset is sent.
   - **End**: finish the run. The result says which skills were done, which
     skill stopped, and that the operator ended the run.
4. **Recheck after the operator chooses.** The state may have changed while the
   prompt was open. So after Enter or `d`, and before acting on it (including
   `d` on the last skill, which starts no new session), the planner reads
   `get_status` and compares it with the stop record. All of these must still
   match:
   - the same `runtime_id`, `execution_id` and `inference_epoch`;
   - phase `PAUSED`;
   - a fresh confirmed hold (`_fresh_hold`);
   - no owner.

   Any mismatch makes the stop end-only. The console says what changed, and the
   run ends without being reported complete.

Every stop, every operator choice, and the final result go in the evidence
directory. A skill marked done with `d` must be recorded as operator-marked,
never as monitor-confirmed.

Ctrl-C keeps working as it does today.

### Operator console

`OperatorConsole` is Enter-only by design, so the planner needs a console that
reads the typed line (empty, `d`, or a command to end the run). The builder
decides whether to extend it or write a small separate one. The handover
loop's behaviour must not change.

## Constraints

- **Native executor stays as it is.** Same RPCs, same registry format, same
  profile YAML. The native side loads the same profile through
  `harness_profile.py`, so the profile file must not gain new keys.
- **Reuse the existing pieces:**
  - plan schema and validation: `execute`, `validate_skill_call`;
  - running the skills: `HarnessRunner.run_sequence`;
  - the VLM call: `_vlm_call`.
- **Resuming starts a new session.** Each resume after a stop is a new
  `run_sequence` call, so a new lease and a new evidence subdirectory. One
  top-level record ties the sessions of one instruction together.
- **Resuming relies on the `PAUSED` stop.** A resumed session calls
  `start_manipulation` from the `PAUSED` phase the stop left. The native code
  allows this:
  - `claim_control` accepts `IDLE`, `COMPLETED`, `PAUSED` and `LOOP_FROZEN`;
  - `start_manipulation` accepts `PAUSED` with a confirmed hold and an active
    planner;
  - `release_control` (`_retire_owner`) drops only the owner, so the execution
    and epoch survive into the next session.

  Check this against the native worktree the simulation runs. If the native
  side behaves otherwise, stop and bring it back. Do not change the native side
  inside this work.
- **A resumed session retries a busy start, within a bound.** `start_manipulation`
  is refused with `NOT_READY` while inference is still busy, and a confirmed
  hold does not mean an in-flight inference has finished. The runner's bounded
  `NOT_READY` retry in `_start_manipulation` runs only when `_held_execution`
  is set.

  So a resumed session seeds `_held_execution` with the paused `Execution`
  recorded at the stop. It then gets the same retry and the same checks on
  every attempt, within `policy_deadline_s`:
  - `_check_paused`: the same execution and epoch, `PAUSED`;
  - `_fresh_hold`.

  A resumed session whose status doesn't match the recorded execution is
  end-only.
- **Track the active skill by plan index.** The planner records the plan index
  before each attempt. It does not count `skill_start` events, because
  `_manipulate` logs that event only after `start_manipulation` and
  `monitor.begin`. A failure between those steps would otherwise be blamed on
  the previous skill.
- **The fake executor must refuse what the real one refuses.** The fake
  executor in `tests/test_g1_runner.py` accepts `claim_control` from any phase.
  The planner's tests need a fake that:
  - refuses `claim_control` from `INTERRUPTED` and `FAULT`;
  - moves to `PAUSED` on `pause_manipulation`;
  - can refuse `start_manipulation` with `NOT_READY` while "inference busy";
  - can interrupt on its own at the native deadline.

  Otherwise the resume tests pass while the robot refuses.
- **Tests run without the robot and without the VLM.** Use the existing
  fake-executor style in `tests/test_g1_runner.py` and `tests/test_g1_harness_e2e.py`.
- **Run the tests with**
  `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest`.
  VoLoAgent's root has no `.venv`.

## Definition of done

Note (2026-11-10): the :8301 server (qwen3-vl-4b) rejects text-only requests, so the planner eval and the simulation used the H100 Qwen3.6-27B (tunnel :34002) with `--vlm-no-thinking`, per the user; see `docs/artifacts/g1_instruction_planner_20261109/README.md`.

1. **Planner against the real VLM.** Run the planner on the :8301 VLM with
   about ten instructions:
   - each of the five objects ("throw the apple away" and so on);
   - a few rephrasings ("put the cup in the bin", "get rid of the pill box");
   - at least two untrained objects ("throw the banana away").

   Pass conditions:
   - every instruction naming one of the five objects, and every selected
     rephrasing, must give the correct plan (a refusal there is a failure);
   - every untrained-object instruction must give a refusal.

   Record the instructions, the raw VLM replies and the outcomes under
   `docs/artifacts/`.
2. **Operator flow against a fake executor**, as tests. Each of these must be
   covered:
   - plan printed, nothing sent before Enter;
   - refusal sends nothing;
   - a full plan completes;
   - a forced failure in the second skill, then Enter, reruns that skill and
     continues;
   - a forced failure, then `d`, continues at the next skill and records it as
     operator-marked;
   - a forced failure, then end, finishes the run with the right record.
   - a stop that leaves `INTERRUPTED` (e.g. a heartbeat loss) offers only "end
     the run", and the fake refuses a new claim;
   - a heartbeat failure while the fake still reports `MANIPULATING` is
     end-only, and no `pause_manipulation` is sent;
   - the planner's stop budget pauses the skill before the fake's native
     deadline, and the stop can be resumed; when the fake's native deadline
     wins instead, the stop is end-only;
   - a resumed start refused with `NOT_READY` (busy) and then accepted
     succeeds within the bound; one that stays busy past the bound is end-only;
   - a failure after the plan index is set but before `skill_start` is logged
     names the right skill;
   - the controller changes while the prompt is open (a restart, a fault, a
     new execution, or an epoch change), then Enter, and separately `d` on the
     last skill: both are end-only, and neither is reported complete;
   - the monitor returns `unavailable` for a frame older than
     `camera_max_age_s`, but within `decision_expiry_s`: end-only. A VLM call
     error and a parse failure: resumable.
3. **Simulation run.** Run "throw the apple away" in the SONIC MuJoCo
   simulation with these parts:
   - the native executor;
   - the trash checkpoint, served by Isaac-GR00T's PolicyServer;
   - the rendered head camera;
   - the real VLM for both planning and completion.

   No props are needed. The run must show:
   - the plan confirmation;
   - all four skills started in order, moved past with `d`;
   - at least one Enter retry;
   - a confirmed `PAUSED` hold after each stop, with the next skill starting
     from it (hold confirmed in the events, hands not reset).

   Also measure, from the simulator's state, how far and for how long the
   `approach_brown_table` and `turn_left_approach_trash_bin` skills walk. Record
   it, because VLA walking is unbounded by the harness (see the PR #11 README).
   Earlier simulation runs show how to put the stack together:
   - `docs/artifacts/g1_handover_20261021_s10_loop_sim/`
   - `docs/artifacts/g1_handover_20261026_autonomous_loop_sim/`
   - the 2026-10-02 bottle trials

   Results go under `docs/artifacts/`.
4. The robot run stays on the hardware list. It is not part of this work.

## Left to the builder

- The subcommand's name and flags, and the planner's prompt wording.
- How the VLM's reply is parsed. It must be strict: no guessing at a half-valid
  plan.
- The console's command for ending the run.
- A shorter `manipulation_deadline_s` for the simulation run, so each stopped
  skill doesn't take 120 s. Set it through a simulation-only copy of the
  profile, and have the native executor load the same copy, or the registry
  checksums won't match. The planner's stop budget follows from it, minus the
  margin.
- The exact stop-budget margin, within the constraints above.
- How the simulation stack is launched, following the earlier simulation
  artifacts.

## Known gaps

- **Drop while carrying.** If the apple drops during
  `turn_left_approach_trash_bin`, resuming would walk an empty hand to the bin.
  For now the operator ends the run. A "go back to pick" option belongs to
  recovery (section 4).
- **Walking is bounded by time only (2026-12-11).** A skill's optional
  `max_duration_s` caps each attempt: the runner pauses the skill (`PAUSED`,
  resumable) when it runs out, even while a VLM reply is pending. Each Enter
  retry restarts it, so it bounds an attempt, not the total walk, and nothing
  bounds distance. The robot profile's 15 s for the three walking skills is a
  candidate. Fix it per skill at the test site, from the free space and the
  measured delay between the pause and the robot standing still; see
  `docs/instructions/g1-trash-task-first-robot-run.md`. The simulation uses
  30 / 20 / 35 s (approach, turn left, turn right).
- **VLM timeout must pause.** `task` refuses a profile where
  `monitor_deadline_s + camera_max_age_s >= decision_expiry_s`. With those
  values a VLM timeout ends as a stale decision, which cancels (`INTERRUPTED`,
  and clearing it opens the hands). The trash profile uses 6 s against 10 s.
- **The VLM on simulated frames.** The completion monitor reading simulated
  frames will mostly not say `complete`, because nothing is there. That is
  expected, and it is why `d` exists in simulation.
