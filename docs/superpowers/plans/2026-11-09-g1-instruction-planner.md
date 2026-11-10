# G1 Instruction Planner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The operator types "throw the apple away". A VLM turns it into the four trash skills. The operator confirms with Enter. The harness runs the skills; when a skill fails, it stops in a resumable pause, and the operator can retry (Enter), mark it done (`d`), or end.

**Architecture:** There are four new pieces:
- `planner.py` (instruction → validated plan);
- `task.py` (operator flow: plan, confirm, sessions, stop and resume);
- an opt-in pause-on-stop mode in `HarnessRunner`;
- monitor reasons that keep VLM-side failures apart from input-side ones.

Each resume is a new `run_sequence` session that starts from the recorded paused execution. The native executor is not changed.

**Tech Stack:** Python 3, pytest, OpenAI-compatible VLM client (`_vlm_call`), existing G1 harness (`vlm_orchestrator/harness/g1`).

**Spec:** `docs/superpowers/specs/2026-11-09-g1-instruction-planner-design.md` (approved 2026-11-09, commit f71182f). Read it before each task. "Design §X" below refers to its sections.

## Global Constraints

- **Native executor unchanged.** No changes to GR00T-WholeBodyControl, to the RPCs, to the registry format, or to profile YAML keys.
- **Pause-on-stop is opt-in.** Only the new `task` command turns it on. `execute`, `run`, `autopilot` and `loop` keep `cancel` and keep their current behaviour; their existing tests must still pass unchanged.
- **Plan shape.** Exactly `approach_brown_table`, then one registered `pick_*` skill, then `turn_left_approach_trash_bin`, then `put_in_trash_bin`, all with `params == {}`. The plan file format is `{"version": 1, "skills": [{"skill_id", "params"}]}`.
- **Operator answers.**
  - Start prompt: empty line starts, `q` ends.
  - Resume prompt: empty line retries, `d` marks the skill done, `q` ends.
  - EOF or Ctrl-C at any prompt ends the run, never starts or resumes it.
- **Resume only if both hold** (design §Stop and resume):
  - the cause is resumable: the stop budget was reached, the monitor returned `failure`, or the monitor returned `unavailable` with a reason in `VLM_SIDE_UNAVAILABLE`;
  - the pre-pause state check passes, and so does the post-prompt check.

  Everything else is end-only.
- **Stop margin.** The default stop margin is 5.0 s before `manipulation_deadline_s`.
- **Operator-marked skills.** A skill marked done with `d` is recorded as operator-marked, never as monitor-confirmed.
- **Tests.** Run them from the VoLoAgent root with `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest`.
- **Commits.** Use `git commit -s`, and end each message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Don't push without the user's approval.
- **Servers on :8301 and :15558.** Don't stop or restart them; other sessions use them. Query only.

## Review Focus

- **stdin EOF or a closed terminal at a prompt** (e.g. a piped run): the run ends, and nothing starts or resumes. Tested in Task 5.
- **Typing something unexpected at a prompt** (`D`, `y`, ` d `): the prompt is printed again. Only exact answers count, after stripping whitespace. Tested in Task 5.
- **Ctrl-C at the start or resume prompt:** the run ends. At start, no RPC is sent. At resume, the robot is left in its paused hold, with no cancel. Tested in Task 5.
- **Blank or whitespace-only instruction:** refused without calling the VLM. Tested in Task 4.
- **Planner VLM unreachable, or returning prose:** a refusal with the cause, never a crash or a partial plan. Tested in Task 4.

---

### Task 1: Monitor reports VLM-side and input-side `unavailable` separately

**Files:**
- Modify: `vlm_orchestrator/harness/g1/monitor.py`: `G1CompletionMonitor.__init__`, `_bounded_call`, `_check`.
- Test: `tests/test_g1_monitor.py`

**Interfaces:**
- Produces: `VLM_SIDE_UNAVAILABLE: frozenset[str] = frozenset({"vlm_error", "invalid_response", "parse_failure"})` in `monitor.py`.
- Produces: `G1CompletionMonitor.call_error: Exception | None`.
- Produces: the `unavailable` reasons `stale_or_repeated_frame_or_execution` (unchanged), `invalid_image`, `monitor_error`, `invalid_response`, `vlm_error`, `expired_decision` and `parse_failure` (unchanged). Outcomes don't change. `monitor_error` is not in `VLM_SIDE_UNAVAILABLE`.

- [ ] **Step 1: Write the failing tests** in `tests/test_g1_monitor.py`. Use the existing `monitor()` and `snapshot()` helpers.

```python
from vlm_orchestrator.harness.g1.monitor import VLM_SIDE_UNAVAILABLE

@pytest.mark.parametrize("raw", [RuntimeError("API down"), "bad-json", "[]"])
def test_vlm_call_failure_is_vlm_side(raw):
    m, _ = monitor([raw])
    d = m.check(snapshot("one"))
    assert (d.outcome, d.reason) == ("unavailable", "vlm_error")
    assert d.reason in VLM_SIDE_UNAVAILABLE

def test_late_reply_is_expired_decision_not_vlm_side():
    def late(clock):
        clock[0] += 10.1
        return COMPLETE
    m, _ = monitor([late])
    d = m.check(snapshot("one"))
    assert (d.outcome, d.reason) == ("unavailable", "expired_decision")
    assert d.reason not in VLM_SIDE_UNAVAILABLE

def test_frame_past_camera_age_but_within_decision_expiry_is_input_side():
    m, clock = monitor([COMPLETE])
    clock[0] = 1.6  # 0.6 s old: > camera_max_age_s 0.5, < decision_expiry_s 10
    d = m.check(snapshot("one", 1.0))
    assert d.outcome == "unavailable" and d.reason not in VLM_SIDE_UNAVAILABLE

def test_message_build_failure_before_vlm_call_is_monitor_error(monkeypatch):
    m, _ = monitor([COMPLETE])          # stub would be consumed if called
    calls = []
    m.vlm_call_fn = lambda *a: calls.append(a) or COMPLETE
    # the handler captured the bound _image_message at construction (vlm.py:344)
    monkeypatch.setattr(m._handler, "_build_check_message", lambda *a, **k: (_ for _ in ()).throw(ValueError("encode")))
    d = m.check(snapshot("one"))
    assert (d.outcome, d.reason) == ("unavailable", "monitor_error")
    assert d.reason not in VLM_SIDE_UNAVAILABLE and calls == []

def test_undecodable_image_is_input_side():
    m, _ = monitor([COMPLETE])
    bad = replace(snapshot("one"), jpeg_rgb_b64=base64.b64encode(b"not a jpeg").decode())
    d = m.check(bad)
    assert (d.outcome, d.reason) == ("unavailable", "invalid_image")
```

- [ ] **Step 2: Run the tests and check that they fail**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest tests/test_g1_monitor.py -v`
Expected: the four new tests FAIL (`ImportError` for `VLM_SIDE_UNAVAILABLE`, or wrong reason). The existing tests PASS.

Also add these two tests. Both build `G1CompletionMonitor` directly, with `HarnessLimits(camera_max_age_s=20.0, monitor_deadline_s=..., decision_expiry_s=10.0)`, and a VLM stub that sleeps 0.5 s in real time before replying `COMPLETE`:

```python
def test_vlm_deadline_timeout_is_vlm_error():
    # monitor_deadline_s=0.2 binds; frame is fresh on the fake clock
    ...
    assert (d.outcome, d.reason) == ("unavailable", "vlm_error")

def test_decision_lifetime_timeout_is_expired_decision():
    # monitor_deadline_s=10.0; clock = received_at + 9.8, so 0.2 s of decision lifetime binds
    ...
    assert (d.outcome, d.reason) == ("unavailable", "expired_decision")
```

- [ ] **Step 3: Implement**
  - **`_bounded_call`.** Before re-raising, set `self.call_error = exc` for each of these:
    - "Previous VLM call still running";
    - a queue timeout, **but only when the VLM deadline was the binding limit**, that is, when `monitor_deadline_s <= self._call_deadline - now` at the time the wait was computed;
    - an exception raised by `vlm_call_fn`;
    - the non-JSON-object `ValueError`.

    Do **not** set it in two cases, because both mean the frame's decision expired:
    - "Image decision expired" (`remaining <= 0`);
    - a queue timeout where the decision lifetime was the binding limit.
  - **`_check`.**
    - Set `self.call_error = None` where `raw_response` is reset.
    - Decode the image (`decode_image(snapshot)`) in its own `try` **before** `self._handler.step`. A `ValueError`/`OSError`/`TypeError` from the decode gives `invalid_image`.
    - A `ValueError`/`OSError`/`TypeError` from `step` depends on whether the VLM was actually called. `step` builds the image message (`_image_message`, `encode_image_b64`) before it calls the VLM, so an error there means no call happened. Record that the call ran in `_bounded_call` (e.g. `self._call_started = True`, reset alongside `raw_response`):
      - if the VLM replied (`raw_response is not None`), the reason is `invalid_response`;
      - if no call started, it is `monitor_error`, which ends the run.
    - After `step`, expiry takes precedence. If the decision is late (`now - received_at > decision_expiry_s`), the reason is `expired_decision`. Otherwise, if `self.call_error is not None`, it is `vlm_error`. Otherwise, if `raw_response is None`, it is `expired_decision`.
    - Initialise `call_error = None` in `__init__`.
  - **Leave the subclasses alone.** `HandoverMonitor` and `RearmMonitor` override `_check`. Don't change them.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest tests/test_g1_monitor.py tests/test_g1_handover_monitor.py tests/test_g1_rearm_monitor.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add vlm_orchestrator/harness/g1/monitor.py tests/test_g1_monitor.py
git commit -s -m "feat(g1): monitor reports VLM-side and input-side unavailable reasons apart"
```

---

### Task 2: Runner pause-on-stop, stop budget and stopped index

**Files:**
- Create: `tests/g1_native_fake.py` (a fake that refuses what the native controller refuses)
- Modify: `vlm_orchestrator/harness/g1/runner.py`
- Test: `tests/test_g1_plan_runner.py`

**Interfaces:**
- Consumes: `VLM_SIDE_UNAVAILABLE` (Task 1).
- Produces, in `runner.py`:
  - `class ResumableStop(MissionInterrupted)`.
  - `MissionResult` gains two defaulted fields: `stopped_index: int | None = None` and `paused: Execution | None = None`. When `paused` is not `None`, the stop is resumable. It is set only after cleanup has released control **and** a final `get_status` passes `verify_paused`.
  - `verify_paused(status: Status, paused: Execution, limits: HarnessLimits) -> str | None`, at module level. It returns `None` if the state matches, and otherwise a short reason naming the first mismatch. It checks:
    - `runtime_id`, `execution_id` and `inference_epoch` equal `paused`'s;
    - `phase == "PAUSED"`;
    - `fresh_hold(status, limits)`;
    - `owner_session_id is None`.

    Task 5 reuses it for the post-prompt recheck.
  - `HarnessRunner.__init__(self, profile, client_factory, monitor, evidence_dir, *, pause_on_stop: bool = False, stop_margin_s: float = 5.0)`.
  - `fresh_hold(status: Status, limits: HarnessLimits) -> bool`, at module level. `HarnessRunner._fresh_hold` delegates to it.
  - `stopped_index` is the index into the `calls` passed to `run_sequence` of the skill being attempted when the run stopped. It is set before each skill starts.
- Produces, in `tests/g1_native_fake.py`:
  - `NativeFake(profile)`, with these attributes:
    - `phase`, `epoch`, `execution_id`, `runtime_id`, `owner`;
    - `telemetry_index` (+1 on each `get_status`);
    - `native_deadline_s: float | None`;
    - `busy_starts: int` (that many `start_manipulation` calls are refused with `NOT_READY`);
    - `fail_heartbeat: bool`;
    - `refuse: dict[str, str]`: method → error code, returned for that method until it is removed;
    - `on_call: Callable[[str], None] | None`: called with the method name before the fake handles it, so a test can change the state at an exact RPC;
    - `calls: list[str]`.

    `.client()` returns a `FakeClient` with `get_status`, `observe`, `request` and `close`.
  - `ScriptedMonitor(script: list[str], reason: str = "scripted", begin_error_at: int | None = None)`. Each `begin()` takes the next outcome from `script`, and `"complete"` once the list runs out. `check()` returns that outcome with `reason`. If `begin_error_at == n`, the n-th `begin()` raises `RuntimeError`.
  - `trash_profile(manipulation_deadline_s: float = 120.0) -> G1Profile`. It loads `configs/g1/trash-subtasks.example.yaml` with `limits` replaced through `dataclasses.replace`.
  - `TRASH_PLAN: list[SkillCall]`, the four skills of the apple plan.

`FakeClient.request` must follow the native rules (design §Constraints):
- **`claim_control`:** `BUSY` if owned; `NOT_READY` unless `phase in {"IDLE", "COMPLETED", "PAUSED"}`.
- **`start_manipulation`:** `NOT_READY` while `busy_starts > 0` (decrement it) or when the phase isn't one of those three. Otherwise it creates a new `execution_id` (`f"ex{n}"`), sets `epoch += 1` and `started_at = time.monotonic()`.
- **`pause_manipulation`:** only from `MANIPULATING`. `epoch += 1`, then `PAUSED`.
- **`cancel`:** goes to `INTERRUPTED`.
- **`reset_standing`:** `RESETTING`, which reads as `COMPLETED` on the next status.
- **`heartbeat`:** returns an error `Response` when `fail_heartbeat` is set.
- **`get_status`:** a `MANIPULATING` execution older than `native_deadline_s` becomes `INTERRUPTED` with reason `policy_or_task_timeout`. `planner_reference_active` and `hold_confirmed` are true unless the phase is `MANIPULATING`.
- **Errors** come back as `Response(..., error={"code", "message"})`.

- [ ] **Step 1: Write the fake, then the failing tests** in `tests/test_g1_plan_runner.py`. Each test builds `HarnessRunner(trash_profile(...), fake.client, monitor, tmp_path, pause_on_stop=True, stop_margin_s=...)` and runs `run_sequence(TRASH_PLAN)`.
  - `test_full_plan_completes_with_holds`: `outcome == "completed"`. In the non-heartbeat calls, there is a `pause_manipulation` after each of the first three `start_manipulation`s, a `reset_standing` at the end, and no `cancel`.
  - `test_failure_verdict_pauses_resumably`:
    - script `["complete", "failure"]`;
    - `result.stopped_index == 1`;
    - `result.paused.phase == "PAUSED"`;
    - the fake is `PAUSED` with `owner is None`;
    - `"cancel" not in fake.calls`.
  - `test_vlm_side_unavailable_is_resumable`: `ScriptedMonitor(["unavailable"], reason="vlm_error")`, so `result.paused is not None`.
  - `test_input_side_unavailable_is_end_only`: reason `"stale_or_repeated_frame_or_execution"` gives `result.paused is None`, `"cancel" in fake.calls`, and the fake `INTERRUPTED`.
  - `test_heartbeat_failure_while_manipulating_is_end_only`:
    - script `["in_progress"]`;
    - `threading.Timer(0.3, ...)` sets `fail_heartbeat`;
    - `result.paused is None` and `"pause_manipulation" not in fake.calls`.
  - `test_stop_budget_pauses_before_native_deadline`:
    - `trash_profile(manipulation_deadline_s=1.5)`, `fake.native_deadline_s = 1.5`, `stop_margin_s=0.7`, script `["in_progress"]`;
    - `result.paused is not None`;
    - `"stop budget" in result.reason.lower()`.
  - `test_native_deadline_winning_is_end_only`: the same, but `fake.native_deadline_s = 0.5`. This gives `result.paused is None` and the fake `INTERRUPTED`.
  - `test_monitor_exception_is_end_only`: a monitor whose `check` raises gives `result.paused is None`.
  - `test_stopped_index_names_skill_failing_before_skill_start`: `ScriptedMonitor([], begin_error_at=1)` gives `result.stopped_index == 1`.
  - `test_default_runner_still_cancels`: `pause_on_stop=False` with a `failure` script gives `"cancel" in fake.calls` and `result.paused is None`.
  - `test_release_failure_is_not_resumable`: script `["complete", "failure"]` with `fake.refuse = {"release_control": "NOT_READY"}`. This gives `result.paused is None`.
  - `test_hold_lost_during_cleanup_is_not_resumable`: `on_call` sets `hold_confirmed = False` (the status reads it) when `release_control` arrives. This gives `result.paused is None`.
  - `test_verify_paused`, parametrized. A matching status gives `None`. Each of these gives a non-`None` reason:
    - another `runtime_id`;
    - another `execution_id`;
    - another `inference_epoch`;
    - `phase` `"FAULT"`;
    - `hold_confirmed=False`;
    - `telemetry_age_s` above `feedback_max_age_s`;
    - `owner_session_id` set.

    Build the statuses with `dataclasses.replace` on a `NativeFake` status.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest tests/test_g1_plan_runner.py -v`
Expected: FAIL (`TypeError` on `pause_on_stop`, missing `stopped_index`).

- [ ] **Step 3: Implement in `runner.py`**
  - **`_execute_sequence`.** Set `self._stopped_index = i` before each call. Initialise it to `None` in `_run_session`, and put it in `MissionResult` when the outcome isn't `completed`.
  - **`_manipulate`, deadline.** The deadline is `execution.started_at + manipulation_deadline_s - (stop_margin_s if pause_on_stop else 0)`. When it expires, raise `ResumableStop("Planner stop budget reached")` if `pause_on_stop`, and otherwise keep `MissionInterrupted("Manipulation deadline exceeded")`.
  - **`_manipulate`, verdicts.** Raise `ResumableStop` for `outcome == "failure"`, and for `outcome == "unavailable" and decision.reason in VLM_SIDE_UNAVAILABLE`. Every other `unavailable`, and a monitor exception, stays `MissionInterrupted`.
  - **`_pause_for_resume(self) -> Execution | None`.** It makes the design's pre-pause checks in this order:
    1. `self._heartbeat_error.empty()`;
    2. `get_status`, which must show the lease's `runtime_id`, `owner_session_id == self._session_id`, `self._execution`'s `execution_id` and `inference_epoch`, and `phase == "MANIPULATING"`;
    3. `pause_manipulation`, checked exactly as in `_manipulate`'s complete path;
    4. `_wait_paused_hold(paused, status.telemetry_index)`;
    5. the heartbeat-error check again.

    On success, set `self._held_execution = paused` and return `paused`. Any failed check or exception logs `pause_for_resume_failed` and returns `None`.
  - **`_run_session`.** In the `except` branch, when `self.pause_on_stop and isinstance(exc, ResumableStop)`, call `_pause_for_resume()` before `finally`. Then `_cancel_and_release` sees the held execution and only releases.

    In `finally`, after `_cancel_and_release` and before `self._client.close()`, read `get_status()`. Set `MissionResult.paused` to the paused execution only if `verify_paused(status, paused, limits) is None`. Any exception there means `paused = None`. Log the result as `resume_check`. `_cancel_and_release` swallows a release failure and can cancel a lost hold, so this final read is what proves the stop can be resumed.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest tests/test_g1_plan_runner.py tests/test_g1_runner.py tests/test_g1_harness_e2e.py tests/test_g1_handover_autopilot.py tests/test_g1_loop.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add vlm_orchestrator/harness/g1/runner.py tests/g1_native_fake.py tests/test_g1_plan_runner.py
git commit -s -m "feat(g1): runner can stop a skill in a verified, resumable pause"
```

---

### Task 3: Resume from a recorded pause

**Files:**
- Modify: `vlm_orchestrator/harness/g1/runner.py`
- Test: `tests/test_g1_plan_runner.py`

**Interfaces:**
- Consumes: `NativeFake`, `ScriptedMonitor`, `trash_profile`, `TRASH_PLAN`, `MissionResult.paused` and `verify_paused` (Task 2).
- Produces:
  - `HarnessRunner.run_sequence(self, calls, resume_from: Execution | None = None) -> MissionResult`, and `_run_session(self, calls, execute, resume_from=None)`.

- [ ] **Step 1: Write the failing tests**
  - `test_resume_reruns_failed_skill`:
    1. The first run, with script `["complete", "failure"]`, gives `paused`.
    2. A new runner with a `complete` monitor runs `run_sequence(TRASH_PLAN[1:], resume_from=paused)`.
    3. The outcome is `"completed"`, and the fake accepted the claim from `PAUSED`.
  - `test_resume_retries_busy_start_within_bound`: after a resumable stop, `fake.busy_starts = 3`. The resume completes.
  - `test_resume_busy_past_bound_is_end_only`: `fake.busy_starts = 10**6`. The resume `outcome != "completed"`, and its `paused is None`.
  - `test_resume_with_changed_execution_is_end_only`: after the stop, `fake.epoch += 1`. The resume is not completed.
- [ ] **Step 2: Run the tests and check that they fail.** Same command as Task 2, restricted to these test names. Expected: FAIL (`TypeError` on `resume_from`).

- [ ] **Step 3: Implement**
  - **`_run_session`.** After a successful `claim_control`, set `self._held_execution = resume_from`. `_start_manipulation`'s existing bounded `NOT_READY` retry and its `_check_paused` / `_fresh_hold` checks then apply.

- [ ] **Step 4: Run the tests and check that they pass.** Use the full Task 2 command. Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add vlm_orchestrator/harness/g1/runner.py tests/test_g1_plan_runner.py
git commit -s -m "feat(g1): runner resumes a plan from a recorded paused execution"
```

---

### Task 4: Planner (instruction → validated plan)

**Files:**
- Create: `vlm_orchestrator/harness/g1/planner.py`
- Test: `tests/test_g1_planner.py`

**Interfaces:**
- Produces:
  - `class PlanRefused(Exception)`, with `__init__(self, reason: str, kind: Literal["model", "transport", "parse", "shape", "blank"])`. `str(exc)` is the reason shown to the operator. `exc.kind` says where the refusal came from: the VLM's own `{"refuse": ...}` reply, the call failing, a reply that isn't one JSON object, a plan with the wrong shape, or a blank instruction.
  - `parse_plan_reply(text: str) -> object`. It parses the **whole** reply, after stripping whitespace, with `json.loads`. As the one exception, it accepts a reply that is exactly one complete Markdown fence (```` ```json ```` or ```` ``` ````, then the JSON, then ```` ``` ````) with nothing before or after it. Any other text raises `PlanRefused(kind="parse")`. Do not use `vlm.api.parse_json`: it pulls JSON out of surrounding prose.
  - `PLANNER_SYSTEM: str`, the system prompt. Its wording is the builder's choice. It must list every registered skill id with its prompt, require the reply `{"version": 1, "skills": [...]}`, and ask for `{"refuse": "<reason>"}` when the named object has no pick skill.
  - `plan_instruction(instruction: str, profile: G1Profile, vlm_call: Callable[[str, str], str]) -> list[SkillCall]`. The user content is the instruction text only, with no image.
  - `accept_plan(data: object, profile: G1Profile) -> list[SkillCall]`. It validates the shape and raises `PlanRefused` otherwise.
  - `plan_file(calls: list[SkillCall]) -> dict`. It gives the `execute --plan-file` JSON.

- [ ] **Step 1: Write the failing tests.** Use `configs/g1/trash-subtasks.example.yaml` and a stub `vlm_call` that records `(system, content)` and returns a canned reply.
  - `test_apple_instruction_gives_four_skill_plan`: the reply is the apple plan JSON, and the result's ids are `["approach_brown_table", "pick_apple", "turn_left_approach_trash_bin", "put_in_trash_bin"]`.
  - `test_fenced_json_reply_is_accepted`: the same plan wrapped in a ```` ```json ```` fence is accepted.
  - `test_refuse_reply_raises_with_reason`: `{"refuse": "no banana skill"}` raises `PlanRefused` matching `"no banana skill"`, with `kind == "model"`.
  - `test_prose_around_valid_plan_is_refused`, parametrized: the reply is either `"I cannot safely do this. " + APPLE_JSON` or `APPLE_JSON + " Hope this helps."`. Each raises `PlanRefused` with `kind == "parse"`.
  - `test_rejects_wrong_shapes`, parametrized. Each of these raises `PlanRefused`:
    - `turn_right_approach_trash_bin` in place of the left turn;
    - three skills;
    - five skills;
    - pick and approach swapped;
    - `pick_banana`;
    - `params == {"x": 1}`;
    - an extra top-level key;
    - `version: 2`;
    - prose with no JSON;
    - a JSON list.
  - `test_vlm_exception_is_refusal`: the stub raises `OSError("connection refused")`, so `PlanRefused` is raised with `kind == "transport"`, and its message contains `"connection refused"`.
  - `test_blank_instruction_refused_without_vlm_call`: `"   "` raises `PlanRefused` with `kind == "blank"`, and the stub was never called.
  - In `test_rejects_wrong_shapes`, the prose and JSON-list cases give `kind == "parse"`; all the others give `kind == "shape"`.
  - `test_prompt_lists_registered_skills`: the system text contains every skill id and prompt in the profile, and the content equals the instruction.
  - `test_plan_file_round_trips_through_execute_schema`: `plan_file(calls)` equals `{"version": 1, "skills": [{"skill_id": ..., "params": {}}, ...]}`.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest tests/test_g1_planner.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `planner.py`.**
  - Parse the reply with `parse_plan_reply`. A dict whose only key is `refuse`, with a string value, gives `kind="model"`.
  - Then apply the exact-shape check in `accept_plan`, which raises `kind="shape"`. The pick skills are the profile's ids that start with `pick_`.
  - Wrap any exception from `vlm_call` as `PlanRefused(f"planner VLM unavailable: {exc}", "transport")`.

- [ ] **Step 4: Run the tests and check that they pass.** Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add vlm_orchestrator/harness/g1/planner.py tests/test_g1_planner.py
git commit -s -m "feat(g1): planner turns a named-object instruction into the trash plan"
```

---

### Task 5: Operator flow (`run_task`)

**Files:**
- Create: `vlm_orchestrator/harness/g1/task.py`
- Test: `tests/test_g1_task.py`

**Interfaces:**
- Consumes:
  - `plan_instruction`, `plan_file` and `PlanRefused` (Task 4);
  - `HarnessRunner(..., pause_on_stop=True, stop_margin_s=...)`, `run_sequence(calls, resume_from=...)`, `MissionResult.stopped_index` / `.paused` and `verify_paused` (Tasks 2 and 3).
- Produces:
  - `class OperatorChoices`, with `__init__(self, stream=None, out=None)` and `ask(self, prompt: str, answers: dict[str, str]) -> str`. `None` resolves to `sys.stdin` / `sys.stdout` **inside** `__init__`, so a test that replaces `sys.stdin` before building the console is read from.
    - It reads one line, synchronously, and matches it exactly after `strip()`. Any other text prints the prompt again.
    - EOF and `KeyboardInterrupt` both return `"end"`.
  - `@dataclass class TaskResult`, with the fields:
    - `outcome: Literal["completed", "ended", "refused"]`;
    - `reason: str`;
    - `skills: list[str]`;
    - `operator_marked: list[int]`;
    - `sessions: list[str]` (evidence dirs);
    - `task_dir: Path`.
  - `run_task(instruction: str, profile: G1Profile, client_factory, vlm_call, monitor, evidence_dir: Path, console: OperatorChoices, stop_margin_s: float = 5.0) -> TaskResult`.
    - It writes `task_dir = evidence_dir / f"task-{uuid4().hex}"`, containing:
      - `plan.json` (`plan_file`, only when the plan is accepted);
      - `task.jsonl`, one line per event: `plan`, `refused`, `answer`, `session`, `stop`, `recheck`, `operator_marked`;
      - `task.json` (`TaskResult`).
    - It prints the plan's ids and prompts, then asks `{"": "start", "q": "end"}`.
    - On a resumable stop, it prints the skill id, the cause and `resumable`, then asks `{"": "retry", "d": "done", "q": "end"}`.
    - On a non-resumable stop, it prints the skill id, the cause and `end-only`, and returns `ended` without asking.
    - After `retry` or `done`, it calls `verify_paused(client.get_status(), paused, profile.limits)` with a fresh client from `client_factory`.
      - Creating the client and reading the status sit inside one `try`. Any exception (a lost connection, an invalid response) is a failed recheck: record a `recheck` event with `ok: false` and the error, write `task.json`, and return `ended`.
      - The client is closed in `finally`.
      - A mismatch also gives `ended`.
      - A failed or mismatched recheck is never `completed`, including for `d` on the last skill.

- [ ] **Step 1: Write the failing tests.** Use `NativeFake`, `ScriptedMonitor`, `trash_profile` and a planner stub that returns the apple plan. The console reads `io.StringIO`, or a generator for the during-prompt cases.
  - `test_plan_printed_nothing_sent_before_enter`: input `"q\n"` gives `ended`, `fake.calls == []`, and every plan id in the output.
  - `test_refusal_sends_nothing`: the planner stub replies `{"refuse": "x"}`. The result is `refused`, `fake.calls == []`, and there is no `plan.json`.
  - `test_full_plan_completes`: input `"\n"` gives `completed` and `operator_marked == []`.
  - `test_failure_then_enter_reruns_failed_skill`: script `["complete", "failure"]`, input `"\n\n"`. The result is `completed`, `start_manipulation` is called 5 times, and `task.jsonl` has a `stop` event at index 1.
  - `test_failure_then_d_continues_and_marks_operator`: script `["complete", "failure"]`, input `"\nd\n"`. The result is `completed`, `operator_marked == [1]`, and `task.json` records index 1 as operator-marked.
  - `test_failure_then_q_ends`: input `"\nq\n"` gives `ended`, and the reason names `pick_apple`.
  - `test_end_only_stop_does_not_prompt`: a heartbeat failure during skill 0, with input `"\n"` only. The result is `ended`, `fake.calls.count("claim_control") == 1`, and the console is never asked again.
  - `test_failed_recheck_status_read_is_end_only`, parametrized like the next test: either `""` after a stop at index 1, or `"d"` after a stop at index 3. The input generator swaps the task's `client_factory` so the next client's `get_status` raises `RPCError("TRANSPORT", "lost")`. The result is `ended`, never `completed`; `task.jsonl` has `recheck` with `ok: false`; the failing client's `close()` was called; and `task.json` exists.
  - `test_controller_change_during_prompt_is_end_only`, parametrized:
    - the change is one of: a `runtime_id` change, `phase = "FAULT"`, `epoch += 1`, a new `execution_id`;
    - the answer is either `""` after a stop at index 1, or `"d"` after a stop at index 3 (script `["complete"] * 3 + ["failure"]`).

    The change is applied by the input generator just before it yields the answer. The result is `ended`, never `completed`.
  - `test_session_failure_before_any_skill_is_end_only`, parametrized:
    - the initial session, with `fake.owner = "other"` before Enter;
    - a resumed session, with `fake.refuse = {"claim_control": "NOT_READY"}` set by the input generator after the recheck (through `on_call("get_status")` once the resume answer has been read).

    The result is `ended` with `stopped_index` absent from the reason. `task.json` is written, and nothing raises.
  - `test_unexpected_text_reprompts`: input `"x\nD\n\n"` at start runs the plan.
  - `test_eof_at_start_ends_without_rpc`: input `""` gives `ended` and `fake.calls == []`.
  - `test_eof_at_resume_leaves_pause`: a stop at index 1, then EOF. The result is `ended`, the fake is `PAUSED`, and `"cancel" not in fake.calls`.
  - `test_ctrl_c_at_prompt_ends`: the stream raises `KeyboardInterrupt` on the read at start, which gives `ended` and no RPC. At resume, it gives `ended` with the robot left `PAUSED`.

- [ ] **Step 2: Run the tests and check that they fail**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest tests/test_g1_task.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `task.py`.**
  - Each session is a new `HarnessRunner`. The monitor is shared across sessions.
  - The overall skill index is the start offset plus `result.stopped_index`. When the result is not completed and `stopped_index is None`, the session failed before any skill started (profile mismatch, an occupied controller, prewarm timeout, a refused claim). That is end-only: record a `stop` event with `index: null` and the session's reason, write `task.json`, and return `ended`.
  - `d` on the last skill passes `verify_paused` and returns `completed` with no session, leaving the robot in the paused hold.

- [ ] **Step 4: Run the tests and check that they pass.** Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add vlm_orchestrator/harness/g1/task.py tests/test_g1_task.py
git commit -s -m "feat(g1): operator task flow with confirm, retry, mark done and recheck"
```

---

### Task 6: CLI commands `plan` and `task`

**Files:**
- Modify: `vlm_orchestrator/harness/g1/cli.py`
- Test: `tests/test_g1_task_cli.py`

**Interfaces:**
- Consumes: `plan_instruction`, `plan_file`, `PlanRefused`, `run_task`, `OperatorChoices`, `G1CompletionMonitor` and `_vlm_call`.
- Produces two subcommands:
  - `plan --instruction TEXT --vlm-model M --vlm-base-url URL [--vlm-api-key K]`. On success it prints `{"plan": <plan_file>}` and returns 0. On a refusal it prints `{"refused": reason}` and returns 2. It sends no RPC.
  - `task --instruction TEXT --vlm-model M --vlm-base-url URL [--vlm-api-key K] [--evidence-dir results/g1-harness] [--stop-margin-s 5.0]`.
    - The monitor is `G1CompletionMonitor(next(iter(profile.skills.values())), vlm_call, time.monotonic, profile.limits)`; the runner sets the skill for each call.
    - It prints `asdict(TaskResult)` as JSON. It returns 0 for `completed`, 2 for `refused`, and 1 for `ended`.
    - It rejects `--stop-margin-s` unless `math.isfinite(m) and MIN_STOP_MARGIN_S <= m < profile.limits.manipulation_deadline_s`. `MIN_STOP_MARGIN_S = 3.0` lives in `task.py`; it covers a status poll, the `pause_manipulation` RPC (`rpc_timeout_s` 0.5) and the controller's next tick, with room to spare (design §Stop and resume: "a floor of a few seconds"). `run_task` checks the same condition and raises `ValueError`. The runner itself takes any value, so the unit tests can use small deadlines.

- [ ] **Step 1: Write the failing tests.** Monkeypatch `cli._vlm_call` to a stub, `cli.G1Client` to `NativeFake.client`, and `sys.stdin` to `io.StringIO`.
  - `test_plan_command_prints_plan_without_rpc`: exit code 0, the printed JSON has `plan.skills[1].skill_id == "pick_apple"`, and `fake.calls == []`.
  - `test_plan_command_refusal_exit_2`.
  - `test_task_rejects_bad_stop_margin`, parametrized over `0`, `0.001`, `2.9`, `nan`, `inf`, `-1` and `120`. Each raises `SystemExit`, and `fake.calls == []`.
  - `test_task_accepts_min_stop_margin`: `--stop-margin-s 3.0` with stdin `"q\n"` exits 1, with no `SystemExit`.
  - `test_task_command_q_at_start_sends_nothing`: stdin `"q\n"` gives exit code 1 and `fake.calls == []`. Monkeypatch `sys.stdin` **before** `main` runs, and don't pass a stream: that proves the CLI builds its console from the current `sys.stdin`.

- [ ] **Step 2: Run the tests and check that they fail.** Expected: FAIL (`SystemExit` from argparse on the unknown command).

- [ ] **Step 3: Implement.** Add both subparsers next to `execute`, and reuse `_vlm_call(args, profile)`. Keep the existing commands byte-for-byte unchanged.

- [ ] **Step 4: Run the tests and check that they pass**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python -m pytest tests/ -q -k g1`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add vlm_orchestrator/harness/g1/cli.py tests/test_g1_task_cli.py
git commit -s -m "feat(g1): plan and task commands for named-object instructions"
```

---

### Task 7: Planner against the real VLM (definition of done, item 1)

**Files:**
- Create: `docs/artifacts/g1_instruction_planner_20261109/planner_eval.py`, `planner_eval.jsonl`, `README.md`

**Interfaces:**
- Consumes: `plan_instruction` and `PlanRefused` (Task 4), with an OpenAI-compatible client built as `_vlm_call` builds it.

- [ ] **Step 1: Check the VLM server without touching it.** Run `curl -s http://127.0.0.1:8301/v1/models` and record the model id. If nothing answers, stop and ask the user. Don't start or restart a server.
- [ ] **Step 2: Write `planner_eval.py`.** For each case in the fixed list below, it runs `plan_instruction` with the trash profile. It writes one JSONL row per case: `instruction`, `expected`, `raw_reply`, `outcome` (the plan's ids, or `refused`), `refusal_kind` (`PlanRefused.kind`, or `null`), `reason` and `pass`.
  - A refusal row passes **only** with `refusal_kind == "model"`, meaning the VLM itself replied `{"refuse": ...}`.
  - A `transport`, `parse` or `shape` refusal is an error, and it fails the row whatever was expected.
  - The README counts errors separately from wrong answers. To get `raw_reply`, wrap `vlm_call` to capture it.

| Instruction | Expected |
|---|---|
| throw the apple away | `pick_apple` plan |
| throw the cup away | `pick_cup` plan |
| throw the pill bottle away | `pick_pill_bottle` plan |
| throw the pill box away | `pick_pill_box` plan |
| throw the red bottle away | `pick_red_bottle` plan |
| put the cup in the bin | `pick_cup` plan |
| get rid of the pill box | `pick_pill_box` plan |
| throw away the red bottle | `pick_red_bottle` plan |
| please bin the apple | `pick_apple` plan |
| throw the banana away | refusal |
| throw the phone away | refusal |

- [ ] **Step 3: Run it**

Run: `PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python docs/artifacts/g1_instruction_planner_20261109/planner_eval.py --vlm-base-url http://127.0.0.1:8301/v1 --vlm-model <id from step 1> --output docs/artifacts/g1_instruction_planner_20261109/planner_eval.jsonl`
Expected: 11 rows. All the named-object rows and rephrasings are plans, both untrained rows are `model` refusals, and there are no `transport`, `parse` or `shape` rows.

- [ ] **Step 4: If a row fails, revise only the `PLANNER_SYSTEM` wording** (Task 4's file) and rerun. Never loosen `accept_plan`. If it still fails after three revisions, stop and report the failing rows to the user, with their raw replies.
- [ ] **Step 5: Write `README.md`.** Include:
  - the model id, the date and the commit;
  - the results table;
  - the pass condition, quoted from design §Definition of done item 1;
  - a note that the trial measures the VLM's refusals; it doesn't guarantee them.
- [ ] **Step 6: Commit** the artifact files, plus `planner.py` if its prompt changed: `git commit -s -m "docs(g1): planner eval against the :8301 VLM"`.

---

### Task 8: Simulation run (definition of done, item 3)

**Files:**
- Create: `docs/artifacts/g1_instruction_planner_sim_20261109/`, containing:
  - `trash-subtasks.sim.yaml`: a copy of the example profile with only `limits.manipulation_deadline_s: 30.0` added;
  - the launch script(s);
  - `runs/`;
  - `walk_measure.py`;
  - `README.md`.

**Interfaces:**
- Consumes: `cli.py task` (Task 6), with `--profile` pointing at the sim profile copy.

- [ ] **Step 1: Check what is already running.** Look for a PolicyServer on :15558 (`ss -ltnp`), a VLM on :8301, and any running G1 simulation. Don't stop anything another session owns; ask the user if the ports are taken by something else.
- [ ] **Step 2: Bring up the stack, following the earlier simulation runs.** Use:
  - `docs/artifacts/g1_harness_20261002/bottle_live_sim_worker.py` and `bottle_mission_probe.py`: native harness, MuJoCo and Isaac-GR00T checkpoint in simulation;
  - `docs/artifacts/g1_handover_20261021_s10_loop_sim/`: a rendered head camera as `ego_view`.

  The stack is:
  - the SONIC default scene, with no props;
  - the native executor from `.worktrees/g1-loop-native`, loading **the same** `trash-subtasks.sim.yaml`, so the registry checksums match;
  - Isaac-GR00T PolicyServer serving `/mnt/data/jihun/g1_models/pnp_trash_subtasks_n17_20260828/checkpoint-20000` on :15558;
  - `--dds-domain 37`, with snap EGL variables stripped.
- [ ] **Step 3: Confirm that resuming works on the real native code.** Run `claim_control` from `PAUSED` after a `pause_manipulation`, and `start_manipulation` from that pause (design §Constraints). If the native side refuses, stop and report. Don't patch it.
- [ ] **Step 4: Run** `cli.py --profile <sim profile> task --instruction "throw the apple away" --vlm-model <id> --vlm-base-url http://127.0.0.1:8301/v1 --evidence-dir <runs dir>`. The operator answers, from a script or by hand, in this order:
  1. Enter to start;
  2. at the first stop, Enter (retry);
  3. at its repeat stop, `d`;
  4. `d` at every later stop.
- [ ] **Step 5: Measure walking.** Write `walk_measure.py`. From the simulator's pelvis ground truth during the `approach_brown_table` and `turn_left_approach_trash_bin` executions (the time spans come from `events.jsonl`), it reports the distance, the yaw change and the duration.
- [ ] **Step 6: Check the pass list in the run evidence.** Write each result into `README.md`:
  - the plan was printed, and nothing moved before Enter;
  - all four skills started in order;
  - there was at least one Enter retry;
  - every stop shows `pause_manipulation`, then a hold confirmed with `PAUSED` and the hands not reset, and the next session starts from that execution;
  - no `cancel` or `INTERRUPTED` on the resumable stops;
  - the walking table.

  If an item fails, record it as failed, with the evidence.
- [ ] **Step 7: Commit** the artifact directory: `git commit -s -m "docs(g1): instruction planner chain in simulation"`.

---

## Execution notes

- **Order.** Tasks 1–3 change the shared runner and monitor, so do them first, in order. Task 4 can run in parallel with them. Task 5 needs Tasks 2–4, and Task 6 needs Task 5. Task 7 needs Task 4 and the VLM. Task 8 needs everything, plus a GPU and the simulator.
- **Hardware.** The robot run is out of scope (design §Definition of done item 4).
