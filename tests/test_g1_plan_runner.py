from dataclasses import replace
import threading

import pytest

from g1_native_fake import (
    NativeFake,
    ScriptedMonitor,
    TRASH_PLAN,
    trash_profile,
)
from vlm_orchestrator.harness.g1.runner import HarnessRunner, verify_paused


def run(tmp_path, monitor, *, deadline=120.0, margin=5.0, pause=True, setup=None):
    fake = NativeFake(trash_profile(deadline))
    if setup:
        setup(fake)
    runner = HarnessRunner(
        fake.profile, fake.client, monitor, tmp_path,
        pause_on_stop=pause, stop_margin_s=margin,
    )
    return fake, runner.run_sequence(TRASH_PLAN)


def test_full_plan_completes_with_holds(tmp_path):
    fake, result = run(tmp_path, ScriptedMonitor([]))
    assert result.outcome == "completed"
    seq = fake.calls
    assert "cancel" not in seq
    assert seq.count("start_manipulation") == 4
    idx = [i for i, m in enumerate(seq) if m == "start_manipulation"]
    for i in idx[:3]:
        assert seq[i + 1] == "pause_manipulation"
    assert seq[-2] == "reset_standing"


def test_failure_verdict_pauses_resumably(tmp_path):
    fake, result = run(tmp_path, ScriptedMonitor(["complete", "failure"]))
    assert result.stopped_index == 1
    assert result.paused.phase == "PAUSED"
    assert fake.phase == "PAUSED" and fake.owner is None
    assert "cancel" not in fake.calls


def test_vlm_side_unavailable_is_resumable(tmp_path):
    _, result = run(tmp_path, ScriptedMonitor(["unavailable"], reason="vlm_error"))
    assert result.paused is not None


def test_input_side_unavailable_is_end_only(tmp_path):
    fake, result = run(
        tmp_path,
        ScriptedMonitor(["unavailable"], reason="stale_or_repeated_frame_or_execution"),
    )
    assert result.paused is None
    assert "cancel" in fake.calls and fake.phase == "INTERRUPTED"


def test_heartbeat_failure_while_manipulating_is_end_only(tmp_path):
    def setup(fake):
        threading.Timer(0.3, lambda: setattr(fake, "fail_heartbeat", True)).start()

    fake, result = run(tmp_path, ScriptedMonitor(["in_progress"]), setup=setup)
    assert result.paused is None
    assert "pause_manipulation" not in fake.calls


def test_stop_budget_pauses_before_native_deadline(tmp_path):
    def setup(fake):
        fake.native_deadline_s = 1.5

    _, result = run(
        tmp_path, ScriptedMonitor(["in_progress"]), deadline=1.5, margin=0.7, setup=setup
    )
    assert result.paused is not None
    assert "stop budget" in result.reason.lower()


def test_native_deadline_winning_is_end_only(tmp_path):
    def setup(fake):
        fake.native_deadline_s = 0.5

    fake, result = run(
        tmp_path, ScriptedMonitor(["in_progress"]), deadline=1.5, margin=0.7, setup=setup
    )
    assert result.paused is None and fake.phase == "INTERRUPTED"


def test_monitor_exception_is_end_only(tmp_path):
    class Raising(ScriptedMonitor):
        def check(self, frame):
            raise RuntimeError("boom")

    _, result = run(tmp_path, Raising([]))
    assert result.paused is None


def test_stopped_index_names_skill_failing_before_skill_start(tmp_path):
    _, result = run(tmp_path, ScriptedMonitor([], begin_error_at=1))
    assert result.stopped_index == 1


def test_default_runner_still_cancels(tmp_path):
    fake, result = run(tmp_path, ScriptedMonitor(["failure"]), pause=False)
    assert "cancel" in fake.calls and result.paused is None


def test_release_failure_is_not_resumable(tmp_path):
    def setup(fake):
        fake.refuse = {"release_control": "NOT_READY"}

    _, result = run(tmp_path, ScriptedMonitor(["complete", "failure"]), setup=setup)
    assert result.paused is None


def test_hold_lost_during_cleanup_is_not_resumable(tmp_path):
    def setup(fake):
        fake.on_call = lambda m: setattr(fake, "hold_confirmed", False) if m == "release_control" else None

    _, result = run(tmp_path, ScriptedMonitor(["complete", "failure"]), setup=setup)
    assert result.paused is None


def _paused_pair():
    fake = NativeFake(trash_profile())
    fake.phase, fake.execution_id, fake.epoch = "PAUSED", "ex1", 3
    fake.execution_id = "ex1"
    return fake, fake._execution(), fake.status()


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"runtime_id": "other"},
        {"execution_id": "ex9"},
        {"inference_epoch": 99},
        {"phase": "FAULT"},
        {"hold_confirmed": False},
        {"telemetry_age_s": 9.0},
        {"owner_session_id": "someone"},
    ],
)
def test_verify_paused(change):
    fake, paused, status = _paused_pair()
    if change is None:
        assert verify_paused(status, paused, fake.profile.limits) is None
    else:
        assert verify_paused(replace(status, **change), paused, fake.profile.limits)


def _stopped(tmp_path):
    fake, first = run(tmp_path, ScriptedMonitor(["complete", "failure"]))
    assert first.paused is not None
    return fake, first.paused


def _resume(fake, tmp_path):
    return HarnessRunner(
        fake.profile, fake.client, ScriptedMonitor([]), tmp_path / "r",
        pause_on_stop=True,
    )


def test_resume_reruns_failed_skill(tmp_path):
    fake, paused = _stopped(tmp_path)
    result = _resume(fake, tmp_path).run_sequence(TRASH_PLAN[1:], resume_from=paused)
    assert result.outcome == "completed"
    assert "cancel" not in fake.calls


def test_resume_retries_busy_start_within_bound(tmp_path):
    fake, paused = _stopped(tmp_path)
    fake.busy_starts = 3
    result = _resume(fake, tmp_path).run_sequence(TRASH_PLAN[1:], resume_from=paused)
    assert result.outcome == "completed"


def test_resume_busy_past_bound_is_end_only(tmp_path):
    fake, paused = _stopped(tmp_path)
    fake.busy_starts = 10**6
    result = _resume(fake, tmp_path).run_sequence(TRASH_PLAN[1:], resume_from=paused)
    assert result.outcome != "completed" and result.paused is None and result.paused is None
    assert fake.phase == "PAUSED" and fake.owner is None and "cancel" not in fake.calls


def test_resume_with_changed_execution_is_end_only(tmp_path):
    fake, paused = _stopped(tmp_path)
    fake.epoch += 1
    result = _resume(fake, tmp_path).run_sequence(TRASH_PLAN[1:], resume_from=paused)
    assert result.outcome != "completed" and result.paused is None
