import io
import json
import threading
import time
from dataclasses import replace

import pytest
from g1_native_fake import NativeFake, ScriptedMonitor, trash_profile

from vlm_orchestrator.harness.g1.client import RPCError
from vlm_orchestrator.harness.g1.monitor import G1CompletionMonitor
from vlm_orchestrator.harness.g1.task import OperatorChoices, run_task

PLAN_IDS = [
    "approach_brown_table", "pick_apple", "turn_left_approach_trash_bin", "put_in_trash_bin"
]
APPLE = json.dumps({"version": 1, "skills": [{"skill_id": i, "params": {}} for i in PLAN_IDS]})


def vlm(reply=None):
    return lambda system, user: reply or APPLE


def events(r):
    return [json.loads(l) for l in (r.task_dir / "task.jsonl").read_text().splitlines()]


def go(tmp_path, answers, script=(), setup=None, reply=None, factory=None, profile=None, monitor=None):
    fake = NativeFake(profile or trash_profile())
    out = io.StringIO()
    stream = answers(fake) if callable(answers) else io.StringIO(answers)
    if setup:
        setup(fake)
    r = run_task(
        "put the apple in the bin", fake.profile, factory or fake.client, vlm(reply),
        monitor or ScriptedMonitor(list(script)), tmp_path, OperatorChoices(stream, out),
    )
    return fake, r, out.getvalue()


def feed(*steps):
    """Each step is (before, answer); before() runs just before the answer is yielded."""
    def make(fake):
        def gen():
            for before, answer in steps:
                if before:
                    before(fake)
                yield answer + "\n"
        return gen()
    return make


def test_plan_printed_nothing_sent_before_enter(tmp_path):
    fake, r, out = go(tmp_path, "q\n")
    assert r.outcome == "ended" and fake.calls == []
    assert all(i in out for i in PLAN_IDS)


def test_refusal_sends_nothing(tmp_path):
    fake, r, _ = go(tmp_path, "\n", reply='{"refuse": "x"}')
    assert r.outcome == "refused" and fake.calls == []
    assert not (r.task_dir / "plan.json").exists()


def test_full_plan_completes(tmp_path):
    _, r, _ = go(tmp_path, "\n")
    assert r.outcome == "completed" and r.operator_marked == []


def test_failure_then_enter_reruns_failed_skill(tmp_path):
    fake, r, _ = go(tmp_path, "\n\n", ["complete", "failure"])
    assert r.outcome == "completed"
    assert fake.calls.count("start_manipulation") == 5
    assert [e["index"] for e in events(r) if e["event"] == "stop"] == [1]


def test_failure_then_d_continues_and_marks_operator(tmp_path):
    _, r, _ = go(tmp_path, "\nd\n", ["complete", "failure"])
    assert r.outcome == "completed" and r.operator_marked == [1]
    assert json.loads((r.task_dir / "task.json").read_text())["operator_marked"] == [1]


def test_failure_then_q_ends(tmp_path):
    _, r, out = go(tmp_path, "\nq\n", ["complete", "failure"])
    assert r.outcome == "ended" and "pick_apple" in r.reason
    assert "robot left PAUSED in its hold at pick_apple; clear it from the controller" in out


def test_end_only_stop_does_not_prompt(tmp_path):
    def setup(fake):
        fake.on_call = lambda m: setattr(fake, "fail_heartbeat", True) if m == "start_manipulation" else None

    fake, r, out = go(tmp_path, "\n", ["in_progress"], setup)
    assert r.outcome == "ended" and fake.calls.count("claim_control") == 1
    assert "Enter to retry" not in out
    again = fake.client().request(
        "claim_control", {"registry_sha256": fake.profile.registry_sha256}, session_id="new"
    )
    assert fake.phase == "INTERRUPTED" and again.error["code"] == "NOT_READY"


def swap_client(fake, holder):
    class Bad:
        closed = False

        def get_status(self):
            raise RPCError("TRANSPORT", "lost")

        def close(self):
            Bad.closed = True

    holder[0] = lambda: Bad()
    return Bad


@pytest.mark.parametrize("answer,script", [("", ["complete", "failure"]), ("d", ["complete"] * 3 + ["failure"])])
def test_failed_recheck_status_read_is_end_only(tmp_path, answer, script):
    holder, bad = [None], []
    fake = NativeFake(trash_profile())
    out = io.StringIO()
    r = run_task(
        "x", fake.profile, lambda: holder[0](), vlm(), ScriptedMonitor(script), tmp_path,
        OperatorChoices(make_stream(fake, holder, bad, answer), out),
    )
    assert r.outcome == "ended"
    assert any(e["event"] == "recheck" and e["ok"] is False for e in events(r))
    assert bad[0].closed and (r.task_dir / "task.json").exists()
    assert f"robot state at {PLAN_IDS[len(script) - 1]} not confirmed (" in out.getvalue()
    assert "; check the controller" in out.getvalue()
    assert "robot left PAUSED" not in out.getvalue()


def make_stream(fake, holder, bad, answer):
    holder[0] = fake.client
    return feed((None, ""), (lambda f: bad.append(swap_client(f, holder)), answer))(fake)


CHANGES = {
    "runtime": lambda f: setattr(f, "runtime_id", "other"),
    "fault": lambda f: setattr(f, "phase", "FAULT"),
    "epoch": lambda f: setattr(f, "epoch", f.epoch + 1),
    "execution": lambda f: setattr(f, "execution_id", "new"),
}


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("answer,script", [("", ["complete", "failure"]), ("d", ["complete"] * 3 + ["failure"])])
def test_controller_change_during_prompt_is_end_only(tmp_path, change, answer, script):
    _, r, out = go(tmp_path, feed((None, ""), (CHANGES[change], answer)), script)
    assert r.outcome == "ended"
    assert any(e["event"] == "recheck" and e["ok"] is False for e in events(r))
    assert "recheck failed at" in out and "; ending" in out
    assert f"robot state at {PLAN_IDS[len(script) - 1]} not confirmed (" in out
    assert "; check the controller" in out
    assert "robot left PAUSED" not in out


def test_session_failure_before_any_skill_initial(tmp_path):
    fake, r, _ = go(tmp_path, feed((lambda f: setattr(f, "owner", "other"), "")))
    assert r.outcome == "ended" and "stopped_index" not in r.reason
    assert (r.task_dir / "task.json").exists()


def test_session_failure_before_any_skill_resumed(tmp_path):
    refuse = lambda f: setattr(f, "refuse", {"claim_control": "NOT_READY"})
    _, r, out = go(tmp_path, feed((None, ""), (refuse, "")), ["complete", "failure"])
    assert r.outcome == "ended" and "stopped_index" not in r.reason
    assert (r.task_dir / "task.json").exists()
    assert "robot left PAUSED in its hold at pick_apple; clear it from the controller" in out


def test_session_failure_before_resume_on_a_changed_controller_is_not_called_paused(tmp_path):
    def restart_at_claim(method):  # after the retry recheck passed
        if method == "claim_control":
            fake.refuse, fake.runtime_id = {"claim_control": "NOT_READY"}, "other"

    def arm(f):
        nonlocal fake
        fake = f
        f.on_call = restart_at_claim

    fake = None
    _, r, out = go(tmp_path, feed((None, ""), (arm, "")), ["complete", "failure"])
    assert r.outcome == "ended"
    assert "robot left PAUSED" not in out and "robot state at pick_apple not confirmed (" in out


def test_d_on_the_last_skill_says_the_hold_is_left(tmp_path):
    _, r, out = go(tmp_path, "\nd\n", ["complete"] * 3 + ["failure"])
    assert r.outcome == "completed" and r.operator_marked == [3]
    assert "robot left PAUSED in its hold at put_in_trash_bin; clear it from the controller" in out


def test_unexpected_text_reprompts(tmp_path):
    _, r, _ = go(tmp_path, "x\nD\n\n")
    assert r.outcome == "completed"


def test_eof_at_start_ends_without_rpc(tmp_path):
    fake, r, _ = go(tmp_path, "")
    assert r.outcome == "ended" and fake.calls == []


def test_eof_at_resume_leaves_pause(tmp_path):
    fake, r, _ = go(tmp_path, "\n", ["complete", "failure"])
    assert r.outcome == "ended" and fake.phase == "PAUSED" and "cancel" not in fake.calls


def interrupt():
    raise KeyboardInterrupt
    yield


def test_ctrl_c_at_prompt_ends(tmp_path):
    fake, r, _ = go(tmp_path, lambda f: interrupt())
    assert r.outcome == "ended" and fake.calls == []

    def one_then_interrupt(f):
        yield "\n"
        raise KeyboardInterrupt

    fake, r, _ = go(tmp_path, one_then_interrupt, ["complete", "failure"])
    assert r.outcome == "ended" and fake.phase == "PAUSED" and "cancel" not in fake.calls


@pytest.mark.parametrize("margin", [2.9, 120.0, float("nan")])
def test_bad_stop_margin_raises_before_anything(tmp_path, margin):
    fake = NativeFake(trash_profile())
    with pytest.raises(ValueError):
        run_task("x", fake.profile, fake.client, vlm(), ScriptedMonitor([]), tmp_path,
                 OperatorChoices(io.StringIO("\n"), io.StringIO()), stop_margin_s=margin)
    assert fake.calls == []


class FakeTty(io.StringIO):
    def isatty(self):
        return True

    def fileno(self):
        return 42


def test_tty_input_flushed_before_each_prompt(monkeypatch):
    import termios
    seen = []
    monkeypatch.setattr(termios, "tcflush", lambda fd, how: seen.append((fd, how, "flush")))
    out = io.StringIO()
    console = OperatorChoices(FakeTty("x\n\n"), out)
    out.write = lambda text: seen.append(("print", text)) or len(text)
    assert console.ask("p", {"": "go"}) == "go"
    assert seen == [(42, termios.TCIFLUSH, "flush"), ("print", "p"), ("print", "\n"),
                    (42, termios.TCIFLUSH, "flush"), ("print", "p"), ("print", "\n")]


def test_non_tty_input_is_not_flushed(monkeypatch):
    import termios
    monkeypatch.setattr(termios, "tcflush", lambda *a: pytest.fail("flushed"))
    assert OperatorChoices(io.StringIO("\n"), io.StringIO()).ask("p", {"": "go"}) == "go"


def limited(profile, seconds, skill="approach_brown_table"):
    return replace(profile, skills={**profile.skills, skill: replace(profile.skills[skill], max_duration_s=seconds)})


class HeldMonitor(ScriptedMonitor):
    """Holds every VLM reply until release is set; then answers complete."""

    def __init__(self):
        super().__init__([])
        self.release = threading.Event()

    def check(self, frame):
        self.worker = threading.current_thread()
        self.release.wait(5)
        return super().check(frame)


def test_time_limit_pauses_while_a_vlm_reply_is_held_and_the_late_complete_starts_nothing(tmp_path):
    monitor, seen = HeldMonitor(), {}

    def at_retry_prompt(f):
        seen.update(phase=f.phase, calls=list(f.calls))
        monitor.release.set()  # the held reply now says complete
        time.sleep(0.3)
        seen["starts"] = f.calls.count("start_manipulation")

    fake, r, out = go(tmp_path, feed((None, ""), (at_retry_prompt, "q")),
                      profile=limited(trash_profile(), 0.3), monitor=monitor)
    assert seen["phase"] == "PAUSED" and "pause_manipulation" in seen["calls"]
    assert "cancel" not in seen["calls"] and seen["starts"] == 1
    assert r.outcome == "ended" and fake.calls.count("start_manipulation") == 1 and "cancel" not in fake.calls
    assert "approach_brown_table stopped: skill time limit 0.3 s reached" in out
    assert "check position and free space before retry (resumable)" in out


def test_time_limit_wins_when_status_poll_returns_after_deadline(tmp_path):
    monitor = HeldMonitor()

    def setup(fake):
        original_status = fake.status
        polls = 0

        def status():
            nonlocal polls
            if fake.phase == "MANIPULATING" and threading.current_thread() is threading.main_thread():
                polls += 1
                if polls == 2:  # VLM check was launched after the first status poll
                    time.sleep(max(0, fake.started_at + 0.32 - time.monotonic()))
                    monitor.release.set()
                    monitor.worker.join(timeout=1)
            return original_status()

        fake.status = status

    fake, result, out = go(tmp_path, "\nq\n", setup=setup, monitor=monitor,
                         profile=limited(trash_profile(), 0.3))
    assert result.outcome == "ended"
    assert "skill time limit 0.3 s reached" in out
    assert fake.phase == "PAUSED" and fake.calls.count("start_manipulation") == 1


def test_time_limit_restarts_with_each_attempt(tmp_path):
    marks = []

    def setup(fake):
        fake.on_call = lambda m: marks.append(time.monotonic()) if m in {"start_manipulation", "pause_manipulation"} else None

    fake, r, _ = go(tmp_path, "\n\nq\n", ["in_progress", "in_progress"], setup, profile=limited(trash_profile(), 0.3))
    assert r.outcome == "ended" and len(marks) == 4 and "cancel" not in fake.calls
    for start, pause in (marks[0:2], marks[2:4]):
        assert 0.3 <= pause - start < 1.3


def vlm_timers(profile, monitor_deadline_s, decision_expiry_s=1.0, camera_max_age_s=0.5):
    return replace(profile, limits=replace(
        profile.limits, monitor_deadline_s=monitor_deadline_s, decision_expiry_s=decision_expiry_s,
        camera_max_age_s=camera_max_age_s, monitor_interval_s=0.05))


def test_vlm_timeout_pauses_and_retries_without_cancel(tmp_path):
    profile = vlm_timers(trash_profile(), 0.3)
    replies = []

    def monitor_vlm(system, content):
        replies.append(time.monotonic())
        if len(replies) == 1:
            time.sleep(0.8)  # beyond monitor_deadline_s, inside decision_expiry_s
        return json.dumps({"status": "complete", "action": "next", "reason": "done"})

    monitor = G1CompletionMonitor(profile.skills["approach_brown_table"], monitor_vlm, time.monotonic, profile.limits)
    wait_out_slow_call = lambda f: time.sleep(0.8)
    fake, r, _ = go(tmp_path, feed((None, ""), (wait_out_slow_call, "")), profile=profile, monitor=monitor)
    stops = [e for e in events(r) if e["event"] == "stop"]
    assert [(s["index"], s["reason"], s["resumable"]) for s in stops] == [(0, "vlm_error", True)]
    assert r.outcome == "completed" and "cancel" not in fake.calls


@pytest.mark.parametrize("monitor_deadline_s,decision_expiry_s,camera_max_age_s", [
    (1.0, 1.0, 0.5),  # the two VLM timers are equal
    (0.5, 1.0, 0.5),  # equal once the camera's maximum age is added
    (1.2, 1.0, 0.5),  # reversed
])
def test_vlm_timers_that_turn_a_timeout_into_a_stale_stop_are_refused(
    tmp_path, monitor_deadline_s, decision_expiry_s, camera_max_age_s
):
    profile = vlm_timers(trash_profile(), monitor_deadline_s, decision_expiry_s, camera_max_age_s)
    fake = NativeFake(profile)
    with pytest.raises(ValueError, match="monitor_deadline_s"):
        run_task("x", profile, fake.client, vlm(), ScriptedMonitor([]), tmp_path,
                 OperatorChoices(io.StringIO("\n"), io.StringIO()))
    assert fake.calls == []
