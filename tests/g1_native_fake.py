"""A fake native G1 executor that refuses what the real controller refuses."""

from dataclasses import replace
from pathlib import Path
import time

from vlm_orchestrator.harness.g1.contract import (
    Execution,
    Lease,
    Response,
    SkillCall,
    Status,
    validate_params,
)
from vlm_orchestrator.harness.g1.monitor import CompletionDecision
from vlm_orchestrator.harness.g1.registry import load_profile
from test_g1_monitor import snapshot

TRASH_YAML = Path(__file__).resolve().parents[1] / "configs/g1/trash-subtasks.example.yaml"
TRASH_PLAN = [
    SkillCall(s, {})
    for s in (
        "approach_brown_table",
        "pick_apple",
        "turn_left_approach_trash_bin",
        "put_in_trash_bin",
    )
]
_STARTABLE = {"IDLE", "COMPLETED", "PAUSED"}


def trash_profile(manipulation_deadline_s: float = 120.0):
    profile = load_profile(TRASH_YAML)
    return replace(
        profile,
        limits=replace(
            profile.limits, manipulation_deadline_s=manipulation_deadline_s
        ),
    )


class NativeFake:
    def __init__(self, profile):
        self.profile = profile
        self.phase, self.epoch = "IDLE", 0
        self.execution_id, self.runtime_id, self.owner = None, "boot", None
        self.telemetry_index = 0
        self.native_deadline_s = None
        self.busy_starts = 0
        self.fail_heartbeat = False
        self.hold_confirmed = True
        self.refuse = {}
        self.on_call = None
        self.calls = []
        self.started_at = 0.0
        self._n = 0
        self._reason = None

    def _expire(self):
        if (
            self.phase == "MANIPULATING"
            and self.native_deadline_s is not None
            and time.monotonic() - self.started_at > self.native_deadline_s
        ):
            self.phase, self._reason = "INTERRUPTED", "policy_or_task_timeout"

    def status(self):
        self._expire()
        if self.phase == "RESETTING":
            self.phase = "COMPLETED"
        self.telemetry_index += 1
        idle = self.phase != "MANIPULATING"
        return Status(
            self.runtime_id,
            self.phase,
            "skill" if self.execution_id else None,
            self.execution_id,
            self.epoch,
            True,
            True,
            "PLANNER" if idle else "POSE",
            idle,
            idle and self.hold_confirmed,
            0.0,
            self.telemetry_index,
            0.0,
            "frame",
            self.profile.registry_sha256,
            "127.0.0.1",
            15558,
            self.profile.checkpoint,
            self.owner,
            self._reason,
        )

    def _execution(self):
        return Execution(
            self.runtime_id,
            self.execution_id,
            "skill",
            self.phase,
            self.epoch,
            self.started_at,
            None,
        )

    def client(self):
        return FakeClient(self)


class FakeClient:
    def __init__(self, fake):
        self.f = fake

    def get_status(self):
        return self.f.status()

    def observe(self):
        f = self.f
        s = snapshot(str(time.monotonic()), time.monotonic(), f.epoch, f.execution_id)
        return replace(s, runtime_id=f.runtime_id)

    def _error(self, code):
        return Response("r", self.f.runtime_id, error={"code": code, "message": code})

    def request(self, method, params, **kwargs):
        f = self.f
        validate_params(method, params)
        if method != "heartbeat":
            f.calls.append(method)
        if f.on_call:
            f.on_call(method)
        f._expire()
        if method in f.refuse:
            return self._error(f.refuse[method])
        if method == "heartbeat":
            if f.fail_heartbeat:
                return self._error("NOT_OWNER")
            return Response("r", f.runtime_id, f.status())
        if method == "claim_control":
            if f.owner is not None:
                return self._error("BUSY")
            if f.phase not in _STARTABLE:
                return self._error("NOT_READY")
            f.owner = kwargs["session_id"]
            return Response(
                "r", f.runtime_id, Lease(f.runtime_id, f.owner, "lease", time.monotonic() + 2)
            )
        if method == "release_control":
            f.owner = None
            return Response("r", f.runtime_id, f.status())
        if method == "start_manipulation":
            if f.busy_starts > 0:
                f.busy_starts -= 1
                return self._error("NOT_READY")
            if f.phase not in _STARTABLE:
                return self._error("NOT_READY")
            f._n += 1
            f.execution_id, f.phase, f._reason = f"ex{f._n}", "MANIPULATING", None
            f.epoch += 1
            f.started_at = time.monotonic()
        elif method == "pause_manipulation":
            if f.phase != "MANIPULATING":
                return self._error("NOT_READY")
            f.epoch += 1
            f.phase = "PAUSED"
        elif method == "cancel":
            f.phase = "INTERRUPTED"
        elif method == "reset_standing":
            f.phase = "RESETTING"
        return Response("r", f.runtime_id, f._execution())

    def close(self):
        pass


class ScriptedMonitor:
    """begin() takes the next outcome; begin_error_at is the 0-based begin() that raises."""

    def __init__(self, script, reason="scripted", begin_error_at=None):
        self.script, self.reason, self.begin_error_at = list(script), reason, begin_error_at
        self.raw_response = "{}"
        self._begins = 0
        self._outcome = "complete"

    def begin(self, execution, initial):
        n, self._begins = self._begins, self._begins + 1
        if n == self.begin_error_at:
            raise RuntimeError("scripted begin error")
        self._outcome = self.script.pop(0) if self.script else "complete"

    def check(self, frame):
        return CompletionDecision(
            self._outcome,
            self.reason,
            frame.frame_id,
            frame.execution_id,
            frame.inference_epoch,
            frame.received_at,
            time.monotonic(),
        )
