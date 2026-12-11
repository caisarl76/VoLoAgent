"""Bounded mission sequencing, evidence and independent ownership heartbeat."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import queue
import threading
import time
from typing import Callable, Literal
import uuid

from .client import G1Client, RPCError
from .contract import Execution, Lease, SkillCall, Status
from .monitor import VLM_SIDE_UNAVAILABLE, G1CompletionMonitor
from .registry import G1Profile, HarnessLimits, validate_skill_call


@dataclass(frozen=True)
class MissionResult:
    execution_id: str
    outcome: Literal["completed", "interrupted", "fault"]
    reason: str
    evidence_dir: Path
    stopped_index: int | None = None
    paused: Execution | None = None


class MissionInterrupted(RuntimeError):
    pass


class ResumableStop(MissionInterrupted):
    pass


def fresh_hold(status: Status, limits: HarnessLimits) -> bool:
    return bool(
        status.controller_running
        and status.hold_confirmed
        and status.planner_reference_active is True
        and status.telemetry_age_s is not None
        and 0 <= status.telemetry_age_s <= limits.feedback_max_age_s
    )


def verify_paused(status: Status, paused: Execution, limits: HarnessLimits) -> str | None:
    """None if status is the released, fresh PAUSED hold of `paused`, else the first mismatch."""
    if status.runtime_id != paused.runtime_id:
        return "runtime_id changed"
    if status.execution_id != paused.execution_id:
        return "execution_id changed"
    if status.inference_epoch != paused.inference_epoch:
        return "inference_epoch changed"
    if status.phase != "PAUSED":
        return f"phase is {status.phase}"
    if not fresh_hold(status, limits):
        return "hold is not fresh and confirmed"
    if status.owner_session_id is not None:
        return "control not released"
    return None


class HarnessRunner:
    def __init__(
        self,
        profile: G1Profile,
        client_factory: Callable[[], G1Client],
        monitor: G1CompletionMonitor | None,
        evidence_dir: Path,
        *,
        pause_on_stop: bool = False,
        stop_margin_s: float = 5.0,
    ):
        self.profile, self.client_factory, self.monitor = (
            profile,
            client_factory,
            monitor,
        )
        self.evidence_dir = Path(evidence_dir)
        self.pause_on_stop, self.stop_margin_s = pause_on_stop, stop_margin_s
        self._log_lock = threading.Lock()
        self.locomotion_enabled = False

    def _log(self, event, **data):
        entry = dict(at=time.monotonic(), event=event, **data)
        with self._log_lock, (self._mission_dir / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(entry, allow_nan=False, default=str) + "\n")

    def _rpc(self, method, params):
        rid = uuid.uuid4().hex
        self._log("request", request_id=rid, method=method, params=params)
        result = self._client.request(
            method,
            params,
            session_id=self._session_id,
            lease_id=self._lease.lease_id if self._lease else None,
            request_id=rid,
        )
        if result.error:
            raise RPCError(result.error["code"], result.error["message"])
        return result.result

    def _heartbeat(self):
        client = None
        try:
            client = self.client_factory()
            if client.get_status().runtime_id != self._lease.runtime_id:
                raise MissionInterrupted("Executor restarted")
            sequence = 0
            while not self._stop.is_set():
                # Each renewal gets the next sequence; the client's retry resends the same one.
                sequence += 1
                response = client.request(
                    "heartbeat",
                    {"sequence": sequence},
                    session_id=self._session_id,
                    lease_id=self._lease.lease_id,
                )
                if response.error or response.runtime_id != self._lease.runtime_id:
                    raise MissionInterrupted("Ownership heartbeat rejected")
                if self._stop.wait(self.profile.limits.heartbeat_s):
                    break
        except Exception as exc:
            self._heartbeat_error.put(exc)
        finally:
            if client is not None:
                client.close()

    def _check(self):
        if not self._heartbeat_error.empty():
            raise MissionInterrupted(f"Heartbeat failed: {self._heartbeat_error.get()}")
        status = self._client.get_status()
        if (
            status.runtime_id != self._lease.runtime_id
            or status.owner_session_id != self._session_id
        ):
            raise MissionInterrupted(
                f"Executor restarted or operator took control (phase {status.phase}, reason {status.reason})"
            )
        key = (status.phase, status.loop_stage, status.reason, status.loop_trial, status.hold_confirmed)
        if key != self._status_key:  # 20-50 Hz polls: log changes only
            self._status_key = key
            self._log("status", **asdict(status))
        if status.phase in {"FAULT", "INTERRUPTED"}:
            raise MissionInterrupted(status.reason or status.phase)
        return status

    def _wait_complete(self, execution, timeout, *, fresh_camera=False):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self._check()
            if status.execution_id != execution.execution_id:
                raise MissionInterrupted("Execution changed")
            # Checked before accepting completion: stale evidence stops the motion.
            if fresh_camera and (
                status.observation_age_s is None
                or not 0 <= status.observation_age_s <= self.profile.limits.camera_max_age_s
            ):
                raise MissionInterrupted("Camera stream expired during motion")
            if status.phase == "COMPLETED":
                if not status.hold_confirmed:
                    raise MissionInterrupted(
                        "Completion without a confirmed planner hold"
                    )
                return status
            time.sleep(0.02)
        raise MissionInterrupted("Motion completion deadline exceeded")

    def _check_paused(self, execution):
        status = self._check()
        if (
            status.execution_id != execution.execution_id
            or status.inference_epoch != execution.inference_epoch
            or status.phase != "PAUSED"
        ):
            raise MissionInterrupted("Paused manipulation state changed")
        return status

    def _fresh_hold(self, status):
        return fresh_hold(status, self.profile.limits)

    def _wait_paused_hold(self, execution, previous_index):
        deadline = time.monotonic() + self.profile.limits.planner_deadline_s
        while time.monotonic() < deadline:
            status = self._check_paused(execution)
            if (
                self._fresh_hold(status)
                and previous_index is not None
                and status.telemetry_index is not None
                and status.telemetry_index > previous_index
            ):
                return
            time.sleep(0.02)
        raise MissionInterrupted("Manipulation hold acknowledgement deadline exceeded")

    def _start_manipulation(self, call):
        deadline = time.monotonic() + self.profile.limits.policy_deadline_s
        while True:
            if self._held_execution is not None:
                if time.monotonic() >= deadline:
                    raise MissionInterrupted(
                        "Manipulation handoff readiness deadline exceeded"
                    )
                status = self._check_paused(self._held_execution)
                if not self._fresh_hold(status):
                    raise MissionInterrupted("Manipulation handoff lost confirmed hold")
            initial = self._client.observe()
            if self._held_execution is not None and time.monotonic() >= deadline:
                raise MissionInterrupted(
                    "Manipulation handoff readiness deadline exceeded"
                )
            try:
                execution = self._rpc("start_manipulation", {"skill_id": call.skill_id})
                self._held_execution = None
                return execution, initial
            except RPCError as exc:
                # A rejected start did not mutate the executor. Transport errors
                # may have done so and must never be retried here.
                if self._held_execution is None or exc.code != "NOT_READY":
                    raise
                if time.monotonic() >= deadline:
                    raise MissionInterrupted(
                        "Manipulation handoff readiness deadline exceeded"
                    ) from exc
                time.sleep(0.02)

    def _manipulate(self, call):
        if self.monitor is None:
            raise ValueError("Manipulation requires a configured VLM monitor")
        execution, initial = self._start_manipulation(call)
        if not isinstance(execution, Execution):
            raise ValueError("Expected manipulation execution")
        self._execution = execution
        skill = self.profile.require_skill(call.skill_id)
        if isinstance(self.monitor, G1CompletionMonitor):
            self.monitor.skill = skill
        self.monitor.begin(execution, initial)
        self._log("skill_start", prompt=skill.prompt, **asdict(execution))
        deadline = (
            execution.started_at
            + self.profile.limits.manipulation_deadline_s
            - (self.stop_margin_s if self.pause_on_stop else 0)
        )
        time_limit = None
        if skill.max_duration_s is not None and execution.started_at + skill.max_duration_s < deadline:
            # VLA walking has no distance bound; this caps each attempt, not the skill's total.
            deadline = execution.started_at + skill.max_duration_s
            time_limit = (
                f"skill time limit {skill.max_duration_s:g} s reached: "
                "check position and free space before retry"
            )
        next_check = time.monotonic()
        pending = None
        decisions = queue.Queue(maxsize=1)
        while time.monotonic() < deadline:
            status = self._check()
            if (
                status.execution_id != execution.execution_id
                or status.inference_epoch != execution.inference_epoch
                or status.phase != "MANIPULATING"
            ):
                raise MissionInterrupted("Manipulation state changed")
            # A blocking status RPC can return after the attempt expired.
            if time.monotonic() >= deadline:
                break
            if pending is not None and not pending.is_alive():
                decision, error = decisions.get_nowait()
                pending = None
                if error:
                    raise MissionInterrupted(f"Completion monitor error: {error}")
                self._log(
                    "monitor_decision",
                    **asdict(decision),
                    raw_response=self.monitor.raw_response,
                )
                if (
                    decision.execution_id != execution.execution_id
                    or decision.inference_epoch != execution.inference_epoch
                    or time.monotonic() - decision.captured_at
                    > self.profile.limits.decision_expiry_s
                ):
                    raise MissionInterrupted("Stale completion decision")
                if decision.outcome in {"failure", "unavailable"}:
                    stop = (
                        ResumableStop
                        if self.pause_on_stop
                        and (
                            decision.outcome == "failure"
                            or decision.reason in VLM_SIDE_UNAVAILABLE
                        )
                        else MissionInterrupted
                    )
                    raise stop(decision.reason or "Operator inspection required")
                if decision.outcome == "complete":
                    if time.monotonic() >= deadline:
                        break
                    paused = self._pause(execution)
                    if skill.completion_action == "hold":
                        self._wait_paused_hold(paused, status.telemetry_index)
                        self._held_execution = paused
                        self._log(
                            "skill_complete", completion_action="hold", **asdict(paused)
                        )
                        return
                    reset = self._rpc(
                        "reset_standing",
                        {"execution_id": execution.execution_id, "open_hands": True},
                    )
                    self._execution = reset
                    completed = self._wait_complete(
                        reset, self.profile.limits.reset_deadline_s
                    )
                    self._log(
                        "skill_complete",
                        completion_action="reset_standing",
                        **asdict(completed),
                    )
                    return
            if pending is None and time.monotonic() >= next_check:
                frame = self._client.observe()
                if frame.received_at >= execution.started_at:
                    path = self._mission_dir / (
                        hashlib.sha256(frame.frame_id.encode()).hexdigest() + ".jpg"
                    )
                    path.write_bytes(
                        base64.b64decode(frame.jpeg_rgb_b64, validate=True)
                    )
                    self._log(
                        "monitor_frame",
                        frame_id=frame.frame_id,
                        received_at=frame.received_at,
                        path=str(path),
                    )

                    def check(frame=frame):
                        try:
                            decisions.put((self.monitor.check(frame), None))
                        except Exception as exc:
                            decisions.put((None, exc))

                    pending = threading.Thread(target=check, daemon=True)
                    pending.start()
                    next_check = (
                        time.monotonic() + self.profile.limits.monitor_interval_s
                    )
            time.sleep(0.02)
        if time_limit:
            raise (ResumableStop if self.pause_on_stop else MissionInterrupted)(time_limit)
        if self.pause_on_stop:
            raise ResumableStop("Planner stop budget reached")
        raise MissionInterrupted("Manipulation deadline exceeded")

    def _pause(self, execution):
        paused = self._rpc("pause_manipulation", {"execution_id": execution.execution_id})
        if (
            not isinstance(paused, Execution)
            or paused.phase != "PAUSED"
            or paused.runtime_id != execution.runtime_id
            or paused.execution_id != execution.execution_id
            or paused.inference_epoch <= execution.inference_epoch
        ):
            raise MissionInterrupted("Pause did not acknowledge action invalidation")
        self._execution = paused
        return paused

    def _pause_for_resume(self) -> Execution | None:
        try:
            if not self._heartbeat_error.empty():
                raise MissionInterrupted("heartbeat failed")
            execution = self._execution
            status = self._client.get_status()
            if (
                status.runtime_id != self._lease.runtime_id
                or status.owner_session_id != self._session_id
                or status.execution_id != execution.execution_id
                or status.inference_epoch != execution.inference_epoch
                or status.phase != "MANIPULATING"
            ):
                raise MissionInterrupted(f"not manipulating (phase {status.phase})")
            paused = self._pause(execution)
            self._wait_paused_hold(paused, status.telemetry_index)
            if not self._heartbeat_error.empty():
                raise MissionInterrupted("heartbeat failed")
            self._held_execution = paused
            return paused
        except Exception as exc:
            self._log("pause_for_resume_failed", reason=str(exc))
            return None

    def _cancel_and_release(self):
        if self._lease is None:
            return
        try:
            status = self._client.get_status()
            if (
                status.runtime_id != self._lease.runtime_id
                or status.owner_session_id != self._session_id
            ):
                return
            held = (
                self._held_execution is not None
                and status.phase == "PAUSED"
                and status.execution_id == self._held_execution.execution_id
                and status.inference_epoch == self._held_execution.inference_epoch
                and self._fresh_hold(status)
            )
            if (
                not held
                and status.execution_id
                and status.phase
                not in {
                    "COMPLETED",
                    "INTERRUPTED",
                    "FAULT",
                }
            ):
                self._rpc("cancel", {"execution_id": status.execution_id})
            deadline = time.monotonic() + self.profile.limits.planner_deadline_s
            while time.monotonic() < deadline:
                status = self._client.get_status()
                if status.hold_confirmed:
                    self._rpc("release_control", {})
                    return
                time.sleep(0.02)
        except Exception as exc:
            self._log("cleanup_unconfirmed", reason=str(exc))

    def run(self, call: SkillCall) -> MissionResult:
        return self.run_sequence([call])

    def run_sequence(
        self, calls: list[SkillCall], resume_from: Execution | None = None
    ) -> MissionResult:
        return self._run_session(calls, self._execute_sequence, resume_from)

    def _execute_sequence(self, calls):
        for i, call in enumerate(calls):
            self._stopped_index = i
            if call.skill_id in self.profile.skills:
                self._manipulate(call)
            else:
                self._held_execution = None
                params = (
                    {"execution_id": "", **call.params}
                    if call.skill_id == "reset_standing"
                    else call.params
                )
                self._execution = self._rpc(call.skill_id, params)
                self._wait_complete(
                    self._execution,
                    self.profile.limits.reset_deadline_s
                    if call.skill_id == "reset_standing"
                    else self.profile.limits.turn_deadline_s,
                )
        return "All skills completed with confirmed planner hold"

    def _validate_executor(self, status):
        pass

    def _run_session(self, calls, execute, resume_from=None):
        if not calls or len(calls) > 64:
            raise ValueError("Sequence requires 1 to 64 skills")
        for call in calls:
            validate_skill_call(
                self.profile, call, locomotion_enabled=self.locomotion_enabled
            )
        self._session_id = uuid.uuid4().hex
        self._mission_dir = self.evidence_dir / self._session_id
        self._mission_dir.mkdir(parents=True, exist_ok=False)
        self._client, self._lease, self._execution = self.client_factory(), None, None
        self._held_execution = None
        self._stopped_index = None
        self._status_key = None
        self._stop, self._heartbeat_error = threading.Event(), queue.Queue()
        heartbeat = None
        outcome, reason = "fault", "Mission did not start"
        paused = None
        self._log(
            "mission_start",
            session_id=self._session_id,
            registry_sha256=self.profile.registry_sha256,
            checkpoint_expected=self.profile.checkpoint,
            skills=[asdict(c) for c in calls],
        )
        try:
            status = self._client.get_status()
            if status.registry_sha256 != self.profile.registry_sha256:
                raise ValueError("Executor profile mismatch")
            if not status.controller_running or status.owner_session_id is not None:
                raise ValueError("Operator must prepare a running paused executor")
            if (
                any(c.skill_id in {"walk_for", "turn_by"} for c in calls)
                and not status.locomotion_enabled
            ):
                raise ValueError("Native executor has locomotion disabled")
            if (
                any(c.skill_id in self.profile.skills for c in calls)
                and self.monitor is None
            ):
                raise ValueError("Manipulation requires a configured VLM monitor")
            ready_deadline = time.monotonic() + self.profile.limits.prewarm_deadline_s
            while not status.policy_ready and any(
                c.skill_id in self.profile.skills for c in calls
            ):
                if time.monotonic() >= ready_deadline:
                    raise TimeoutError("Policy prewarm unavailable")
                time.sleep(0.1)
                status = self._client.get_status()
            self._validate_executor(status)
            start_session = getattr(self.monitor, "start_session", None)
            if start_session is not None:
                # A check left running by an interrupted session finishes, within its
                # VLM deadline, before this session claims and resets the monitor.
                start_session(2 * self.profile.limits.monitor_deadline_s)
            self._lease = self._rpc(
                "claim_control", {"registry_sha256": self.profile.registry_sha256}
            )
            if not isinstance(self._lease, Lease):
                raise ValueError("Expected control lease")
            self._held_execution = resume_from
            heartbeat = threading.Thread(target=self._heartbeat, daemon=True)
            heartbeat.start()
            completed_reason = execute(calls)
            outcome, reason = (
                "completed",
                completed_reason,
            )
        except (MissionInterrupted, KeyboardInterrupt) as exc:
            outcome, reason = "interrupted", str(exc) or "Operator cancelled"
            if self.pause_on_stop and isinstance(exc, ResumableStop):
                paused = self._pause_for_resume()
        except Exception as exc:
            outcome, reason = "fault", str(exc)
        finally:
            self._cancel_and_release()
            if paused is not None:
                # Release failures are swallowed above; only a fresh read proves the hold.
                try:
                    problem = verify_paused(
                        self._client.get_status(), paused, self.profile.limits
                    )
                except Exception as exc:
                    problem = str(exc)
                self._log("resume_check", problem=problem)
                if problem is not None:
                    paused = None
            self._stop.set()
            if heartbeat:
                heartbeat.join(1.5)
            self._client.close()
        result = MissionResult(
            self._execution.execution_id if self._execution else "",
            outcome,
            reason,
            self._mission_dir,
            None if outcome == "completed" else self._stopped_index,
            paused,
        )
        self._log("mission_result", **asdict(result))
        (self._mission_dir / "result.json").write_text(
            json.dumps(asdict(result), default=str, indent=2) + "\n"
        )
        return result
