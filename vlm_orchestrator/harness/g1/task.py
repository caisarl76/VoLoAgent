"""Operator flow for one instruction: plan, confirm, run in sessions, retry or mark done on a stop."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import contextlib
import json
import math
from pathlib import Path
import sys
import termios
import time
from typing import Literal
import uuid

from .planner import PlanRefused, plan_file, plan_instruction
from .registry import G1Profile
from .runner import HarnessRunner, verify_paused

MIN_STOP_MARGIN_S = 3.0


class OperatorChoices:
    """One synchronous line per question, exact match after strip(); EOF and Ctrl-C answer "end".

    On a terminal, keys typed while a skill ran are discarded before each prompt so a stale
    Enter or d cannot answer a stop the operator has not read yet; piped input is untouched.
    """

    def __init__(self, stream=None, out=None):
        self._stream = sys.stdin if stream is None else stream
        self._lines = iter(self._stream)
        self.out = sys.stdout if out is None else out

    def _discard_typeahead(self):
        stream = self._stream
        try:
            if hasattr(stream, "isatty") and stream.isatty():
                termios.tcflush(stream.fileno(), termios.TCIFLUSH)
        except (OSError, ValueError, termios.error):
            pass

    def ask(self, prompt: str, answers: dict[str, str]) -> str:
        while True:
            self._discard_typeahead()
            print(prompt, file=self.out, flush=True)
            try:
                line = next(self._lines, None)
            except KeyboardInterrupt:
                return "end"
            if line is None:
                return "end"
            if line.strip() in answers:
                return answers[line.strip()]


@dataclass
class TaskResult:
    outcome: Literal["completed", "ended", "refused"]
    reason: str
    skills: list[str]
    operator_marked: list[int]
    sessions: list[str]
    task_dir: Path


def run_task(
    instruction: str,
    profile: G1Profile,
    client_factory,
    vlm_call,
    monitor,
    evidence_dir: Path,
    console: OperatorChoices,
    stop_margin_s: float = 5.0,
) -> TaskResult:
    if not (
        math.isfinite(stop_margin_s)
        and MIN_STOP_MARGIN_S <= stop_margin_s < profile.limits.manipulation_deadline_s
    ):
        raise ValueError(
            f"stop_margin_s must be in [{MIN_STOP_MARGIN_S}, manipulation_deadline_s)"
        )
    lim = profile.limits
    if lim.monitor_deadline_s + lim.camera_max_age_s >= lim.decision_expiry_s:
        # A frame may be camera_max_age_s old when its VLM call starts. If the call can run
        # until the decision expires, a VLM timeout ends as a stale (cancel) stop, not a pause.
        raise ValueError("monitor_deadline_s + camera_max_age_s must be below decision_expiry_s")
    task_dir = evidence_dir / f"task-{uuid.uuid4().hex}"
    task_dir.mkdir(parents=True, exist_ok=False)
    skills: list[str] = []
    marked: list[int] = []
    sessions: list[str] = []

    def log(event, **fields):
        with (task_dir / "task.jsonl").open("a") as f:
            f.write(json.dumps({"event": event, "t": time.time(), **fields}, default=str) + "\n")

    def finish(outcome, reason):
        result = TaskResult(outcome, reason, skills, marked, sessions, task_dir)
        (task_dir / "task.json").write_text(json.dumps(asdict(result), default=str, indent=2) + "\n")
        return result

    def left_paused(skill):
        return f"robot left PAUSED in its hold at {skill}; clear it from the controller"

    def hold_message(skill, paused):
        client, error = None, None
        try:
            client = client_factory()
            error = verify_paused(client.get_status(), paused, profile.limits)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if client is not None:
                with contextlib.suppress(Exception):
                    client.close()
        log("hold_check", skill=skill, ok=error is None, **({"error": error} if error else {}))
        if error is None:
            return left_paused(skill)
        return f"robot state at {skill} not confirmed ({error}); check the controller"

    def ask(prompt, answers):
        answer = console.ask(prompt, answers)
        log("answer", prompt=prompt, answer=answer)
        return answer

    try:
        calls = plan_instruction(instruction, profile, vlm_call)
    except PlanRefused as exc:
        log("refused", reason=str(exc), kind=exc.kind)
        print(f"Refused: {exc}", file=console.out, flush=True)
        return finish("refused", str(exc))
    skills.extend(c.skill_id for c in calls)
    (task_dir / "plan.json").write_text(json.dumps(plan_file(calls), indent=2) + "\n")
    log("plan", skills=skills)
    for i, c in enumerate(calls):
        prompt = profile.skills[c.skill_id].prompt if c.skill_id in profile.skills else ""
        print(f"{i}. {c.skill_id}  {prompt}".rstrip(), file=console.out, flush=True)
    if ask("Enter to start, q to end", {"": "start", "q": "end"}) == "end":
        return finish("ended", "operator ended before start")

    start, resume, held_at = 0, None, None
    while True:
        runner = HarnessRunner(
            profile, client_factory, monitor, task_dir,
            pause_on_stop=True, stop_margin_s=stop_margin_s,
        )
        result = runner.run_sequence(calls[start:], resume)
        sessions.append(str(result.evidence_dir))
        log("session", outcome=result.outcome, reason=result.reason,
            stopped_index=result.stopped_index, evidence_dir=str(result.evidence_dir))
        if result.outcome == "completed":
            return finish("completed", result.reason)
        if result.stopped_index is None:
            log("stop", index=None, reason=result.reason)
            print(f"Session failed before any skill: {result.reason} (end-only)",
                  file=console.out, flush=True)
            if resume is not None:
                print(hold_message(held_at, resume), file=console.out, flush=True)
            return finish("ended", f"session failed before any skill: {result.reason}")
        idx = start + result.stopped_index
        skill = calls[idx].skill_id
        resumable = result.paused is not None
        log("stop", index=idx, skill=skill, reason=result.reason, resumable=resumable)
        print(f"{skill} stopped: {result.reason} ({'resumable' if resumable else 'end-only'})",
              file=console.out, flush=True)
        if not resumable:
            return finish("ended", f"{skill} stopped (end-only): {result.reason}")
        answer = ask("Enter to retry, d to mark done, q to end",
                     {"": "retry", "d": "done", "q": "end"})
        if answer == "end":
            print(left_paused(skill), file=console.out, flush=True)
            return finish("ended", f"operator ended at {skill}: {result.reason}")
        client, error = None, None
        try:
            client = client_factory()
            error = verify_paused(client.get_status(), result.paused, profile.limits)
            log("recheck", ok=error is None, **({"error": error} if error else {}))
        except Exception as exc:
            log("recheck", ok=False, error=f"{type(exc).__name__}: {exc}")
            print(f"recheck failed at {skill}: {exc}; ending", file=console.out, flush=True)
            print(f"robot state at {skill} not confirmed ({exc}); check the controller",
                  file=console.out, flush=True)
            return finish("ended", f"recheck failed at {skill}: {exc}")
        finally:
            if client is not None:
                with contextlib.suppress(Exception):
                    client.close()
        if error:
            print(f"recheck failed at {skill}: {error}; ending", file=console.out, flush=True)
            print(f"robot state at {skill} not confirmed ({error}); check the controller",
                  file=console.out, flush=True)
            return finish("ended", f"recheck failed at {skill}: {error}")
        if answer == "done":
            marked.append(idx)
            log("operator_marked", index=idx, skill=skill)
            if idx == len(calls) - 1:
                print(left_paused(skill), file=console.out, flush=True)
                return finish("completed", f"{skill} marked done by operator")
            idx += 1
        start, resume, held_at = idx, result.paused, skill
