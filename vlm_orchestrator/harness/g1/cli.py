"""Agent-facing CLI; hardware startup remains in the native deployment workflow."""

import argparse
from dataclasses import asdict
import json
import os
import math
from pathlib import Path
import time

from openai import OpenAI

from vlm_orchestrator.vlm.api import chat_create

from .client import G1Client
from .contract import SkillCall
from .monitor import G1CompletionMonitor, decode_image
from .registry import load_profile, validate_skill_call
from .runner import HarnessRunner
from .autopilot import HandoverRunner
from .handover_monitor import HandoverMonitor
from .loop import TAKEN_VLM_FRAMES, LoopRunner, OperatorConsole
from .rearm_monitor import RearmMonitor
from .planner import PlanRefused, plan_file, plan_instruction
from .task import MIN_STOP_MARGIN_S, OperatorChoices, run_task


def _vlm_call(args, profile):
    api = OpenAI(
        api_key=args.vlm_api_key
        or os.environ.get("VLM_API_KEY")
        or os.environ.get("GENON_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "local",
        base_url=args.vlm_base_url,
        timeout=profile.limits.monitor_deadline_s,
        max_retries=0,
    )

    extra = (
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        if getattr(args, "vlm_no_thinking", False)
        else {}
    )

    def vlm_call(system, content):
        response = chat_create(
            api,
            model=args.vlm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            temperature=0.0,
            **extra,
        )
        return response.choices[0].message.content

    return vlm_call


def main(argv=None):
    parser = argparse.ArgumentParser(description="Unitree G1 skill harness")
    parser.add_argument(
        "--profile", type=Path, default=Path("configs/g1/workstation.yaml")
    )
    parser.add_argument("--endpoint", default="ipc:///tmp/volo-g1-harness.sock")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("skills")
    sub.add_parser("status")
    observe = sub.add_parser("observe")
    observe.add_argument("--output", required=True, type=Path)
    run = sub.add_parser("run")
    run.add_argument("--skill", required=True)
    execute = sub.add_parser("execute")
    execute.add_argument("--plan-file", required=True, type=Path)
    verdict = sub.add_parser("verdict")
    verdict.add_argument("--session-dir", required=True, type=Path)
    autopilot = sub.add_parser("autopilot")
    autopilot.add_argument("--max-cycles", type=int)
    plan = sub.add_parser("plan", help="print the skill plan for an instruction; no robot RPC")
    task = sub.add_parser("task", help="plan an instruction and run it with operator confirm, retry and recheck")
    for p in (plan, task):
        p.add_argument("--instruction", required=True)
        p.add_argument("--vlm-base-url", required=True)
        p.add_argument("--vlm-model", required=True)
        p.add_argument("--vlm-api-key")
        p.add_argument("--vlm-no-thinking", action="store_true", help="ask a reasoning server to skip thinking")
    task.add_argument("--evidence-dir", type=Path, default=Path("results/g1-harness"))
    task.add_argument("--stop-margin-s", type=float, default=5.0)
    loop = sub.add_parser("loop", help="run the autonomous handover loop (operator console: Enter)")
    loop.add_argument("--session-dir", required=True, type=Path,
                      help="lerobot eval session directory shared with the native harness and the verdict console")
    loop.add_argument("--trials", required=True, type=int,
                      help="trials to record in this session (redo verdicts add one back)")
    loop.add_argument("--vlm-base-url", required=True,
                      help="OpenAI-compatible endpoint of the re-arm VLM, e.g. http://WORKSTATION:8000/v1")
    loop.add_argument("--vlm-model", required=True, help="model name served at --vlm-base-url")
    loop.add_argument("--vlm-api-key", help="API key (default: VLM_API_KEY/GENON_API_KEY/OPENAI_API_KEY or 'local')")
    loop.add_argument("--taken-vlm-frames", type=int, default=TAKEN_VLM_FRAMES,
                      help="VLM 'hand empty' answers in a row, one check per second, that end 'bottle taken?' "
                           "(0: log only, the default; 3 for tests only, see R30)")
    loop.add_argument("--no-confirm-paths", action="store_true",
                      help='drop the "raise?" and "lower?" gates; for unattended runs only, after the supervised '
                           "session")
    for p in (run, execute, autopilot):
        p.add_argument("--vlm-model")
        p.add_argument("--vlm-base-url")
        p.add_argument("--vlm-api-key")
        p.add_argument("--evidence-dir", type=Path, default=Path("results/g1-harness"))
        p.add_argument("--locomotion", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "verdict":  # stdin only: no profile, no robot
        import sys

        from .verdict import run_console

        try:
            run_console(args.session_dir, sys.stdin)
        except KeyboardInterrupt:
            pass
        return 0
    try:
        profile = load_profile(args.profile)
        if args.command == "skills":
            print(
                json.dumps(
                    dict(
                        manipulation=[asdict(s) for s in profile.skills.values()],
                        procedural=[
                            "observe",
                            "pause_manipulation",
                            "cancel",
                            "reset_standing",
                        ],
                        locomotion_requires_opt_in=["walk_for", "turn_by"],
                        checkpoint_expected=profile.checkpoint,
                    )
                )
            )
            return 0

        def factory():
            return G1Client(args.endpoint, profile.limits.rpc_timeout_s)

        if args.command in {"status", "observe"}:
            client = factory()
            try:
                result = (
                    client.get_status()
                    if args.command == "status"
                    else client.observe()
                )
                if args.command == "observe":
                    from PIL import Image

                    Image.fromarray(decode_image(result)).save(args.output)
                    print(
                        json.dumps(
                            {
                                "frame_id": result.frame_id,
                                "output": str(args.output),
                                "age_s": result.age_s,
                            }
                        )
                    )
                else:
                    print(json.dumps(asdict(result)))
            finally:
                client.close()
            return 0
        if args.command in {"plan", "task"}:
            vlm_call = _vlm_call(args, profile)
            if args.command == "plan":
                try:
                    calls = plan_instruction(args.instruction, profile, vlm_call)
                except PlanRefused as exc:
                    print(json.dumps({"refused": str(exc)}))
                    return 2
                print(json.dumps({"plan": plan_file(calls)}))
                return 0
            m = args.stop_margin_s
            if not (math.isfinite(m) and MIN_STOP_MARGIN_S <= m < profile.limits.manipulation_deadline_s):
                raise ValueError(
                    f"--stop-margin-s must be in [{MIN_STOP_MARGIN_S}, manipulation_deadline_s)"
                )
            monitor = G1CompletionMonitor(
                next(iter(profile.skills.values())), vlm_call, time.monotonic, profile.limits
            )
            result = run_task(
                args.instruction, profile, factory, vlm_call, monitor,
                args.evidence_dir, OperatorChoices(), m,
            )
            print(json.dumps(asdict(result), default=str))
            return {"completed": 0, "refused": 2}.get(result.outcome, 1)
        if args.command == "loop":
            if args.trials < 1:
                raise ValueError("--trials must be positive")
            monitor = RearmMonitor(_vlm_call(args, profile), time.monotonic, profile.limits)
            console = OperatorConsole()
            try:
                result = LoopRunner(
                    profile, factory, monitor, args.session_dir, args.trials, console,
                    confirm_paths=not args.no_confirm_paths, taken_vlm_frames=args.taken_vlm_frames,
                ).run()
            finally:
                console.close()
            print(json.dumps(asdict(result), default=str))
            return 0 if result.outcome == "completed" else 1
        if args.command == "autopilot":
            h = profile.handover
            if (
                h is None
                or not h.checkpoint_verified
                or not h.ready_pose_reviewed
                or args.locomotion
            ):
                raise ValueError("Verified stationary handover profile required")
            if args.max_cycles is not None and args.max_cycles < 1:
                raise ValueError("max_cycles must be positive")
            calls = [SkillCall(h.skill_id, {})]
        elif args.command == "run":
            calls = [SkillCall(args.skill, {})]
        else:
            data = json.loads(args.plan_file.read_text())
            if (
                not isinstance(data, dict)
                or data.keys() != {"version", "skills"}
                or type(data["version"]) is not int
                or data["version"] != 1
                or not isinstance(data["skills"], list)
            ):
                raise ValueError("Invalid sequence schema")
            calls = []
            for entry in data["skills"]:
                if not isinstance(entry, dict) or entry.keys() != {
                    "skill_id",
                    "params",
                }:
                    raise ValueError("Invalid sequence skill")
                calls.append(SkillCall(**entry))
        for call in calls:
            validate_skill_call(profile, call, locomotion_enabled=args.locomotion)
        manipulation = [c for c in calls if c.skill_id in profile.skills]
        monitor = None
        if manipulation:
            if (
                not args.vlm_model
                or not args.vlm_base_url
                or "YOUR_" in args.vlm_model
                or "YOUR_" in args.vlm_base_url
            ):
                raise ValueError("Manipulation requires --vlm-model and --vlm-base-url")
            vlm_call = _vlm_call(args, profile)
            monitor = (
                HandoverMonitor(vlm_call, time.monotonic, profile.limits, require_hand_state=True)
                if args.command == "autopilot"
                else G1CompletionMonitor(
                    profile.require_skill(manipulation[0].skill_id),
                    vlm_call,
                    time.monotonic,
                    profile.limits,
                )
            )
        runner_cls = HandoverRunner if args.command == "autopilot" else HarnessRunner
        runner = runner_cls(profile, factory, monitor, args.evidence_dir)
        runner.locomotion_enabled = args.locomotion
        result = (
            runner.run_autopilot(args.max_cycles)
            if args.command == "autopilot"
            else runner.run_sequence(calls)
        )
        print(json.dumps(asdict(result), default=str))
        return 0 if result.outcome == "completed" else 1
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
