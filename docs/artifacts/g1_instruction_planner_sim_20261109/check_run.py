"""Pass list of brief Step 6 from a task run's evidence. Usage: python check_run.py RUN_DIR > RUN_DIR/checks.json

Clocks: the runner's events.jsonl `at`, the driver's driver-events.jsonl `at` and the simulator's ground-truth.jsonl
`at` are all host time.monotonic(); task.jsonl `t` is wall time (only its order is used).
"""
import json
import math
from pathlib import Path
import sys


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def near(truth, t):
    return min(truth, key=lambda r: abs(r["at"] - t))


def hands(r):  # measured Dex3 joints, left then right (native motor order)
    return r["left_hand_q"] + r["right_hand_q"]


def main(run):
    truth = rows(run / "ground-truth.jsonl")
    driver = rows(run / "driver-events.jsonl")
    task_dir = next(run.glob("evidence/task-*"))
    task = rows(task_dir / "task.jsonl")
    sessions = [Path(e["evidence_dir"]).name for e in task if e["event"] == "session"]
    logs = {s: rows(task_dir / s / "events.jsonl") for s in sessions}
    out = {}

    # 1. plan printed before the start prompt; nothing sent and nothing moved before the Enter
    lines = [e for e in driver if e["event"] == "console_line"]
    prompt = next(e for e in lines if e["line"].startswith("Enter to start"))
    answer = next(e for e in driver if e["event"] == "console_answer")
    first_request = min(e["at"] for e in logs[sessions[0]] if e["event"] == "request")
    still = [r for r in truth if prompt["at"] <= r["at"] <= answer["at"]]
    out["1_plan_then_enter"] = dict(
        plan_lines=[e["line"] for e in lines if e["at"] <= prompt["at"]],
        start_prompt_at=prompt["at"], enter_at=answer["at"], first_rpc_at=first_request,
        first_rpc_after_enter=first_request > answer["at"],
        pelvis_moved_while_waiting_m=round(math.dist(still[0]["pelvis_qpos"][:2], still[-1]["pelvis_qpos"][:2]), 4),
        hand_joints_changed_while_waiting_rad=round(max(abs(a - b) for a, b in zip(hands(still[0]), hands(still[-1]))), 4),
        pass_=first_request > answer["at"])

    # 2. skills started in order
    starts = [(e["at"], e["skill_id"], s) for s in sessions for e in logs[s] if e["event"] == "skill_start"]
    order = [k for _, k, _ in sorted(starts)]
    planned = json.loads((task_dir / "plan.json").read_text())["skills"]
    distinct = [k for i, k in enumerate(order) if i == 0 or order[i - 1] != k]
    out["2_skills_in_order"] = dict(skill_starts=order, plan=[p["skill_id"] for p in planned],
                                    pass_=distinct == [p["skill_id"] for p in planned])

    # 3. at least one Enter retry, followed by a session that starts the same skill again
    answers = [e["answer"] for e in task if e["event"] == "answer"]
    out["3_enter_retry"] = dict(answers=answers, retries=answers.count("retry"),
                                pass_=answers.count("retry") >= 1 and order[0] == order[1])

    # 4. every stop: pause_manipulation, a fresh confirmed PAUSED hold, hands kept, next session from that hold
    stops = []
    for n, s in enumerate(sessions):
        log = logs[s]
        start = next(e for e in log if e["event"] == "skill_start")
        pause = next((e for e in log if e["event"] == "request" and e["method"] == "pause_manipulation"), None)
        hold = next((e for e in log if e["event"] == "status" and e["phase"] == "PAUSED" and e["hold_confirmed"]
                     and e["execution_id"] == start["execution_id"]), None)
        check = next((e for e in log if e["event"] == "resume_check"), None)
        result = json.loads((task_dir / s / "result.json").read_text())
        entry = dict(session=s, skill=start["skill_id"], execution_id=start["execution_id"], reason=result["reason"],
                     pause_sent=pause is not None, paused_hold_confirmed=hold is not None,
                     resume_check_problem=check and check["problem"],
                     paused_execution=(result["paused"] or {}).get("execution_id"))
        if pause and hold:
            before, after = near(truth, pause["at"] - 0.05), near(truth, hold["at"] + 0.5)
            entry["hand_joint_change_pause_to_hold_rad"] = round(
                max(abs(a - b) for a, b in zip(hands(before), hands(after))), 4)
            entry["right_hand_q_before_pause"] = [round(v, 3) for v in before["right_hand_q"]]
            entry["right_hand_q_at_hold"] = [round(v, 3) for v in after["right_hand_q"]]
        if n + 1 < len(sessions):
            nxt = logs[sessions[n + 1]]
            seen = next(e for e in nxt if e["event"] == "status")
            nxt_start = next(e for e in nxt if e["event"] == "skill_start")
            entry["next_session_first_status"] = dict(phase=seen["phase"], execution_id=seen["execution_id"],
                                                      inference_epoch=seen["inference_epoch"],
                                                      hold_confirmed=seen["hold_confirmed"])
            entry["next_starts_from_this_hold"] = (seen["phase"] == "PAUSED" and seen["hold_confirmed"]
                                                   and seen["execution_id"] == start["execution_id"])
            if hold:
                entry["hand_joint_change_hold_to_next_start_rad"] = round(max(abs(a - b) for a, b in zip(
                    hands(near(truth, hold["at"] + 0.5)), hands(near(truth, nxt_start["started_at"] - 0.02)))), 4)
        entry["pass_"] = bool(entry["pause_sent"] and entry["paused_hold_confirmed"] and check
                              and check["problem"] is None and entry.get("next_starts_from_this_hold", True))
        stops.append(entry)
    rechecks = [e for e in task if e["event"] == "recheck"]
    out["4_paused_stops"] = dict(stops=stops, task_rechecks_ok=[e["ok"] for e in rechecks],
                                 pass_=all(e["pass_"] for e in stops) and all(e["ok"] for e in rechecks))

    # 5. no cancel and no INTERRUPTED anywhere
    cancels = [(s, e["at"]) for s in sessions for e in logs[s] if e["event"] == "request" and e["method"] == "cancel"]
    interrupted = [(s, e["at"]) for s in sessions for e in logs[s]
                   if e["event"] == "status" and e["phase"] in ("INTERRUPTED", "FAULT")]
    out["5_no_cancel_or_interrupted"] = dict(cancel_requests=cancels, interrupted_or_fault_status=interrupted,
                                             pass_=not cancels and not interrupted)
    out["task_result"] = json.loads((task_dir / "task.json").read_text())
    out["falls"] = dict(automatic_resets=truth[-1]["automatic_resets"],
                        pelvis_height_min_m=round(min(r["pelvis_qpos"][2] for r in truth if r["at"] >= prompt["at"]), 3))
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, default=str))
