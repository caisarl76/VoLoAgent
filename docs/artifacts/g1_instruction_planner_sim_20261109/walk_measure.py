"""Walking of the VLA walking skills, from the simulator's pelvis ground truth (brief Step 5).

Usage: python walk_measure.py RUN_DIR      (RUN_DIR = runs/<run>, with ground-truth.jsonl and evidence/task-*/,
or a --mode walk run, whose spans come from driver-events.jsonl: start_manipulation's started_at to hold_confirmed)

Each execution of approach_brown_table / turn_left_approach_trash_bin spans from its native start (`skill_start`
started_at) to the first confirmed PAUSED hold after it (`status` phase PAUSED, hold_confirmed) in the session's
events.jsonl. Both files use the host monotonic clock. For each span it reports the pelvis path length and net
displacement in the floor plane, the pelvis yaw change (unwrapped, net, plus the total turned left (+) and right
(-) separately, because a net change hides spinning) and the duration; `drift_after_hold` is the
pelvis displacement from the hold to the next skill start (or the run's last sample).
"""
import json
import math
from pathlib import Path
import sys

WALKING = ("approach_brown_table", "turn_left_approach_trash_bin")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def yaw(q):
    w, x, y, z = q[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def window(truth, start, end):
    return [r for r in truth if start <= r["at"] <= end]


def measure(samples):
    path, left, right = 0.0, 0.0, 0.0
    for a, b in zip(samples, samples[1:]):
        path += math.dist(a["pelvis_qpos"][:2], b["pelvis_qpos"][:2])
        step = math.remainder(yaw(b["pelvis_qpos"]) - yaw(a["pelvis_qpos"]), math.tau)  # 20 Hz: |step| << pi
        left, right = left + max(step, 0.0), right + min(step, 0.0)
    first, last = samples[0]["pelvis_qpos"], samples[-1]["pelvis_qpos"]
    return dict(path_m=round(path, 3), net_m=round(math.dist(first[:2], last[:2]), 3),
                yaw_change_deg=round(math.degrees(left + right), 1), yaw_turned_left_deg=round(math.degrees(left), 1),
                yaw_turned_right_deg=round(math.degrees(right), 1), samples=len(samples))


def executions(run):
    found = []
    for events in sorted(run.glob("evidence/task-*/*/events.jsonl")):
        log = rows(events)
        for i, e in enumerate(log):
            if e["event"] != "skill_start":
                continue
            hold = next((x["at"] for x in log[i:] if x["event"] == "status" and x["phase"] == "PAUSED"
                         and x["hold_confirmed"] and x["execution_id"] == e["execution_id"]), None)
            found.append(dict(skill=e["skill_id"], execution_id=e["execution_id"], session=events.parent.name,
                              start=e["started_at"], hold=hold))
    driver = run / "driver-events.jsonl"  # --mode walk: raw RPCs, no runner events
    if not found and driver.exists():
        log = rows(driver)
        for i, e in enumerate(log):
            if e["event"] == "rpc" and e["method"] == "start_manipulation" and e["result"]:
                x = e["result"]
                hold = next((h["at"] for h in log[i:] if h["event"] == "hold_confirmed"
                             and h["status"]["execution_id"] == x["execution_id"]), None)
                found.append(dict(skill=x["skill_id"], execution_id=x["execution_id"], session="driver",
                                  start=x["started_at"], hold=hold))
    return sorted(found, key=lambda x: x["start"])


def main(run):
    truth = rows(run / "ground-truth.jsonl")
    runs = executions(run)
    table = []
    for n, x in enumerate(runs):
        if x["skill"] not in WALKING or x["hold"] is None:
            continue
        span = window(truth, x["start"], x["hold"])
        after_end = runs[n + 1]["start"] if n + 1 < len(runs) else truth[-1]["at"]
        after = window(truth, x["hold"], after_end)
        table.append(dict(skill=x["skill"], session=x["session"], execution_id=x["execution_id"],
                          duration_s=round(x["hold"] - x["start"], 2), **measure(span),
                          drift_after_hold_m=round(measure(after)["net_m"], 3) if len(after) > 1 else None,
                          start_xy=[round(v, 3) for v in span[0]["pelvis_qpos"][:2]],
                          end_xy=[round(v, 3) for v in span[-1]["pelvis_qpos"][:2]],
                          height_min_m=round(min(r["pelvis_qpos"][2] for r in span), 3),
                          automatic_resets=span[-1]["automatic_resets"]))
    return table


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
