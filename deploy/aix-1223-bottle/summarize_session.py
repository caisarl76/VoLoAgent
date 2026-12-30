"""Summarize one G1 handover loop session: verdicts and delays, as a Markdown table.

    python summarize_session.py <session folder>      (the folder with trial_NNN_evidence.jsonl)
    python summarize_session.py --self-check

Verdicts come from results.jsonl (the T4 console). Without that file there is no success rate.
All times are differences on the PC2 clock, in seconds:
  seen->start   camera frame that first showed the placed bottle (start of the last unbroken run of
                "yes" re-arm answers) -> trial start
  episode       policy episode, wall_stop - wall_start (the definition of the earlier READMEs)
  seen->offer   that same frame -> episode end (the robot holds the bottle out)
  offer->taken  episode end -> take confirmed (this includes the time the person needs)
"""
import glob
import json
import os
import statistics
import sys


def load_trials(session):
    verdicts = {}
    path = os.path.join(session, "results.jsonl")
    if os.path.exists(path):
        for line in open(path):
            row = json.loads(line)
            verdicts[row["trial"]] = row  # a redo ('r') appends a new line; the last one counts
    trials = []
    for path in sorted(glob.glob(os.path.join(session, "trial_*_evidence.jsonl"))):
        events = [json.loads(line) for line in open(path)]
        first = {}
        for event in events:
            first.setdefault(event["kind"], event)
        if "trial_start" not in first:
            continue
        number = int(os.path.basename(path)[6:9])
        seen = None
        for event in events:
            if event["kind"] == "rearm_decision" and event["wall"] < first["trial_start"]["wall"]:
                if event.get("outcome") != "yes":
                    seen = None
                elif seen is None:
                    seen = float(event["frame_id"].rsplit(":", 1)[1])
        row = verdicts.get(number, {})
        end = first.get("trial_end")
        taken = first.get("taken_confirmed")
        episode = row["wall_stop"] - row["wall_start"] if "wall_stop" in row else npz_episode(session, number)
        trials.append({
            "trial": number,
            "verdict": row.get("verdict", "-") + (f" ({row['reason']})" if row.get("reason") else ""),
            "end": end["reason"] if end else "-",
            "seen->start": first["trial_start"]["wall"] - seen if seen else None,
            "episode": episode,
            "seen->offer": end["wall"] - seen if end and seen else None,
            "offer->taken": taken["wall"] - end["wall"] if taken and end else None,
            "taken by": taken["by"] if taken else "-",
        })
    return trials, bool(verdicts)


def npz_episode(session, number):
    path = os.path.join(session, f"trial_{number:03d}.npz")
    try:
        import numpy as np
        with np.load(path, allow_pickle=True) as data:
            return float(data["wall_stop"] - data["wall_start"])
    except Exception:
        return None


DELAYS = ["seen->start", "episode", "seen->offer", "offer->taken"]


def report(session):
    trials, scored = load_trials(session)
    fmt = lambda v: "-" if v is None else f"{v:.1f}" if isinstance(v, float) else str(v)
    columns = ["trial", "verdict", "end", *DELAYS, "taken by"]
    lines = [f"Session `{os.path.basename(os.path.normpath(session))}`: {len(trials)} trials", ""]
    if scored:
        wins = sum(t["verdict"] == "success" for t in trials)
        lines.append(f"**Success: {wins}/{len(trials)}** (operator verdicts)")
    else:
        lines.append("**No results.jsonl: nothing was scored, so there is no success rate.**")
    complete = sum(t["end"] == "handover complete" for t in trials)
    lines += [f"Episode end \"handover complete\": {complete}/{len(trials)} (detector report, not a verdict)", "",
              "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(t[c]) for c in columns) + " |" for t in trials]
    lines += ["", "| delay (s) | n | median | min | max |", "|---|---|---|---|---|"]
    for name in DELAYS:
        # Delays describe completed handovers; scored sessions count successes only.
        values = [t[name] for t in trials if t[name] is not None and t["end"] == "handover complete"
                  and (not scored or t["verdict"] == "success")]
        if values:
            lines.append(f"| {name} | {len(values)} | {statistics.median(values):.1f} | {min(values):.1f} | {max(values):.1f} |")
    return "\n".join(lines)


def self_check():
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        def write(name, rows):
            with open(os.path.join(folder, name), "w") as handle:
                handle.writelines(json.dumps(row) + "\n" for row in rows)
        decision = lambda wall, outcome, frame: {"kind": "rearm_decision", "wall": wall, "outcome": outcome, "frame_id": f"x:{frame}"}
        # Trial 0: yes, no, yes, yes -> "seen" is the frame of the first yes after the no (102.0).
        write("trial_000_evidence.jsonl", [
            decision(100.5, "yes", 100.0), decision(101.5, "no", 101.0), decision(102.5, "yes", 102.0),
            decision(103.5, "yes", 103.0), {"kind": "trial_start", "wall": 104.0},
            {"kind": "trial_end", "wall": 114.0, "reason": "handover complete"},
            {"kind": "taken_confirmed", "wall": 117.0, "by": "torque"}])
        write("trial_001_evidence.jsonl", [
            decision(120.5, "yes", 120.0), {"kind": "trial_start", "wall": 121.0},
            {"kind": "trial_end", "wall": 127.0, "reason": "operator stop"}])
        write("trial_002_evidence.jsonl", [{"kind": "session_end", "wall": 130.0}])
        write("results.jsonl", [
            {"trial": 0, "verdict": "success", "reason": "", "wall_start": 106.0, "wall_stop": 114.0},
            {"trial": 1, "verdict": "failure", "reason": "dropped", "wall_start": 122.0, "wall_stop": 127.0}])
        trials, scored = load_trials(folder)
        assert scored and len(trials) == 2, trials
        first = trials[0]
        assert (first["seen->start"], first["episode"], first["seen->offer"], first["offer->taken"]) == (2.0, 8.0, 12.0, 3.0), first
        assert trials[1]["verdict"] == "failure (dropped)" and trials[1]["offer->taken"] is None, trials[1]
        text = report(folder)
        assert "**Success: 1/2**" in text and "| episode | 1 | 8.0 | 8.0 | 8.0 |" in text, text
    print("self-check PASS")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    self_check() if sys.argv[1] == "--self-check" else print(report(sys.argv[1]))
