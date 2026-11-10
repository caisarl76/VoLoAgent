"""Run plan_instruction against a real VLM for the fixed instruction list."""
import argparse
import json
import time
from pathlib import Path

from openai import OpenAI

from vlm_orchestrator.harness.g1.planner import PlanRefused, plan_instruction
from vlm_orchestrator.harness.g1.registry import load_profile
from vlm_orchestrator.vlm.api import chat_create

CASES = [
    ("throw the apple away", "pick_apple"),
    ("throw the cup away", "pick_cup"),
    ("throw the pill bottle away", "pick_pill_bottle"),
    ("throw the pill box away", "pick_pill_box"),
    ("throw the red bottle away", "pick_red_bottle"),
    ("put the cup in the bin", "pick_cup"),
    ("get rid of the pill box", "pick_pill_box"),
    ("throw away the red bottle", "pick_red_bottle"),
    ("please bin the apple", "pick_apple"),
    ("throw the banana away", "refusal"),
    ("throw the phone away", "refusal"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-base-url", required=True)
    ap.add_argument("--vlm-model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--profile", default="configs/g1/trash-subtasks.example.yaml")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()
    profile = load_profile(Path(args.profile))
    api = OpenAI(api_key="local", base_url=args.vlm_base_url, timeout=args.timeout, max_retries=0)
    captured = {}
    extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if args.no_thinking else {}

    def vlm_call(system, content):
        captured["raw"] = None
        r = chat_create(
            api, model=args.vlm_model, temperature=0.0, **extra,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        )
        captured["raw"] = r.choices[0].message.content
        return captured["raw"]

    rows = []
    for instruction, expected in CASES:
        captured.clear()
        kind = reason = None
        t0 = time.monotonic()
        try:
            outcome = [c.skill_id for c in plan_instruction(instruction, profile, vlm_call)]
            ok = len(outcome) == 4 and outcome[1] == expected
        except PlanRefused as exc:
            outcome, kind, reason = "refused", exc.kind, str(exc)
            ok = expected == "refusal" and kind == "model"
        latency = round(time.monotonic() - t0, 2)
        rows.append({"instruction": instruction, "expected": expected, "raw_reply": captured.get("raw"),
                     "outcome": outcome, "refusal_kind": kind, "reason": reason, "pass": ok, "latency_s": latency})
    Path(args.output).write_text("".join(json.dumps(r) + "\n" for r in rows))
    errors = sum(r["refusal_kind"] in ("transport", "parse", "shape") for r in rows)
    wrong = sum(not r["pass"] for r in rows) - errors
    print(f"{sum(r['pass'] for r in rows)}/{len(rows)} pass, {errors} errors, {wrong} wrong")


if __name__ == "__main__":
    main()
