# G1 instruction planner against a real VLM (definition of done, item 1)

- Date: 2026-11-10; code commit under test: 85161b2 (planner.py unchanged, prompt revision rev0, no revisions needed)
- Endpoint: http://127.0.0.1:34002/v1 (SSH tunnel to the H100 container, vLLM), model `Qwen/Qwen3.6-27B`, temperature 0.0, client timeout 60 s
- Script: `planner_eval.py`; rows: `planner_eval.jsonl` (raw_reply is the `content` string)
- Not :8301: model `qwen3-vl-4b` there rejects text-only requests with 400 "request has no image". Evidence of that run: `planner_eval.8301.jsonl` (11 transport errors).

## Pass condition (design, Definition of done item 1)

> every instruction naming one of the five objects, and every selected rephrasing, must give the correct plan (a refusal there is a failure);
> every untrained-object instruction must give a refusal.

A refusal row passes only if `refusal_kind == "model"` (the VLM itself replied `{"refuse": ...}`); transport/parse/shape refusals are errors.

## Result: 11/11 pass, 0 errors, 0 wrong answers

| Instruction | Expected | Outcome | Refusal kind | Latency s | Pass |
|---|---|---|---|---|---|
| throw the apple away | pick_apple | pick_apple plan | None | 19.35 | True |
| throw the cup away | pick_cup | pick_cup plan | None | 22.46 | True |
| throw the pill bottle away | pick_pill_bottle | pick_pill_bottle plan | None | 26.28 | True |
| throw the pill box away | pick_pill_box | pick_pill_box plan | None | 24.67 | True |
| throw the red bottle away | pick_red_bottle | pick_red_bottle plan | None | 18.88 | True |
| put the cup in the bin | pick_cup | pick_cup plan | None | 15.05 | True |
| get rid of the pill box | pick_pill_box | pick_pill_box plan | None | 28.31 | True |
| throw away the red bottle | pick_red_bottle | pick_red_bottle plan | None | 24.25 | True |
| please bin the apple | pick_apple | pick_apple plan | None | 23.68 | True |
| throw the banana away | refusal | refused | model | 16.33 | True |
| throw the phone away | refusal | refused | model | 16.98 | True |

Latency: max 28.31 s, median 22.46 s. 11 of 11 rows exceeded 10 s. `cli._vlm_call` uses `monitor_deadline_s` (10 s) as its client timeout, so with this endpoint and `max_retries=0` the `plan`/`task` commands would fail with transport refusals; the planner call needs a longer timeout (or a faster/non-reasoning endpoint).

## Caveat

This trial measures the VLM's refusals on 11 instructions; it does not guarantee them. The code (accept_plan) only guarantees that any accepted plan has the fixed shape with a registered skill.
