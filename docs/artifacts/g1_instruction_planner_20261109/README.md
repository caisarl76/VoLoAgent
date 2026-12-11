# G1 instruction planner against a real VLM (definition of done, item 1)

- Date: 2026-11-10; base commit fadc07d plus the `--vlm-no-thinking` change committed with this README
- Prompt revision: rev0 for both runs (PLANNER_SYSTEM unchanged, no revisions needed)
- Endpoint: http://127.0.0.1:34002/v1 (SSH tunnel to the H100 container, vLLM with a reasoning parser), model `Qwen/Qwen3.6-27B`, temperature 0.0, client timeout 60 s
- Script: `planner_eval.py` (`--no-thinking` sends `extra_body={"chat_template_kwargs": {"enable_thinking": false}}`); `raw_reply` is the `content` string
- Final table: `planner_eval.jsonl` (thinking off). Thinking-on run: `planner_eval.thinking.jsonl`.
- Not :8301: the planner sends text only, and the image-only :8301 server (`qwen3-vl-4b`) rejects text-only requests with 400 "request has no image", so it cannot serve the planner. Evidence: `planner_eval.8301.jsonl` (11 transport errors).

## Pass condition (design, Definition of done item 1)

> every instruction naming one of the five objects, and every selected rephrasing, must give the correct plan (a refusal there is a failure);
> every untrained-object instruction must give a refusal.

A refusal row passes only if `refusal_kind == "model"` (the VLM itself replied `{"refuse": ...}`); transport/parse/shape refusals are errors.

## Results

| Run | Result | Max latency | Median latency | Rows over 10 s |
|---|---|---|---|---|
| thinking on | 11/11 pass, 0 errors | 28.31 s | 22.46 s | 11 of 11 |
| thinking off (`--no-thinking`) | 11/11 pass, 0 errors | 1.6 s | 1.53 s | 0 of 11 |

### Thinking off (final)

| Instruction | Expected | Outcome | Refusal kind | Latency s | Pass |
|---|---|---|---|---|---|
| throw the apple away | pick_apple | pick_apple plan | None | 1.6 | True |
| throw the cup away | pick_cup | pick_cup plan | None | 1.55 | True |
| throw the pill bottle away | pick_pill_bottle | pick_pill_bottle plan | None | 1.59 | True |
| throw the pill box away | pick_pill_box | pick_pill_box plan | None | 1.55 | True |
| throw the red bottle away | pick_red_bottle | pick_red_bottle plan | None | 1.55 | True |
| put the cup in the bin | pick_cup | pick_cup plan | None | 1.51 | True |
| get rid of the pill box | pick_pill_box | pick_pill_box plan | None | 1.53 | True |
| throw away the red bottle | pick_red_bottle | pick_red_bottle plan | None | 1.53 | True |
| please bin the apple | pick_apple | pick_apple plan | None | 1.51 | True |
| throw the banana away | refusal | refused | model | 0.3 | True |
| throw the phone away | refusal | refused | model | 0.33 | True |

### Thinking on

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

## Latency and the CLI

`cli._vlm_call` uses `monitor_deadline_s` (10 s) as its client timeout with `max_retries=0`. With thinking on, 11 of 11 rows exceeded 10 s, so the CLI would give transport refusals. With thinking off, 0 of 11 rows exceeded 10 s. Run the CLI with `--vlm-no-thinking` (on `plan` and `task` only; default behaviour of every command is unchanged) against this endpoint.

## Caveat

This trial measures the VLM's refusals on 11 instructions; it does not guarantee them. The code (accept_plan) only guarantees that any accepted plan has the fixed shape with a registered skill.
