# G1 trash task: checks before and during the first robot run

The trash task (`task` command, `configs/g1/trash-subtasks.example.yaml`) has run only in simulation.
Do these checks before the first robot run, one skill at a time, before any full chain.

## Before the robot moves

1. Deploy a native build that accepts `max_duration_s` in skill entries
   (GR00T-WholeBodyControl PR #28). An older native refuses the trash profile.
2. Start Isaac-GR00T's PolicyServer for the trash checkpoint on port 15558 (not the LeRobot :5571 server).
   Confirm that native reaches it: `policy_ready` in the status, and the checkpoint path in the status
   matches the profile.
3. Confirm that `task` starts with the profile. It refuses the profile if
   `monitor_deadline_s + camera_max_age_s >= decision_expiry_s` (the trash profile uses 6 / 0.5 / 10).

## Time limits for the walking skills

`approach_brown_table`, `turn_left_approach_trash_bin` and `turn_right_approach_trash_bin` walk through the
VLA's motion tokens. Only `max_duration_s` bounds them, and only in time:

- It counts from the start of each attempt. Each Enter retry starts a new attempt and a new limit.
  Distance walked in earlier attempts stays.
- 15 s in the profile is a candidate. Before the first run, set each skill's value from the free space
  at the test site. Start shorter than 15 s.
- When the limit stops a skill, the console prints
  `skill time limit ... reached: check position and free space before retry (resumable)`.
  Check the robot's position and the free space before you press Enter. Press `q` if the space is not
  clear.

## Measure in the first single-skill test

For each walking skill, record:

- for an attempt that stops because it reaches `max_duration_s`, the delay from the limit to the pause
  request. In `events.jsonl`, match the `skill_start` event to the `request` event where `method` is
  `pause_manipulation` and `params.execution_id` matches the skill's `execution_id`. Calculate the delay
  in seconds as `request.at - (skill_start.started_at + max_duration_s)`, using the limit configured for
  that attempt. Leave out attempts that the VLM stopped first with a complete decision. Both times
  use one monotonic clock only when `task` runs on PC2 with the native harness;
- the time from the pause request (`pause_manipulation` in the session evidence) to the robot standing
  still;
- the distance the robot moves after the pause request;
- that the robot is `PAUSED` with the hands still closed, and that Enter resumes without a cancel.

Use these numbers to fix each skill's `max_duration_s` before running the full chain.
