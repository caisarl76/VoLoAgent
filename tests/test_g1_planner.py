import json
from pathlib import Path

import pytest

from vlm_orchestrator.harness.g1.planner import (
    PlanRefused,
    plan_file,
    plan_instruction,
)
from vlm_orchestrator.harness.g1.registry import load_profile

PROFILE = load_profile(Path("configs/g1/trash-subtasks.example.yaml"))


def _plan(*ids, **over):
    d = {"version": 1, "skills": [{"skill_id": i, "params": {}} for i in ids]}
    d.update(over)
    return d


APPLE = ("approach_brown_table", "pick_apple", "turn_left_approach_trash_bin", "put_in_trash_bin")
APPLE_JSON = json.dumps(_plan(*APPLE))


def _run(reply, instruction="throw the apple away"):
    seen = []

    def vlm(system, content):
        seen.append((system, content))
        if isinstance(reply, Exception):
            raise reply
        return reply

    return seen, lambda: plan_instruction(instruction, PROFILE, vlm)


def test_apple_instruction_gives_four_skill_plan():
    _, go = _run(APPLE_JSON)
    assert [c.skill_id for c in go()] == list(APPLE)


def test_fenced_json_reply_is_accepted():
    _, go = _run("```json\n" + APPLE_JSON + "\n```")
    assert [c.skill_id for c in go()] == list(APPLE)


def test_refuse_reply_raises_with_reason():
    _, go = _run('{"refuse": "no banana skill"}')
    with pytest.raises(PlanRefused, match="no banana skill") as e:
        go()
    assert e.value.kind == "model"


@pytest.mark.parametrize("reply", ["I cannot safely do this. " + APPLE_JSON, APPLE_JSON + " Hope this helps."])
def test_prose_around_valid_plan_is_refused(reply):
    _, go = _run(reply)
    with pytest.raises(PlanRefused) as e:
        go()
    assert e.value.kind == "parse"


@pytest.mark.parametrize(
    "reply,kind",
    [
        (json.dumps(_plan("approach_brown_table", "pick_apple", "turn_right_approach_trash_bin", "put_in_trash_bin")), "shape"),
        (json.dumps(_plan(*APPLE[:3])), "shape"),
        (json.dumps(_plan(*APPLE, "put_in_trash_bin")), "shape"),
        (json.dumps(_plan("pick_apple", "approach_brown_table", *APPLE[2:])), "shape"),
        (json.dumps(_plan("approach_brown_table", "pick_banana", *APPLE[2:])), "shape"),
        (json.dumps({**_plan(*APPLE), "skills": [{"skill_id": i, "params": {"x": 1} if i == "pick_apple" else {}} for i in APPLE]}), "shape"),
        (json.dumps(_plan(*APPLE, note="hi")), "shape"),
        (json.dumps(_plan(*APPLE, version=2)), "shape"),
        ("sorry, no plan", "parse"),
        ("[]", "parse"),
    ],
)
def test_rejects_wrong_shapes(reply, kind):
    _, go = _run(reply)
    with pytest.raises(PlanRefused) as e:
        go()
    assert e.value.kind == kind


def test_vlm_exception_is_refusal():
    _, go = _run(OSError("connection refused"))
    with pytest.raises(PlanRefused, match="connection refused") as e:
        go()
    assert e.value.kind == "transport"


def test_blank_instruction_refused_without_vlm_call():
    seen, go = _run(APPLE_JSON, instruction="   ")
    with pytest.raises(PlanRefused) as e:
        go()
    assert e.value.kind == "blank"
    assert seen == []


def test_prompt_lists_registered_skills():
    seen, go = _run(APPLE_JSON)
    go()
    system, content = seen[0]
    assert "{skills}" not in system and content == "throw the apple away"
    for s in PROFILE.skills.values():
        assert s.skill_id in system and s.prompt in system


def test_plan_file_round_trips_through_execute_schema():
    _, go = _run(APPLE_JSON)
    assert plan_file(go()) == _plan(*APPLE)
