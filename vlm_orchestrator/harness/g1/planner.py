"""Turn a named-object instruction into the validated four-skill trash plan with one VLM call."""

import json
from typing import Callable, Literal

from .contract import SkillCall
from .registry import G1Profile

# "{skills}" is replaced with the profile's skill ids and prompts.
PLANNER_SYSTEM = """You plan a robot's trash task from one instruction.
Registered skills (id: prompt):
{skills}

Reply with exactly one JSON object and nothing else:
{"version": 1, "skills": [{"skill_id": "approach_brown_table", "params": {}}, {"skill_id": "<pick skill for the named object>", "params": {}}, {"skill_id": "turn_left_approach_trash_bin", "params": {}}, {"skill_id": "put_in_trash_bin", "params": {}}]}
Use only a registered pick_* skill id for the object the instruction names.
If the named object has no pick skill, reply {"refuse": "<reason>"} instead."""


class PlanRefused(Exception):
    def __init__(self, reason: str, kind: Literal["model", "transport", "parse", "shape", "blank"]):
        super().__init__(reason)
        self.kind = kind


def parse_plan_reply(text: str) -> object:
    text = text.strip()
    if text.startswith("```") and text.endswith("```") and text.count("```") == 2:
        body = text[3:-3]
        text = body[4:] if body.startswith("json") else body
    try:
        return json.loads(text)
    except ValueError as exc:
        raise PlanRefused(f"planner reply is not one JSON object: {exc}", "parse") from exc


def accept_plan(data: object, profile: G1Profile) -> list[SkillCall]:
    def bad(why: str):
        return PlanRefused(f"planner plan rejected: {why}", "shape")

    if not isinstance(data, dict) or data.keys() != {"version", "skills"}:
        raise bad("expected exactly version and skills")
    if type(data["version"]) is not int or data["version"] != 1:
        raise bad("version must be 1")
    skills = data["skills"]
    if not isinstance(skills, list) or len(skills) != 4:
        raise bad("expected four skills")
    ids = []
    for entry in skills:
        if not isinstance(entry, dict) or entry.keys() != {"skill_id", "params"} or entry["params"] != {}:
            raise bad("each skill needs skill_id and empty params")
        ids.append(entry["skill_id"])
    picks = [s for s in profile.skills if s.startswith("pick_")]
    if (
        ids[0] != "approach_brown_table"
        or ids[1] not in picks
        or ids[2:] != ["turn_left_approach_trash_bin", "put_in_trash_bin"]
    ):
        raise bad(f"expected approach_brown_table, one of {picks}, turn_left_approach_trash_bin, put_in_trash_bin")
    return [SkillCall(i, {}) for i in ids]


def plan_instruction(
    instruction: str, profile: G1Profile, vlm_call: Callable[[str, str], str]
) -> list[SkillCall]:
    if not instruction.strip():
        raise PlanRefused("instruction is blank", "blank")
    listing = "\n".join(f"- {s.skill_id}: {s.prompt}" for s in profile.skills.values())
    try:
        reply = vlm_call(PLANNER_SYSTEM.replace("{skills}", listing), instruction)
    except Exception as exc:
        raise PlanRefused(f"planner VLM unavailable: {exc}", "transport") from exc
    if not isinstance(reply, str):
        raise PlanRefused("planner reply is not text", "parse")
    data = parse_plan_reply(reply)
    if isinstance(data, dict) and data.keys() == {"refuse"} and isinstance(data["refuse"], str):
        raise PlanRefused(data["refuse"], "model")
    if not isinstance(data, dict):
        raise PlanRefused("planner reply is not one JSON object", "parse")
    return accept_plan(data, profile)


def plan_file(calls: list[SkillCall]) -> dict:
    return {"version": 1, "skills": [{"skill_id": c.skill_id, "params": dict(c.params)} for c in calls]}
