from pathlib import Path

import pytest
import yaml

from vlm_orchestrator.harness.g1.registry import load_profile

PROFILE = Path(__file__).resolve().parents[1] / "configs/g1/trash-subtasks.example.yaml"
# pnp_trash_subtasks meta/tasks.jsonl; the policy only knows these exact strings.
TRAINED_PROMPTS = {
    "approach brown table",
    "pick the apple",
    "pick the cup",
    "pick the pill bottle",
    "pick the pill box",
    "pick the red bottle",
    "turn left and approach the trash bin",
    "turn right and approach the trash bin",
    "put it in to the trash bin",
}


def test_trash_profile_registers_exactly_the_trained_prompts():
    profile = load_profile(PROFILE)
    assert {s.prompt for s in profile.skills.values()} == TRAINED_PROMPTS
    # Every step before the last keeps its hand targets for the next skill.
    actions = {s.skill_id: s.completion_action for s in profile.skills.values()}
    assert actions.pop("put_in_trash_bin") == "reset_standing"
    assert set(actions.values()) == {"hold"}


WALK_SKILLS = {"approach_brown_table", "turn_left_approach_trash_bin", "turn_right_approach_trash_bin"}


def test_walk_skills_have_a_time_limit_and_vlm_timeout_is_resumable():
    profile = load_profile(PROFILE)
    limited = {s.skill_id: s.max_duration_s for s in profile.skills.values() if s.max_duration_s is not None}
    assert limited == dict.fromkeys(WALK_SKILLS, 15.0)
    lim = profile.limits
    assert lim.monitor_deadline_s + lim.camera_max_age_s < lim.decision_expiry_s


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True, "15"])
def test_bad_max_duration_is_refused(tmp_path, value):
    data = yaml.safe_load(PROFILE.read_text())
    data["skills"]["approach_brown_table"]["max_duration_s"] = value
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_profile(path)
