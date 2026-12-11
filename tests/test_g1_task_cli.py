import argparse
import io
import json

import pytest

from g1_native_fake import TRASH_PLAN, TRASH_YAML, NativeFake, trash_profile
from vlm_orchestrator.harness.g1 import cli

PLAN = json.dumps(
    {"version": 1, "skills": [{"skill_id": c.skill_id, "params": {}} for c in TRASH_PLAN]}
)
VLM = ["--vlm-model", "m", "--vlm-base-url", "http://x/v1"]


def setup(monkeypatch, reply, stdin="", deadline=120.0):
    fake = NativeFake(trash_profile(deadline))
    monkeypatch.setattr(cli, "_vlm_call", lambda args, profile: lambda system, content: reply)
    monkeypatch.setattr(cli, "G1Client", lambda *a: fake.client())
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    return fake


def run(cmd, tmp_path, *extra):
    return cli.main(
        ["--profile", str(TRASH_YAML), cmd, "--instruction", "put the apple in the bin", *VLM, *extra]
    )


def test_plan_command_prints_plan_without_rpc(monkeypatch, capsys, tmp_path):
    fake = setup(monkeypatch, PLAN)
    assert run("plan", tmp_path) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["plan"]["skills"][1]["skill_id"] == "pick_apple"
    assert fake.calls == []


def test_plan_command_refusal_exit_2(monkeypatch, capsys, tmp_path):
    fake = setup(monkeypatch, json.dumps({"refuse": "no pick skill for pear"}))
    assert run("plan", tmp_path) == 2
    assert json.loads(capsys.readouterr().out) == {"refused": "no pick skill for pear"}
    assert fake.calls == []


@pytest.mark.parametrize("margin", ["0", "0.001", "2.9", "nan", "inf", "-1", "120"])
def test_task_rejects_bad_stop_margin(monkeypatch, tmp_path, margin):
    fake = setup(monkeypatch, PLAN, "\n")
    with pytest.raises(SystemExit):
        run("task", tmp_path, "--evidence-dir", str(tmp_path), "--stop-margin-s", margin)
    assert fake.calls == []


def test_task_accepts_min_stop_margin(monkeypatch, tmp_path):
    setup(monkeypatch, PLAN, "q\n")
    assert run("task", tmp_path, "--evidence-dir", str(tmp_path), "--stop-margin-s", "3.0") == 1


def test_task_command_q_at_start_sends_nothing(monkeypatch, tmp_path):
    fake = setup(monkeypatch, PLAN, "q\n")
    assert run("task", tmp_path, "--evidence-dir", str(tmp_path)) == 1
    assert fake.calls == []


@pytest.mark.parametrize("flag", [False, True])
def test_vlm_no_thinking_sets_extra_body_only_when_asked(monkeypatch, flag):
    sent = {}

    def fake_chat_create(client, **kwargs):
        sent.update(kwargs)
        msg = type("M", (), {"content": "ok"})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    monkeypatch.setattr(cli, "chat_create", fake_chat_create)
    args = argparse.Namespace(vlm_base_url="http://x/v1", vlm_model="m", vlm_api_key=None)
    if flag:
        args.vlm_no_thinking = True
    cli._vlm_call(args, trash_profile())("sys", "usr")
    expected = {"chat_template_kwargs": {"enable_thinking": False}}
    assert sent.get("extra_body") == (expected if flag else None)
