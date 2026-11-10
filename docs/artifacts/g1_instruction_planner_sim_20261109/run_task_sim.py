"""Instruction-planner chain in the SONIC MuJoCo simulation (design "Definition of done" item 3).

SIMULATION FIXTURE ONLY: no props, no object interaction; it proves the chain, not the policy.

Usage (VoLoAgent root; the PolicyServer from serve_policy.sh already listening on :15558):
  PYTHONPATH=$PWD .worktrees/g1-autonomous-loop/.venv/bin/python \
      docs/artifacts/g1_instruction_planner_sim_20261109/run_task_sim.py --mode {probe,task} --output OUT

Stack (as g1_handover_20261026_autonomous_loop_sim/run_autonomous_loop.py and g1_harness_20261006/
bottle_mission_probe.py): task_sim_worker.py (default scene, rendered head camera as ego_view), the deploy built
from the native worktree on --dds-domain, and the native harness (run_vla_inference with the Isaac-GR00T client),
all loading trash-subtasks.sim.yaml. Snap EGL variables are stripped.

--mode probe: Step 3. Raw RPCs: claim, start approach_brown_table, pause_manipulation, confirmed PAUSED hold,
  release; then claim from that PAUSED state and start_manipulation (pick_apple) from it, pause, release.
--mode walk: walking measurement only (no VLM, no CLI). The same RPCs as the probe, but approach_brown_table and
  then turn_left_approach_trash_bin each run for WALK_RUN_S (the planner stop budget, 30 - 5 s) before the pause.
--mode task: Step 4. `cli task` as its own process; a scripted operator answers each prompt, in order, from
  ANSWERS after OPERATOR_DELAY_S. If the answers run out, stdin is closed (EOF ends the run).
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import pty
import signal
import socket
import subprocess
import threading
import time
import uuid

import zmq

from vlm_orchestrator.harness.g1.client import G1Client, RPCError
from vlm_orchestrator.harness.g1.registry import load_profile

ROOT = Path(__file__).resolve().parent
VOLO = ROOT.parents[2]
NATIVE = Path("/home/jihun/work/VoLoAgent/.worktrees/g1-loop-native")
ORIGIN = Path("/home/jihun/work/GR00T-WholeBodyControl")
ISAAC = Path("/home/jihun/work/Isaac-GR00T")  # client import only (same 2a08eec tree as the server's)
PROFILE = ROOT / "trash-subtasks.sim.yaml"
PY_VOLO = VOLO / ".worktrees/g1-autonomous-loop/.venv/bin/python"
PORTS = (11555, 11556, 11557, 11580)
INSTRUCTION = "throw the apple away"
VLM_BASE_URL, VLM_MODEL = "http://127.0.0.1:34002/v1", "Qwen/Qwen3.6-27B"
ANSWERS = ["", "", "d", "d", "d", "d", "d", "d"]  # start; retry at the first stop; d at every later stop
OPERATOR_DELAY_S = 3.0
TASK_TIMEOUT_S = 900.0
WALK_RUN_S = 25.0


def clean_env(gpu):
    env = {k: v for k, v in os.environ.items() if k != "__EGL_VENDOR_LIBRARY_DIRS"}
    env["LD_LIBRARY_PATH"] = ":".join(p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and "/snap/" not in p)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_GL="egl", PYTHONUNBUFFERED="1")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["probe", "task", "walk"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dds-domain", type=int, default=37)
    args = parser.parse_args()
    for port in PORTS:
        with socket.socket() as probe:  # SO_REUSEADDR as ZMQ: TIME_WAIT is fine, a listener is not
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 15558)) != 0:
            raise RuntimeError("PolicyServer is not listening on :15558 (start serve_policy.sh)")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = clean_env(args.gpu)
    profile = load_profile(PROFILE)
    endpoint = "ipc:///tmp/g1-planner-sim-" + uuid.uuid4().hex + ".sock"
    binary = NATIVE / "gear_sonic_deploy/target/release/g1_deploy_onnx_ref"
    git = lambda repo: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()  # noqa: E731
    result = dict(mode=args.mode, completed=False, profile=str(PROFILE), registry_sha256=profile.registry_sha256,
                  manipulation_deadline_s=profile.limits.manipulation_deadline_s, checkpoint=profile.checkpoint,
                  policy_endpoint=f"{profile.policy_host}:{profile.policy_port}", dds_domain=args.dds_domain,
                  gpu=args.gpu, endpoint=endpoint, vlm_base_url=VLM_BASE_URL, vlm_model=VLM_MODEL,
                  native_commit=git(NATIVE), volo_commit=git(VOLO), binary=str(binary),
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  rendered_head_camera=True, props=[], robot_connection=False)
    context = zmq.Context()
    keyboard = context.socket(zmq.PUB)
    keyboard.setsockopt(zmq.LINGER, 0)
    keyboard.bind("tcp://127.0.0.1:11580")
    master, slave = pty.openpty()
    processes, logs = {}, []
    events = (output / "driver-events.jsonl").open("x")
    lock = threading.Lock()

    def record(event, **fields):
        with lock:
            events.write(json.dumps(dict(at=time.monotonic(), wall=time.time(), event=event, **fields),
                                    default=str) + "\n")
            events.flush()

    def launch(command, name, stdin=None, stdout=None, cwd=NATIVE, extra_env=None):
        log = (output / (name + ".log")).open("x")
        logs.append(log)
        process = subprocess.Popen(command, cwd=cwd, stdin=stdin, stdout=stdout or log, stderr=log,
                                   start_new_session=True, env={**env, **(extra_env or {})},
                                   text=stdout is not None, bufsize=1 if stdout else -1)
        processes[name] = process
        record("launch", name=name, command=command, pid=process.pid)
        return process

    def wait_for(predicate, seconds, what):
        deadline = time.monotonic() + seconds
        while not predicate():
            dead = [n for n, p in processes.items() if p.poll() is not None and n != "task"]
            if dead:
                raise RuntimeError(f"{dead} exited while waiting for {what}; inspect logs")
            if time.monotonic() > deadline:
                raise TimeoutError(what)
            time.sleep(0.1)

    client = None
    try:
        policy = ORIGIN / "gear_sonic_deploy/policy/sonic_v1_1"
        launch([str(ORIGIN / ".venv_sim/bin/python"), str(ROOT / "task_sim_worker.py"), "--output", str(output),
                "--camera-port", "11555", "--dds-domain", str(args.dds_domain)], "mujoco",
               extra_env={"PYTHONPATH": str(NATIVE)})
        launch([str(binary), "lo", str(policy / "model_decoder.onnx"), str(ORIGIN / "gear_sonic_deploy/reference/example"),
                "--encoder-file", str(policy / "model_encoder.onnx"), "--planner-file",
                str(ORIGIN / "gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx"),
                "--obs-config", str(policy / "observation_config.yaml"), "--input-type", "zmq_manager",
                "--harness-planner-hold", "--output-type", "zmq", "--disable-crc-check",
                "--dds-domain", str(args.dds_domain), "--zmq-host", "127.0.0.1", "--zmq-port", "11556",
                "--zmq-out-port", "11557", "--logs-dir", str(output / "controller")], "sonic", slave)
        launch([str(NATIVE / ".venv/bin/python"), "-m", "gear_sonic.scripts.run_vla_inference",
                "--camera-host", "127.0.0.1", "--camera-port", "11555",
                "--state-zmq-host", "127.0.0.1", "--state-zmq-port", "11557",
                "--action-zmq-host", "127.0.0.1", "--action-zmq-port", "11556",
                "--keyboard-zmq-host", "127.0.0.1", "--keyboard-zmq-port", "11580",
                "--harness-endpoint", endpoint, "--harness-profile", str(PROFILE)], "native",
               extra_env={"PYTHONPATH": f"{NATIVE}:{ISAAC}"})
        wait_for(lambda: Path(endpoint[6:]).exists() and "Init Done" in (output / "sonic.log").read_text(),
                 120, "controller initialization")
        client = G1Client(endpoint)
        time.sleep(0.3)
        keyboard.send_string("k")
        record("keyboard", key="k")
        wait_for(lambda: (lambda s: s.controller_running and s.policy_ready and s.telemetry_age_s is not None
                          and s.telemetry_age_s < 0.5)(client.get_status()), 120, "controller running and policy ready")
        (output / "startup-request").touch()
        wait_for(lambda: (output / "startup-receipt.json").exists(), 10, "grounded startup")
        time.sleep(3.0)
        status = client.get_status()
        record("startup_done", status=asdict(status))
        if status.registry_sha256 != profile.registry_sha256:
            raise RuntimeError("native registry digest differs from the CLI's")
        result["status_before"] = asdict(status)
        (run_task if args.mode == "task" else run_probe)(output, endpoint, profile, client, record, launch, result,
                                                         args.mode)
        result["status_after"] = asdict(client.get_status())
        result["completed"] = True
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        record("error", error=result["error"])
    finally:
        (output / "stop-simulator").touch()
        if client is not None:
            client.close()
        for name in reversed(list(processes)):
            process = processes[name]
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT if name in ("native", "mujoco", "task") else signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        for log in logs:
            log.close()
        keyboard.close()
        context.term()
        os.close(master)
        os.close(slave)
        events.close()
        result["owned_process_pids"] = {name: p.pid for name, p in processes.items()}
        result["owned_process_exit_codes"] = {name: p.returncode for name, p in processes.items()}
        result["owned_processes_stopped"] = all(p.poll() is not None for p in processes.values())
        (output / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: result.get(k) for k in ("completed", "task_returncode", "probe", "error")}, indent=2,
                     default=str))
    return 0 if result.get("completed") else 1


def run_probe(output, endpoint, profile, client, record, launch, result, mode):
    """Step 3 on the real native code: claim and start_manipulation from a PAUSED hold."""
    limits = profile.limits
    steps = []

    def rpc(method, params, sid, lease=None):
        try:
            response = client.request(method, params, session_id=sid, lease_id=lease)
        except RPCError as exc:  # the client raises on an error response
            entry = dict(method=method, params=params, error=dict(code=exc.code, message=str(exc)), result=None)
            steps.append(entry)
            record("rpc", **entry)
            raise
        entry = dict(method=method, params=params, error=None,
                     result=asdict(response.result) if response.result is not None else None)
        steps.append(entry)
        record("rpc", **entry)
        return response.result

    def wait_hold(execution_id, seconds=limits.planner_deadline_s + 1.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            s = client.get_status()
            if (s.phase == "PAUSED" and s.execution_id == execution_id and s.hold_confirmed
                    and s.planner_reference_active is True and s.telemetry_age_s is not None
                    and s.telemetry_age_s <= limits.feedback_max_age_s):
                record("hold_confirmed", status=asdict(s))
                return s
            time.sleep(0.02)
        raise RuntimeError(f"no fresh PAUSED hold: {asdict(client.get_status())}")

    def session(skill, run_s):
        sid = uuid.uuid4().hex
        lease = rpc("claim_control", {"registry_sha256": profile.registry_sha256}, sid).lease_id
        stop = threading.Event()

        def beat():
            hb, n = G1Client(endpoint), 0
            try:
                while not stop.wait(limits.heartbeat_s):
                    n += 1
                    hb.request("heartbeat", {"sequence": n}, session_id=sid, lease_id=lease)
            finally:
                hb.close()

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + limits.policy_deadline_s
            while True:  # as the runner: a resumed start may answer NOT_READY briefly
                try:
                    execution = rpc("start_manipulation", {"skill_id": skill}, sid, lease)
                    break
                except RPCError as exc:
                    if exc.code != "NOT_READY" or time.monotonic() > deadline:
                        raise
                    time.sleep(0.05)
            time.sleep(run_s)
            record("before_pause", status=asdict(client.get_status()))
            paused = rpc("pause_manipulation", {"execution_id": execution.execution_id}, sid, lease)
            held = wait_hold(execution.execution_id)
            released = rpc("release_control", {}, sid, lease)
            return dict(skill=skill, execution=asdict(execution), paused=asdict(paused), held=asdict(held),
                        released_status=asdict(released))
        finally:
            stop.set()
            thread.join(1.0)

    walk = mode == "walk"
    first = session("approach_brown_table", WALK_RUN_S if walk else 4.0)
    after = client.get_status()
    record("between_sessions", status=asdict(after))
    second = session("turn_left_approach_trash_bin" if walk else "pick_apple", WALK_RUN_S if walk else 4.0)
    result["probe"] = dict(first=first, between=asdict(after), second=second,
                           claim_from_paused_accepted=True, start_from_paused_accepted=True)
    (output / "probe.json").write_text(json.dumps(dict(steps=steps, **result["probe"]), indent=2, default=str) + "\n")


def run_task(output, endpoint, profile, client, record, launch, result, mode):
    """Step 4: `cli task` with the scripted operator."""
    command = [str(PY_VOLO), "-u", "-m", "vlm_orchestrator.harness.g1.cli", "--profile", str(PROFILE),
               "--endpoint", endpoint, "task", "--instruction", INSTRUCTION, "--vlm-model", VLM_MODEL,
               "--vlm-base-url", VLM_BASE_URL, "--vlm-no-thinking", "--evidence-dir", str(output / "evidence")]
    task = launch(command, "task", stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=VOLO,
                  extra_env={"PYTHONPATH": str(VOLO)})
    watchdog = threading.Timer(TASK_TIMEOUT_S, lambda: task.poll() is None and os.killpg(task.pid, signal.SIGINT))
    watchdog.daemon = True
    watchdog.start()
    answers = list(ANSWERS)
    sent = []
    with (output / "task-stdout.log").open("x") as copy:
        for line in task.stdout:
            copy.write(line)
            copy.flush()
            text = line.rstrip("\n")
            record("console_line", line=text)
            if text.startswith(("Enter to start", "Enter to retry")):
                time.sleep(OPERATOR_DELAY_S)
                if answers:
                    answer = answers.pop(0)
                    task.stdin.write(answer + "\n")
                    task.stdin.flush()
                    sent.append(answer)
                    record("console_answer", prompt=text, answer=answer)
                else:
                    task.stdin.close()
                    record("console_eof", prompt=text)
    task.wait(timeout=30)
    watchdog.cancel()
    record("task_exit", returncode=task.returncode)
    result.update(task_returncode=task.returncode, operator_answers_sent=sent, operator_delay_s=OPERATOR_DELAY_S,
                  instruction=INSTRUCTION)


if __name__ == "__main__":
    raise SystemExit(main())
