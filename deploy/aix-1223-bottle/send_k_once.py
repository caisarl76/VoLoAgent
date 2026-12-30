"""Send 'k' to the G1 harness key port only if the harness says the controller is not running.

The harness 'k' is a toggle. A second 'k' outside the loop sends command stop=true, and the
SONIC deploy exits into damping (the robot can sink or fall). This sender refuses in that case.
It also refuses when the harness does not answer: no answer is never read as "not running".

Run on PC2 from the loop folder (the script comes over stdin from the workstation):
    ssh pc2_222 'cd <loop folder> && PYTHONPATH=$PWD <venv>/bin/python -u -' < send_k_once.py
Self-check without a robot:
    python send_k_once.py --self-check
"""
import json
import subprocess
import sys
import threading
import time

import zmq

STATUS_CMD = [sys.executable, "-m", "vlm_orchestrator.harness.g1.cli", "--profile", "session-profile.yaml",
              "--endpoint", "ipc:///tmp/volo-g1-harness.sock", "status"]


def controller_running(status_cmd):
    """True or False from the harness status; None when it does not answer."""
    try:
        out = subprocess.run(status_cmd, capture_output=True, text=True, timeout=15).stdout
        return bool(json.loads(out.strip().splitlines()[-1])["controller_running"])
    except Exception:
        return None


def send_k_once(port=5580, status_cmd=STATUS_CMD, subscribe_wait_s=120, status_wait_s=60):
    sock = zmq.Context.instance().socket(zmq.XPUB)
    sock.bind(f"tcp://127.0.0.1:{port}")
    try:
        print("waiting for T2 to subscribe to the key port...", flush=True)
        if not sock.poll(int(subscribe_wait_s * 1000)):
            return f"k NOT sent: no key subscriber in {subscribe_wait_s} s. Is T2 running?"
        sock.recv()
        deadline = time.monotonic() + status_wait_s
        while (running := controller_running(status_cmd)) is None and time.monotonic() < deadline:
            time.sleep(1)
        if running is None:
            return f"k NOT sent: the harness status did not answer in {status_wait_s} s. Check T2, then run this pane again."
        if running:
            return "k NOT sent: the controller is already running. A second k stops SONIC. Stop SONIC only with 'O' in the deploy terminal."
        sock.send_string("k")
        time.sleep(0.5)
        return "k sent"
    finally:
        sock.close(0)


def self_check():
    def case(port, status_json, status_wait_s=5):
        got = []

        def subscriber():
            sub = zmq.Context.instance().socket(zmq.SUB)
            sub.connect(f"tcp://127.0.0.1:{port}")
            sub.setsockopt_string(zmq.SUBSCRIBE, "")
            if sub.poll(status_wait_s * 1000 + 3000):
                got.append(sub.recv_string())
            sub.close(0)

        thread = threading.Thread(target=subscriber)
        thread.start()
        cmd = [sys.executable, "-c", f"print({status_json!r})"]
        result = send_k_once(port, cmd, subscribe_wait_s=5, status_wait_s=status_wait_s)
        thread.join()
        return result, got

    result, got = case(15580, '{"controller_running": false, "policy_ready": true}')
    assert result == "k sent" and got == ["k"], (result, got)
    result, got = case(15581, '{"controller_running": true, "policy_ready": true}')
    assert result.startswith("k NOT sent: the controller is already running") and got == [], (result, got)
    result, got = case(15582, "Traceback: no harness", status_wait_s=2)
    assert result.startswith("k NOT sent: the harness status did not answer") and got == [], (result, got)
    result = send_k_once(15583, ["true"], subscribe_wait_s=1)
    assert result.startswith("k NOT sent: no key subscriber"), result
    print("self-check PASS")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
    else:
        message = send_k_once()
        print(message, flush=True)
        sys.exit(0 if message == "k sent" else 1)
