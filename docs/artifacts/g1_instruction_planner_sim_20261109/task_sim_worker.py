"""Headless MuJoCo for the instruction-planner chain run: SONIC default scene, no props, rendered head camera.

SIMULATION FIXTURE ONLY. Trimmed from g1_handover_20261021_s10_loop_sim/loop_sim_worker.py:
- scene: the native default `scene_43dof.xml`, flattened (its single robot include inlined so the mesh paths
  resolve from the run folder) plus only the d435_head camera on torso_link (d435i_head.json of the s10 fixture);
- no box, bottle, person or grasp fixture;
- ground-truth.jsonl (20 Hz, host monotonic clock, same clock as the runner's events.jsonl): pelvis qpos,
  measured body/hand joints, the commanded hand targets, foot-floor contacts and fall resets.
"""
import argparse
import copy
import json
from pathlib import Path
import signal
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
from gear_sonic.scripts.run_sim_loop import SimWrapper
from gear_sonic.utils.mujoco_sim.base_sim import GEAR_SONIC_ROOT
from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig

ART = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ART / "g1_handover_20261021_s10_loop_sim")]
from scene_s10 import vector  # noqa: E402

sys.path.insert(0, "/home/jihun/work/.enpire-runtime/g1-bottle-sim-20261006")
from grounded_startup import apply_grounded_startup  # noqa: E402
from scene_fixture import configure_hand_order  # noqa: E402

CAMERA = json.loads((ART / "g1_handover_20261021_s10_loop_sim/d435i_head.json").read_text())


def build_scene(source, output):
    """The default scene with the robot include inlined and the D435 head camera on torso_link."""
    root = ET.parse(source).getroot()
    include = root.find("include")
    robot_file = source.parent / include.attrib["file"]
    root.remove(include)
    for element in reversed(list(ET.parse(robot_file).getroot())):
        element = copy.deepcopy(element)
        if element.tag == "compiler":
            element.set("meshdir", str((robot_file.parent / element.get("meshdir", "")).resolve()))
        root.insert(0, element)
    torso = next(b for b in root.iter("body") if b.get("name") == "torso_link")
    w, x, y, z = CAMERA["rot_wxyz"]  # as scene_s10.restyle_scene: camera looks along +x, up +z
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    right, up = rotation @ [0, -1, 0], rotation @ [0, 0, 1]
    fovy = np.degrees(2 * np.arctan(CAMERA["height"] / 2 / CAMERA["fy"]))
    ET.SubElement(torso, "camera", name="d435_head", pos=vector(CAMERA["pos"]), xyaxes=vector([*right, *up]),
                  fovy=f"{fovy:.4f}")
    output.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return dict(source_scene=str(source), robot=str(robot_file), fovy_deg=float(fovy), props=[])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-port", type=int, default=11555)
    parser.add_argument("--dds-domain", type=int, default=0)
    parser.add_argument("--deadline-s", type=float, default=1800.0)
    args = parser.parse_args()
    out = args.output
    config = SimLoopConfig(interface="sim", enable_onscreen=False, enable_offscreen=False,
                           enable_real_device=False, data_collection=False)
    wbc = config.load_wbc_yaml()
    assert wbc["INTERFACE"] == "lo" and wbc["DOMAIN_ID"] == 0
    wbc["DOMAIN_ID"] = args.dds_domain  # isolates this sim on lo; the deploy gets the same --dds-domain
    scene = build_scene(Path(GEAR_SONIC_ROOT) / wbc["ROBOT_SCENE"], out / "scene.xml")
    wbc["ROBOT_SCENE"], wbc["ENV_NAME"] = str(out / "scene.xml"), config.env_name
    sim = SimWrapper(instantiate_g1_robot_model(), config.env_name, wbc, onscreen=False, offscreen=False).sim
    env = sim.sim_env
    model, data = env.mj_model, env.mj_data
    mapping = configure_hand_order(env)
    env.camera_configs = {"ego_view": {"height": 480, "width": 640, "mjcf_name": "d435_head"}}
    env.init_renderers()
    env.start_image_publish_subprocess(camera_port=args.camera_port)
    state = dict(automatic_resets=0, startup_resets=0, physics_steps=0)
    applying_startup, sample_at = False, 0.0
    original_step, original_reset = env.sim_step, env.reset
    deadline = time.monotonic() + args.deadline_s

    def stop(*_):
        sim._running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def reset():
        state["startup_resets" if applying_startup else "automatic_resets"] += 1
        return original_reset()

    env.reset = reset
    bridge = sim.unitree_bridge
    with (out / "ground-truth.jsonl").open("x") as stream:
        def step():
            nonlocal applying_startup, sample_at
            if (out / "startup-request").exists() and state["startup_resets"] == 0:
                applying_startup = True
                try:
                    receipt = apply_grounded_startup(sim)
                finally:
                    applying_startup = False
                mujoco.mj_forward(model, data)
                (out / "startup-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            original_step()
            state["physics_steps"] += 1
            now = time.monotonic()
            if now >= sample_at:
                sample_at = now + 0.05
                feet = []
                for contact in data.contact[:data.ncon]:
                    ids = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
                    names = [model.body(i).name or "" for i in ids]
                    if 0 in ids and any("ankle" in n or "foot" in n for n in names):
                        feet.append(names[1 - ids.index(0)])
                stream.write(json.dumps(dict(
                    at=now, sim_time=float(data.time), pelvis_qpos=data.qpos[:7].tolist(),
                    body_q=env.obs["body_q"].tolist(), left_hand_q=env.obs["left_hand_q"].tolist(),
                    right_hand_q=env.obs["right_hand_q"].tolist(),
                    left_hand_target=[m.q for m in bridge.left_hand_cmd.motor_cmd],
                    right_hand_target=[m.q for m in bridge.right_hand_cmd.motor_cmd],
                    band_enabled=bool(env.elastic_band.enable), foot_floor_contacts=sorted(set(feet)), **state),
                    allow_nan=False) + "\n")
                stream.flush()
            if now >= deadline or (out / "stop-simulator").exists():
                stop()
        env.sim_step = step
        (out / "simulator-ready.json").write_text(json.dumps(dict(
            interface="lo", domain_id=args.dds_domain, hand_mapping=mapping, headless=True,
            mujoco_version=mujoco.__version__, scene=scene,
            camera=dict(name="d435_head", key="ego_view", port=args.camera_port, image_dt=env.image_dt)),
            indent=2) + "\n")
        try:
            sim.start()
        finally:
            sim.close()
            (out / "simulator-result.json").write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
