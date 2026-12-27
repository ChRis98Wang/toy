"""Secondary CPU MuJoCo diagnostic for fixed versus freely moving toys.

One matched fan start under nominal physics. This is not Isaac Lab deploy-DR
evaluation. Both runs use the initial map for every teacher query, even after
objects move. Free toy states are used only for physics and measurement.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch

from qyro_t1.contacts import ToyEpisodes, toy_geometry_indices
from t1 import waypoints
from t1.course import scene_xml
from t1.domain import sub_seed
from t1.eth.rotations import quat_to_mat


def _mobile_xml(xml, toys, seed):
    """Append one free body per logical toy. Preserve all world-space poses."""
    root = ET.fromstring(xml)
    # The T1 home key only covers the original 21 coordinates. The rollout
    # sets them explicitly, leaving each free body at its compiled pose.
    for key in root.findall("keyframe"):
        root.remove(key)
    world = root.find("worldbody")
    geoms = {g.get("name"): g for g in world.findall("geom")}
    rng = random.Random(sub_seed(seed, "mobile-mass-v1"))
    for i, t in enumerate(toys):
        origin = np.array([t.x, t.y, .5 * t.h])
        name = f"toy_{i:03d}"
        body = ET.SubElement(world, "body", name=name, pos=" ".join(map(str, origin)))
        ET.SubElement(body, "freejoint")
        count = len(t.parts) or 1
        # A diagnostic mass prior, not a measured distribution. Compound
        # shapes split the total equally across their rigidly attached parts.
        mass = rng.uniform(.020, .120)
        for j in range(count):
            geom = geoms[name + (f"_{j}" if j else "")]
            world.remove(geom)
            key = "fromto" if "fromto" in geom.attrib else "pos"
            xyz = np.fromstring(geom.attrib[key], sep=" ").reshape(-1, 3) - origin
            geom.set(key, " ".join(map(str, xyz.ravel())))
            geom.set("mass", str(mass / count))
            body.append(geom)
    return ET.tostring(root, encoding="unicode")


def _state(data):
    """Match t1.sim.Simulator.state(), excluding all appended toy DOFs."""
    q = torch.tensor(data.qpos[:21], dtype=torch.float32)[None]
    v = torch.tensor(data.qvel[:20], dtype=torch.float32)[None]
    R = quat_to_mat(q[:, 3:7])
    return q[:, :3], R, v[:, :3], (R @ v[:, 3:6, None]).squeeze(-1), q[:, 7:], v[:, 6:]


def _peaks(data, model, ids, count):
    """Greatest single robot contact per logical toy in this physics tick."""
    peaks = np.zeros(count, dtype=np.float32)
    force = np.empty(6)
    for k, (a, b) in enumerate(data.contact.geom):
        if ids[a] < 0:
            a, b = b, a
        if ids[a] < 0 or ids[b] >= 0 or model.geom_bodyid[b] == 0:
            continue  # Exclude floor, robot self-contact and toy-to-toy contacts.
        mujoco.mj_contactForce(model, data, k, force)
        norm = np.linalg.norm(force[:3])
        if not np.isfinite(norm):
            raise RuntimeError("Non-finite contact force")
        peaks[ids[a]] = max(peaks[ids[a]], norm)
    return torch.from_numpy(peaks)[None]


@torch.no_grad()
def _rollout(xml, task, agent, seed, steps, cone, mobile):
    from t1 import robot, world_reference
    from t1.sim import DT, SUBSTEPS

    toys = task.toys
    if mobile:
        xml = _mobile_xml(xml, toys, seed)
    model = mujoco.MjModel.from_xml_string(xml)
    n = len(toys) if mobile else 0
    if ((model.nq, model.nv, model.nu) != (21 + 7*n, 20 + 6*n, 12)
            or tuple(model.joint(i).name for i in range(1, 15)) != robot.JOINT_NAMES
            or tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0]) != robot.ACTUATED_JOINT_NAMES):
        raise ValueError("Unexpected T1 control or state layout")
    model.opt.timestep = DT / SUBSTEPS
    model.opt.cone = (mujoco.mjtCone.mjCONE_ELLIPTIC if cone == "elliptic"
                      else mujoco.mjtCone.mjCONE_PYRAMIDAL)
    data = mujoco.MjData(model)
    data.qpos[:21] = robot.QPOS0
    ids = toy_geometry_indices(model, toys)
    episode = ToyEpisodes(1, "cpu", len(toys), model.opt.timestep)
    phase = torch.tensor([task.gait.start_phase + (seed % 2)*.5])
    prev = torch.zeros(1, 12)
    held = torch.zeros(1, 4, world_reference.WIDTH)
    data.ctrl[:] = task.gait.reference(phase)[0].numpy()
    mujoco.mj_forward(model, data)
    fan = dict(finish_lead_m=task.finish_lead_m, fan_fov_deg=task.fan_fov_deg)
    state = _state(data)
    route = waypoints.FanSampler(seed, True, "cpu", **fan).initial(state)
    initial_route = route[0].tolist()
    end = "timeout" if steps == 900 else "truncated"
    peak_shift = np.zeros(n)
    initial_xy = data.qpos[21:].reshape(n, 7)[:, :2].copy()
    for step in range(steps):
        remaining = phase.new_tensor([18. - step*DT])
        # Nominal observations are undelayed, so the actor and the true-state
        # lock share a single plan as in Learner.act + Task.reward.
        held = world_reference.prepare(task, state, phase, held, route=route)
        obs = agent.proprio(state, prev, phase, remaining, route=route)
        correction = agent.policy(obs, agent._scan(state, obs, decision=held))
        action = world_reference.compose(task, state, phase, held, correction)[0]
        phase = task.advance(phase)
        prev = world_reference.limit_action(task, phase, action)
        ctrl = task.targets(phase, prev)[0].numpy()
        if not np.isfinite(ctrl).all():
            raise RuntimeError("Non-finite T1 command")
        data.ctrl[:] = ctrl.clip(*model.actuator_ctrlrange.T)
        episode.begin_step()
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
            if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"MuJoCo warning or non-finite state at step {step}")
            peaks = _peaks(data, model, ids, len(toys))
            episode.observe_peaks(peaks.masked_fill(peaks <= .5, 0.))
            xy = data.qpos[21:].reshape(n, 7)[:, :2]
            peak_shift = np.maximum(peak_shift, np.linalg.norm(xy - initial_xy, axis=-1))
        after = _state(data)
        episode.finish_step(after[0][:, 0] - state[0][:, 0])
        route = waypoints.advance(route, after, **fan)
        state = after
        x, y, z = state[0][0]
        if z < .205 or state[1][0, 2, 2] < .62:
            end = "fall"
        elif abs(y) > task.half_width - .14 or x < -.3:
            end = "outside"
        elif x > waypoints.GOAL_X:
            end = "goal"
        else:
            continue
        break
    events, peak = episode.events.item(), episode.peak.item()
    return dict(outcome=end, steps=step+1, initial_route=initial_route, dx_m=episode.dx.item(),
                events=events, peak_force_n=peak, light_pass=end == "goal" and events <= 2 and peak <= 60.,
                moved_over_1cm=int((peak_shift > .01).sum()), max_xy_shift_m=float(peak_shift.max(initial=0)),
                masses_kg=[float(model.body(f"toy_{i:03d}").mass[0]) for i in range(n)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--toys", type=int, required=True)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--toy-shapes", choices=("rich", "varied", "unseen"), default="varied")
    parser.add_argument("--teacher-v2", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not 1 <= args.toys <= 128 or not 1 <= args.steps <= 900 or args.out.exists():
        parser.error("Use 1–128 toys, 1–900 steps and an unused JSON output path")

    from t1 import robot
    from t1.gait import teacher_clock_matches
    from t1.learner import Learner
    from t1.task import Task
    from tools.teacher_rollout import _settings

    torch.set_num_threads(1)
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        ck = torch.load(f, map_location="cpu", weights_only=True)
    record = ck.get("record", {})
    # Validate the source checkpoint contract, not the backend of this replay.
    cfg = _settings(ck, 1, "cpu", "isaaclab", False, None, None, None,
                    finish_lead_m=record.get("finish_lead_m", .15), fan_fov_deg=record.get("fan_fov_deg", 112),
                    toy_shapes=args.toy_shapes, teacher_v2=args.teacher_v2)
    if (cfg.gait != "trot-precision" or not teacher_clock_matches(ck["task"])
            or cfg.waypoint_mode != "fan" or not cfg.continue_on_contact or cfg.limit_n != .5
            or ck["learner"].get("action_contract") != "world_ik_v1" or not ck["learner"].get("fpm_active")):
        raise ValueError("Requires a continuing fan Trot Precision teacher with learned scans")
    settings = dict(ck["task"], seed=args.seed, toys=args.toys, toy_shapes=args.toy_shapes,
                    teacher_v2=args.teacher_v2, dr_profile="off", waypoint_mode="fan",
                    finish_lead_m=cfg.finish_lead_m, fan_fov_deg=cfg.fan_fov_deg, adaptive_speed=cfg.adaptive_speed)
    task = Task("cpu", **settings)
    task.wheel_kd = ck["wheel_kd"]
    agent = Learner(task, "cpu", ck["hidden"])
    agent.load_state_dict(ck["learner"])
    agent.policy.eval()
    agent.fpm.eval()
    xml = scene_xml(robot.robot_xml(task.wheel_kd), task.toys)
    report = dict(backend="cpu-mujoco-nominal", dr_profile="off", map="initial_frozen",
                  iteration=ck["iteration"], sha256=digest, contact_cone=cfg.contact_cone,
                  seed=args.seed, toys=args.toys, toy_shapes=args.toy_shapes, teacher_v2=args.teacher_v2,
                  initial_phase=task.gait.start_phase + (args.seed % 2)*.5)
    for mobile in (False, True):
        report["mobile" if mobile else "fixed"] = _rollout(
            xml, task, agent, args.seed, args.steps, cfg.contact_cone, mobile)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(args.out)


if __name__ == "__main__":
    main()
