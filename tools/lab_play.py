"""Run one live Toy teacher on Isaac Lab 3.1. The passive window never steps physics."""

import argparse
from collections import deque
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import teacher_rollout as teacher
from .eval_teacher import FEET, step_budget


HELP = "Space run/pause    Right step    R reset    V camera    W waypoint    M foot targets    F foot scans"


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", "--teacher", type=Path, required=True)
    p.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--toys", type=int)
    p.add_argument("--teacher-v2", action=argparse.BooleanOptionalAction, help="Override the saved planner")
    p.add_argument("--toy-shapes", choices=("classic", "rich", "varied", "mixed-v2", "unseen"))
    p.add_argument("--dr-profile", help="Default uses the checkpoint profile")
    p.add_argument("--contact-cone", choices=("elliptic", "pyramidal", "checkpoint"), default="elliptic",
                   help="Elliptic by default. Use checkpoint to reproduce the original contact model")
    p.add_argument("--episode-seconds", type=int, choices=(18, 20, 22))
    p.add_argument("--finish-lead-m", type=float, choices=(0., .15))
    p.add_argument("--fan-fov-deg", type=int, choices=(60, 112))
    p.add_argument("--headless", action="store_true", help="One episode, no display or pacing")
    p.add_argument("--steps", type=int, help="Stop early without changing the controller countdown")
    p.add_argument("--camera", choices=("follow", "full", "top"), default="follow")
    p.add_argument("--fpm", action=argparse.BooleanOptionalAction, default=True,
                   help="Show the policy's foot scans and centres (F). On by default")
    p.add_argument("--paused", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--once", action="store_true", help="Close the window after one episode")
    p.add_argument("--speed", type=float, default=1., help="Display rate only, independent of gait speed")
    a = p.parse_args(argv)
    if a.headless and a.paused:
        p.error("Cannot pause a headless run")
    if not 0. < a.speed <= 10.:
        p.error("Expected --speed in (0, 10]")
    if a.paused is None:
        a.paused = not a.headless
    return a


def configuration(opts, ck):
    """New play defaults for legacy checkpoints. Keep an explicit zero guide offset."""
    record, task = ck.get("record", {}), ck["task"]
    def setting(key, default):
        override = getattr(opts, key)
        return record.get(key, default) if override is None else override

    seed = task["seed"] if opts.seed is None else opts.seed
    toys = task["toys"] if opts.toys is None else opts.toys
    if seed < 0 or not 0 <= toys <= 128:
        raise ValueError("Expected a nonnegative seed and 0..128 toys")
    args = teacher._settings(
        ck, 1, opts.device, "lab", opts.lab_graph, opts.dr_profile, None, None,
        episode_seconds=setting("episode_seconds", 18), finish_lead_m=setting("finish_lead_m", .15),
        fan_fov_deg=setting("fan_fov_deg", 112), toy_shapes=opts.toy_shapes, teacher_v2=getattr(opts, "teacher_v2", None),
        contact_cone=None if opts.contact_cone == "checkpoint" else opts.contact_cone,
    )
    steps = step_budget(args.episode_seconds, args.finish_lead_m, args.fan_fov_deg, opts.steps, args.backend)
    return args, seed, toys, steps


def mirror(data, state, step, dt):
    """Copy the pre-reset transition, even when the live lane has already reset."""
    import mujoco

    p, rotation, v, omega, q, qd = (x[0].detach().cpu().numpy() for x in state)
    data.qpos[:3], data.qpos[7:] = p, q
    mujoco.mju_mat2Quat(data.qpos[3:7], np.ascontiguousarray(rotation.ravel(), dtype=np.float64))
    data.qvel[:3], data.qvel[3:6], data.qvel[6:] = v, rotation.T @ omega, qd
    data.time = step * dt


def _clearance(model, data, state, step, dt):
    """Measure the exact same control frame headlessly and in the passive viewer."""
    import mujoco
    from .play_clearance import ground_clearance_mm

    mirror(data, state, step, dt)
    # Reconstruct display geometry only. No mj_step or feedback to the solver.
    mujoco.mj_forward(model, data)
    return ground_clearance_mm(model, data)


def show(window, model, data, legs, frame, camera, changed, paused, waypoint, marks, title, scan=None):
    import mujoco
    from .overlay import draw_scan, draw_waypoint, scan_panel, show_panel, waypoint_status
    from .sim_play import markers, set_camera

    state, route, plan, step, reason = frame
    width = legs.task.half_width
    view = window.viewport
    size = (view.width, view.height) if view and view.width and view.height else None
    with window.lock():
        gap = _clearance(model, data, state, step, legs._env.step_dt)
        pos = data.qpos[:3]
        if changed:
            set_camera(window.cam, camera, pos, panel=scan is not None, viewport=size, half_width=width)
        elif camera == "follow":
            window.cam.lookat[:] = pos + [.2, 0., -.13]
        scene = window.user_scn
        scene.ngeom = 0
        status = waypoint_status(pos, reason == "goal", route=route, half_width=width - .14)
        if waypoint:
            draw_waypoint(scene, pos, status["reached"], half_width=status["half_width_m"],
                          target=status.get("target_xy_m"), yaw=status.get("target_yaw_rad", 0.))
        if marks:
            markers(scene, plan, {})
        if scan is not None:
            draw_scan(scene, scan.xyz, scan.centers)
        live = reason or ("PAUSED" if paused else "RUN")
        text = (f"{title}\n{live}   {data.time:.2f} s   X {pos[0]:.3f} m   "
                f"to gate {status['remaining_x_m']:.3f} m   vx {data.qvel[0]:.3f} m/s")
        if gap is not None:
            text += "\nFloor gap (mm)    " + "    ".join(f"{name} {mm:+.1f}" for name, mm in zip(FEET, gap))
        if "target_xy_m" in status:
            tx, ty = status["target_xy_m"]
            text += f"\nWP ({tx:.2f}, {ty:+.2f}) m    white = valid landing targets"
        if scan is not None:
            text += "\nPink = scan centre    navy / yellow = ground / raised"
    if scan is not None:
        show_panel(window, scan_panel(scan.xyz, scan.fpm_active))
    grid, font = mujoco.mjtGridPos, int(mujoco.mjtFont.mjFONT_SHADOW)
    window.set_texts([(font, int(grid.mjGRID_TOPLEFT), text, ""),
                      (font, int(grid.mjGRID_BOTTOMLEFT), HELP, "")])
    window.sync()
    return gap


def play(env, act, opts, steps, title):
    legs = env.legs
    keys = deque()
    paused, camera = opts.paused, opts.camera
    waypoint = marks = changed = True
    scans, probe, scan = opts.fpm, None, None
    with ExitStack() as stack:
        window = model = None
        if not opts.headless or getattr(env.sim, "mj_model", None) is not None:
            import mujoco
            model = copy.copy(env.sim.mj_model)
            data = mujoco.MjData(model)
        if not opts.headless:
            from .probes import PlayTask
            from .sim_play import CAMERAS, open_viewer

            window = stack.enter_context(open_viewer(model, data, keys.append))
            agent = getattr(legs, "agent", None)
            if agent is not None:
                # Keep the original simulation task untouched. Older policies may
                # have their own scan geometry, distinct from the scene's grid.
                probe = PlayTask.from_task(agent.task)
                stack.callback(setattr, agent, "task", agent.task)
                agent.task = probe
            print(HELP, flush=True)
        reset = True
        while window is None or window.is_running():
            tic = time.monotonic()
            single = False
            while keys:
                key = keys.popleft()
                if key == 32:
                    paused = not paused
                elif key == 262:  # GLFW_KEY_RIGHT
                    paused = single = True
                elif key == ord("R"):
                    reset = True
                elif key == ord("V"):
                    camera = CAMERAS[(CAMERAS.index(camera) + 1) % len(CAMERAS)]
                    changed = True
                elif key == ord("W"):
                    waypoint = not waypoint
                elif key == ord("M"):
                    marks = not marks
                elif key == ord("F"):
                    scans = not scans
                    changed = True
                    if not scans:
                        window.clear_images()
            if reset:
                env.reset()
                env.begin_rollout(1)
                step, reset = 0, False
                peak = None
                if window is not None:
                    state = legs.state()
                    pace = legs.task.commanded_speed(*state[:2], legs.route)
                    frame = (state, legs.route, legs.task.aim(*state[:2], legs.phase, pace=pace), 0, None)
                    if probe is not None:
                        # Show the first decision while paused. Reuse it at t=0,
                        # including its original noise sample and FPM centres.
                        first_action = act()
                        scan = probe.scan_frame(agent.fpm_active)
            reason = gap = None
            advanced = single or not paused
            if advanced:
                if probe is not None and step == 0:
                    action = first_action
                else:
                    action = act()
                    if probe is not None:
                        scan = probe.scan_frame(agent.fpm_active)
                env.step(action)
                step += 1
                row, info = legs.transition, legs.info
                if bool(row["done"][0]) or step >= steps:
                    reason = next((k for k in teacher._REASONS if k in info and bool(info[k][0])), "truncated")
                    reason = teacher._NAMES.get(reason, reason)
                if window is not None:
                    frame = (row["next_s"], row.get("route"), info["landing_plan"], step, reason)
                elif model is not None:
                    gap = _clearance(model, data, row["next_s"], step, env.step_dt)
            if window is not None:
                gap = show(window, model, data, legs, frame, camera, changed, paused, waypoint, marks, title,
                           scan=scan if scans else None)
                changed = False
                time.sleep(max(0., (.04 if paused else env.step_dt / opts.speed) - (time.monotonic() - tic)))
            if advanced and gap is not None:
                peak = np.maximum(0. if peak is None else peak, -gap)
            if reason:
                result = dict(backend="isaaclab", reason=reason, steps=step, seconds=step * env.step_dt,
                              contact_cone=getattr(env, "contact_cone", "pyramidal"),
                              x_m=float(row["next_s"][0][0, 0]), lab_graph_replays=env.sim.replays)
                if peak is not None:
                    result["max_floor_penetration_mm"] = dict(zip(FEET, peak.tolist()))
                if "episode_toy_events" in info:
                    result.update(toy_events=int(info["episode_toy_events"][0]),
                                  peak_force_n=float(info["episode_peak_toy_force_n"][0]))
                print(json.dumps(result, allow_nan=False), flush=True)
                if opts.once or opts.headless:
                    return result
                reset = True


@torch.no_grad()
def run(opts):
    import warp as wp
    from qyro_t1.lab_env import LabEnv

    torch.set_num_threads(2)
    ck = torch.load(opts.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    args, seed, toys, steps = configuration(opts, ck)
    trained_cone = ck.get("record", {}).get("contact_cone", "pyramidal")
    if trained_cone != args.contact_cone:
        print(f"Play uses {args.contact_cone} contacts. Use --contact-cone checkpoint to reproduce "
              f"the {trained_cone} training model.", flush=True)
    wp.init()
    torch.manual_seed(seed)
    with ExitStack() as stack:
        if args.device.startswith("cuda"):
            stack.enter_context(torch.cuda.device(args.device))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            stack.enter_context(torch.cuda.stream(stream))
            stack.enter_context(wp.ScopedStream(wp.stream_from_torch(stream)))
        stack.enter_context(wp.ScopedDevice(args.device))
        env = LabEnv(args, seed, toys, warming=False)
        stack.callback(env.close)
        teacher._check_protocol(env, args)
        legs = env.legs
        if legs.task.toy_shapes != args.toy_shapes:
            raise ValueError("Lab scene ignored the requested toy shapes")
        legs.spawns = None
        act = teacher._native_actor(ck, args, legs)
        torch.manual_seed(seed)
        g = legs.task.gait
        title = (f"Lab 3.1   #{ck['iteration']}   {toys} {args.toy_shapes}   seed {seed}   "
                 f"{g.speed:.2f} m/s ref   {g.hz:g} Hz   {args.dr_profile}   {args.contact_cone}")
        print(title, f"  {args.episode_seconds}s   fan {args.fan_fov_deg} deg   lead {args.finish_lead_m} m",
              flush=True)
        return play(env, act, opts, steps, title)


if __name__ == "__main__":
    run(options())
