"""Live T1 simulation. mjlab advances physics, MuJoCo displays the resulting state."""

import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
import json
from math import isqrt
import secrets
from pathlib import Path
import time
import threading

import mujoco
import numpy as np
import torch

from t1.course import START, FINISH
from t1.gait import GAITS, gait_settings
from t1.learner import Learner
from t1.robot import LEGS
from t1.sim import DT, replay_task_config, replay_waypoint_mode
from t1.waypoints import FanSampler
from tools.probes import BODIES, PlaySimulator, PlayTask, predict
from tools.play_clearance import ground_clearance_mm
from tools.overlay import GOAL_X, Layers, draw_waypoint, scene_layers, waypoint_status
from t1.train import load, stack, statistics
from t1.visual import display_model

CAMERAS = ("full", "follow", "top")
VIEWS = {"full": (2.9, 68.0, -37.0), "follow": (1.52, 115.0, -23.0), "top": (2.9, 90.0, -89.9)}
HELP = (
    "Space run/pause   Right step   R replay   N new fan   V camera   W waypoint   M feet   I HUD\n"
    "F foot scans   1 centres   2 grid   3 bodies   4 forces   5 solo   [ ] select   O obs   P panel   G feet"
)


def waypoint_seed(value):
    if value in ("random", "layout"):
        return value
    if not value.isascii() or not value.isdecimal() or len(value) > 10 or int(value) >= 2**31:
        raise argparse.ArgumentTypeError("expected random, layout or an integer in [0, 2^31)")
    return int(value)


def route_options(args, ck, layout_seed):
    """Keep headless paired evaluations stable and interactive routes independent of terrain."""
    mode = replay_waypoint_mode(ck, args.waypoint_mode)
    if mode != "fan":
        return mode, None, False
    seed = args.waypoint_seed
    if seed is None:
        seed = "layout" if args.headless else "random"
    if seed == "random":
        return mode, secrets.randbelow(2**31), True
    return mode, layout_seed if seed == "layout" else seed, False


def reset_play(env, seed, *, resample, spawn_rng=None):
    # Use the simulator reset so the initial target uses the actual post-DR pose.
    # Explicitly reseed once per displayed episode, independent of physics auto-resets.
    if seed is not None and resample:
        seed = secrets.randbelow(2**31)
        env.sampler = FanSampler(seed, paired=True, device=env.device,
                                 finish_lead_m=env.sampler.finish_lead_m, fan_fov_deg=env.sampler.fan_fov_deg)
    if spawn_rng is None:
        env.reset()
    else:
        # A mixed start must not change on N or R, even after a simulator auto-reset.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(spawn_rng)
            env.reset()
    return seed


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contact-cone", choices=("checkpoint", "elliptic", "pyramidal"), default="elliptic",
                   help="Use checkpoint to reproduce the original friction cone (old runs used pyramidal)")
    p.add_argument("--foot-view", choices=("collision", "mesh"), default="collision",
                   help="Show physical feet or the original STL feet if installed. G switches while paused")
    p.add_argument("--firm-floor", action="store_true",
                   help="Nominal playback experiment only. Set the floor time constant to 10 ms (changes physics)")
    p.add_argument("--dr-profile", choices=("off", "dynamics", "deploy"), default="off",
                   help="Use the paired DR sample from strict eval with the same seed and steps")
    p.add_argument("--waypoint-mode", choices=("straight", "fan"),
                   help="Override the checkpoint waypoint mode (older checkpoints use straight)")
    p.add_argument("--waypoint-seed", type=waypoint_seed, metavar="random|layout|N",
                   help="Fan route only. GUI defaults to random per episode, headless to layout. "
                        "An integer fixes a route stream without changing toys or dynamics.")
    p.add_argument("--limit-n", type=float, help="Terminate on toy contact above this force in N")
    p.add_argument("--checkpoint", type=Path, help="Default is the latest received Colab weights")
    p.add_argument("--gait", choices=GAITS, help="Use a reference gait or verify the checkpoint gait")
    p.add_argument(
        "--training-scene", action="store_true", help="Use the terrain saved in the checkpoint"
    )
    p.add_argument("--toys", type=int, help="Override toy count, 0..128 (default 112)")
    p.add_argument("--seed", type=int, help="Override layout seed (default 7)")
    p.add_argument(
        "--phase", type=float, choices=[0., .25, .5, .75], help="Start phase (.25/.75 for fast Cat, 0/.5 otherwise)"
    )
    p.add_argument(
        "--mixed-start", action="store_true", help="Allow collision-free starts inside the field"
    )
    p.add_argument("--viewer", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--reference", action="store_true", help="Use clock + IK only")
    p.add_argument("--camera", choices=CAMERAS, default="follow")
    p.add_argument("--body", choices=BODIES, default=BODIES[0], help="Selected contact body")
    p.add_argument(
        "--solo", action="store_true", help="Focus on one contact body and associated foot"
    )
    p.add_argument("--clean", action="store_true", help="Start with the diagnostic layers hidden")
    p.add_argument("--fpm", action=argparse.BooleanOptionalAction, default=None,
                   help="Show the policy's foot scans and centres (F). On by default except with --clean")
    p.add_argument("--force-scale", type=float, default=0.002, help="Arrow length in meters per N")
    p.add_argument(
        "--diagnostics",
        type=int,
        metavar="N",
        default=0,
        help="Print FPM, observations and the active command, four foot scans and model vs solver every N steps",
    )
    p.add_argument("--steps", type=int, default=900, help="Maximum control steps per episode")
    p.add_argument("--paused", action="store_true", help="Start paused to inspect the scene")
    p.add_argument(
        "--waypoint", action=argparse.BooleanOptionalAction, default=True,
        help="Show the goal gate, bearing and remaining distance (W toggles)",
    )
    p.add_argument("--marks", action="store_true", help="Show nominal targets and latest landings")
    p.add_argument("--once", action="store_true", help="Exit after one episode instead of looping")
    p.add_argument(
        "--speed", type=float, default=1.0, help="Playback rate, e.g. 0.5 for slow motion"
    )
    p.add_argument(
        "--commands", type=int, metavar="N", default=0, help="Log 12 target angles every N steps"
    )
    p.add_argument(
        "--headless", action="store_true", help="No GUI, one episode at full compute speed"
    )
    args = p.parse_args(argv)
    if args.firm_floor and args.dr_profile != "off":
        p.error("--firm-floor cannot override randomized floor material")
    if args.waypoint_seed is not None:
        if args.waypoint_mode == "straight":
            p.error("--waypoint-seed cannot be combined with --waypoint-mode straight")
        args.waypoint_mode = "fan"
    if not 0 < args.speed <= 10 or not 1 <= args.steps <= 900 or args.commands < 0:
        p.error("speed must be in (0, 10], steps in 1..900 and commands nonnegative")
    if not 0 < args.force_scale <= 0.1 or args.diagnostics < 0:
        p.error("force scale must be in (0, .1] and diagnostic interval nonnegative")
    if args.toys is not None and not 0 <= args.toys <= 128:
        p.error("toys must be in 0..128")
    if args.headless and args.paused:
        p.error("cannot pause a headless run")
    return args


def configuration(args):
    path = args.checkpoint or next(
        (
            p
            for p in (
                Path("runs/strict-current/latest.pt"),
                Path("runs/current/latest.pt"),
                Path("runs/latest.pt"),
            )
            if p.is_file()
        ),
        None,
    )
    if not path and not args.reference:
        raise SystemExit("No downloaded weights yet. Use ./play.sh --reference for the gait alone.")
    ck = load(path) if path else None
    if (ck and not args.reference and args.diagnostics and args.dr_profile != "deploy"
            and ck["learner"].get("physics_mode", "baseline") != "baseline"):
        raise SystemExit("Conditioned WM diagnostics require --dr-profile deploy. "
                         "Omit --diagnostics for policy-only playback.")
    cfg = replay_task_config(ck) if ck else {}
    if args.gait and args.reference:
        cfg.pop("adaptive_speed", None)
        cfg.pop("gait", None)
        cfg.update(gait_settings(args.gait))
    elif args.gait and args.gait != cfg.get("gait", "trot"):
        raise SystemExit("The checkpoint gait differs from --gait. Use --reference for clock + IK alone.")
    if not args.training_scene:
        cfg.update(toys=112, seed=7)
    for k in ("toys", "seed"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg.setdefault("toys", 112)
    cfg.setdefault("seed", 7)
    return ck, cfg


def set_camera(cam, name, pos, panel=False, viewport=None, *, half_width=0.55, front_square=False, panel_width=None):
    cam.distance, cam.azimuth, cam.elevation = VIEWS[name]
    if name == "follow":
        cam.lookat[:] = pos + np.array([0.20, 0.0, -0.13])
    else:
        # Leave room for the telemetry panel on the right of the finish gate.
        width, height = viewport or (1280, 720)
        if panel_width is None:
            panel_width = min(420, int(0.37 * width))
        covered = panel_width + 12 if panel and width >= 360 and height >= 210 else 0
        available = max(1, width - covered)
        cam.distance = max(3.1, 3.0 * half_width, 5.55 * height / available)
        cam.lookat[:] = (1.34 + 2.25 * covered / available, 0.0, 0.09)
        if front_square:
            # Frame the farthest start, rear wheels and finish, including the ToF panel.
            cam.distance = max(4.25 if name == "top" else 5.30, 6.55 * height / available)
            cam.lookat[:] = (.91 + 2.65 * covered / available, 0., .09)


def dot(scene, pos, radius, color):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, 0.002, 0.0]),
        np.array(pos, dtype=float),
        np.eye(3).ravel(),
        np.array(color, dtype=np.float32),
    )
    scene.ngeom += 1


def markers(scene, plan, last):
    targets = plan[0, plan[0, :, 2] > 0., :2]
    # Legal targets stand on the flat ground, not the blurred raster edge.
    for xy in targets.tolist():
        dot(scene, [*xy, 0.004], 0.018, [1.0, 1.0, 1.0, 0.92])
    for position, accurate, hit in last.values():
        color = (
            [1.0, 0.08, 0.08, 1.0]
            if hit
            else ([0.2, 1.0, 0.22, 1.0] if accurate else [1.0, 0.68, 0.06, 1.0])
        )
        dot(scene, position, 0.012, color)


def commands(step, target, contact, stance):
    return dict(
        step=step,
        time_s=round(step * DT, 3),
        joint_order=["hip_roll", "hip_pitch", "knee"],
        leg_targets_rad={leg: [round(x, 5) for x in row] for leg, row in zip(LEGS, target)},
        expected_stance=stance,
        measured_contact=contact,
        wheel_commands=[],
    )


def foot_view(model, mode):
    """Toggle only visibility on the display copy. Keep the STL coordinate frames intact."""
    pairs = []
    for leg in LEGS:
        foot = model.geom("foot_" + leg).id
        mesh = np.flatnonzero((model.geom_bodyid == model.geom_bodyid[foot])
                              & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
        if len(mesh) == 0:
            return "collision"
        pairs.append((foot, mesh))
    for foot, mesh in pairs:
        model.geom_rgba[foot] = (.14, .17, .21, float(mode == "collision"))
        model.geom_rgba[mesh, 3] = float(mode == "mesh")
    return mode


def hud(window, title, task, kd, t, paused, pos, control, hits, good, landings, marks, layers, waypoint,
        gap=None, feet_view="collision"):
    text = (
        f"{title}     {t * DT:5.2f} s   {'PAUSED' if paused else 'RUN'}\n"
        f"Gait speed {task.gait.speed:.2f} m/s    x {pos[0]:+.2f} m\n"
        f"Rear wheels passive    kd {kd:g}    {task.gait.hz:g} Hz\n"
        f"Field landings {landings}    precise {good}    toy hits {hits}"
    )
    if gap is not None:
        text += f"\nFeet {feet_view}   Floor gap mm   " + "  ".join(
            f"{leg} {value:+.1f}" for leg, value in zip(LEGS, gap))
    if layers.waypoint:
        status = "REACHED" if waypoint["reached"] else f"{waypoint['remaining_x_m']:.2f} m left in X"
        text += f"\nGoal  ({GOAL_X:.2f}, 0.00) m    {status}"
        if "target_xy_m" in waypoint and not waypoint["reached"]:
            x, y = waypoint["target_xy_m"]
            distance = np.hypot(x - pos[0], y - pos[1])
            text += f"\nWP ({x:.2f}, {y:+.2f}) m    {distance:.2f} m away    yaw {np.degrees(waypoint['target_yaw_rad']):+.0f} deg"
            text += f"\nRoute seed {waypoint['seed']}    N new route    R replay"
    if marks:
        text += "\nWhite target    green precise    red toy hit    amber miss"
    right = ["Leg targets (rad)     roll     pitch     knee", "Clock / contact"]
    for i, leg in enumerate(LEGS):
        angles = control["leg_targets_rad"][leg]
        a, b = (
            "S" if control["expected_stance"][i] else "-",
            ("C" if control["measured_contact"][i] else "-") if t else "?",
        )
        right.append(f"{leg}    {a}/{b}        " + "     ".join(f"{val:+.2f}" for val in angles))
    text += "\n" + "\n".join(right)
    if (layers.fpm or layers.grid) and "TGI" in title:
        text += "\nPink centre    navy / yellow scan"
    if layers.bodies or layers.forces:
        text += "\nLime body    cyan WM    orange mjlab"
    grid = mujoco.mjtGridPos
    font = int(mujoco.mjtFont.mjFONT_SHADOW)
    window.set_texts(
        [(font, int(grid.mjGRID_TOPLEFT), text, ""), (font, int(grid.mjGRID_BOTTOMLEFT), HELP, "")]
    )


@contextmanager
def open_viewer(model, data, callback):
    from mujoco import viewer

    old = set(threading.enumerate())
    window = viewer.launch_passive(
        model, data, key_callback=callback, show_left_ui=False, show_right_ui=False
    )
    # launch_passive closes asynchronously. Let the GLFW thread destroy its
    # context before Python runs the global glfw.terminate exit handler.
    renderers = [t for t in threading.enumerate() if t not in old and "_launch_internal" in t.name]
    try:
        with window:
            yield window
    finally:
        for thread in renderers:
            thread.join(timeout=3.0)


def run(args):
    torch.set_num_threads(2)
    ck, cfg = configuration(args)
    trained = (ck or {}).get("record", {}).get("contact_cone", "pyramidal")
    cone = trained if args.contact_cone == "checkpoint" else args.contact_cone
    if ck and cone != trained:
        print(f"Play uses {cone} contacts. Use --contact-cone checkpoint for the trained {trained} model.")
    torch.manual_seed(cfg["seed"])
    mode, fan_seed, shuffle = route_options(args, ck, cfg["seed"])
    cfg.update(waypoint_mode=mode, dr_profile=args.dr_profile)
    task = PlayTask("cpu", **cfg)
    half_gate = task.half_width - 0.14
    kd = ck["wheel_kd"] if ck else 0.5
    limit_n = args.limit_n
    keep_walking = False
    if limit_n is None and ck:
        limit_n = ck.get("toy_limit_n")
        keep_walking = ck.get("continue_on_contact", False)
    starts = (task.gait.start_phase, task.gait.start_phase + .5)
    if args.phase is not None and args.phase not in starts:
        raise SystemExit(f"Use --phase {starts[0]} or {starts[1]} for this gait clock")
    dynamics_seed = cfg["seed"] if args.dr_profile != "off" else None
    spawn_rng = torch.get_rng_state() if args.mixed_start and mode == "fan" else None
    env = PlaySimulator(
        task, kd, args.mixed_start, limit_n, dynamics_seed=dynamics_seed,
        dr_profile=args.dr_profile, fan_seed=fan_seed, steps=args.steps, continue_on_contact=keep_walking,
        contact_cone=cone, firm_floor=args.firm_floor,
    )
    expected = mujoco.mjtCone.mjCONE_ELLIPTIC if cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    if env.model.opt.cone != expected or int(env.sim.wp_model.opt.cone) != int(expected):
        raise RuntimeError("mjlab did not apply the requested contact cone")
    probe = mujoco.MjData(env.model)
    layers = Layers(args)
    learner = None
    tag = "Clock + IK"
    if not args.reference:
        learner = Learner(task, "cpu", ck["hidden"])
        learner.load_state_dict(ck["learner"])
        tag = f"TGI iter {ck['iteration']}"
        side = isqrt(len(learner.scan_patch))
        tag += f"   {'FPM' if learner.fpm_active else 'Fixed'} {side}x{side}"
        if not learner.wm_available:
            tag += "   legacy WM disabled"
        elif learner.physics_dim and env.feedback is None:
            tag += "   policy only (WM needs --dr-profile deploy)"
    title = f"T1   {tag}    {cfg.get('gait', 'trot')}    {cfg['toys']} toys   seed {cfg['seed']}"
    title += f"   {mode}   {args.dr_profile}   {cone}"
    if args.firm_floor:
        title += "   firm floor (10 ms)"
    if limit_n is not None:
        title += f"   toy {'log' if keep_walking else 'stop'} > {limit_n:g} N"
    print(title, flush=True)
    events = deque()
    display = nullcontext()
    if not args.headless:
        shown = display_model(task.toys, kd)
        feet_view = foot_view(shown, args.foot_view)
        data = mujoco.MjData(shown)
        mujoco.mj_resetDataKeyframe(shown, data, 0)
        mujoco.mj_forward(shown, data)
        display = open_viewer(shown, data, events.append)
        print(HELP, flush=True)
    camera, paused, marks = args.camera, args.paused, args.marks
    phase = env.phase.item() if args.phase is None else args.phase
    show_hud = True
    with display as window:
        camera_layout = None
        reset = False
        resample = False
        while not window or window.is_running():
            if reset:
                fan_seed = reset_play(env, fan_seed, resample=resample, spawn_rng=spawn_rng)
            reset = True
            resample = shuffle
            env.phase.fill_(phase)
            env.ctrl[:] = task.gait.reference(env.phase)
            if env.feedback is not None:
                # A requested replay phase may differ from the random reset phase.
                env.feedback.previous_target.copy_(env.ctrl)
            rows, infos, last = [], [], {}
            dr = env.dynamics
            mu = (dr.sim.model.geom_friction[0, dr.floor, 0].item() if dr is not None
                  else float(env.model.geom("floor").friction[0]))
            episode_title = f"{title}   mu {mu:.3f}"
            if dr is not None:
                episode_title += f"   pulse {int(dr.start[0]) * dr.sim.mj_model.opt.timestep:.3f}s"
            peak = np.zeros(4)
            t = hits = good = landings = 0
            state = env.state()
            layers.history.clear()
            layers.next_refresh = 0.0
            action, frame = predict(env, learner, state)
            pos = env.qpos[0].numpy().copy()
            probe.qpos[:] = pos
            mujoco.mj_fwdPosition(env.model, probe)
            gap = ground_clearance_mm(env.model, probe)
            waypoint = waypoint_status(pos, route=env.route, half_width=half_gate)
            if fan_seed is not None:
                waypoint["seed"] = fan_seed
                print(f"Route seed {fan_seed}   first WP {waypoint['target_xy_m']}", flush=True)
            target = env.ctrl[0].numpy().copy()
            control = commands(
                t,
                target.reshape(4, 3).tolist(),
                [True] * 4,
                task.gait.clock(env.phase)[0][0].tolist(),
            )
            restart = ended = False
            while not window or window.is_running():
                tic = time.monotonic()
                advance_one = False
                while events:
                    key = events.popleft()
                    layers.key(key)
                    if not layers.show:
                        window.clear_images()
                    if key == 32:
                        paused = not paused
                    elif key == 262:  # GLFW_KEY_RIGHT
                        paused = advance_one = True
                        layers.next_refresh = 0.0
                    elif key == ord("R") or (key == ord("N") and fan_seed is not None):
                        resample = key == ord("N")
                        restart = True
                    elif key == ord("M"):
                        marks = not marks
                    elif key == ord("G"):
                        with window.lock():
                            feet_view = foot_view(shown, "mesh" if feet_view == "collision" else "collision")
                    elif key == ord("I"):
                        show_hud = not show_hud
                        if not show_hud:
                            window.clear_texts()
                            window.clear_images()
                    elif key == ord("V"):
                        camera = CAMERAS[(CAMERAS.index(camera) + 1) % len(CAMERAS)]
                if restart:
                    break
                if not paused or advance_one:
                    if t > 0:
                        action, frame = predict(env, learner, state)
                    a = action
                    p1 = task.advance(env.phase)
                    target = (
                        task.targets(p1, a)
                        .clamp(env.ctrl_lo, env.ctrl_hi)[0]
                        .numpy()
                    )
                    row, info = env.step(a)
                    frame.finish(env, row)
                    layers.sample(frame)
                    # The simulator can already have reset env.qpos on a terminal step.
                    pos = info["qpos"][0].numpy()
                    probe.qpos[:] = pos
                    mujoco.mj_fwdPosition(env.model, probe)
                    gap = ground_clearance_mm(env.model, probe)
                    if gap is not None:
                        np.maximum(peak, -gap, out=peak)
                    # Show the target of this exact decision, including on the terminal frame.
                    waypoint = waypoint_status(
                        pos, info["goal"][0], route=row.get("route"), half_width=half_gate,
                    )
                    if fan_seed is not None:
                        waypoint["seed"] = fan_seed
                    if args.diagnostics and t % args.diagnostics == 0:
                        print(
                            json.dumps(dict(step=t + 1, waypoint=waypoint, **frame.report()), allow_nan=False),
                            flush=True,
                        )
                    rows.append(row)
                    infos.append(info)
                    t += 1
                    state = row["next_s"]
                    control = commands(
                        t,
                        target.reshape(4, 3).tolist(),
                        row["next_contact"][0].bool().tolist(),
                        task.gait.clock(p1)[0][0].tolist(),
                    )
                    if args.commands and (t - 1) % args.commands == 0:
                        print(json.dumps(control), flush=True)
                    if info["touchdown"].any():
                        feet = task.feet(state)[0]
                        for j in info["touchdown"][0].nonzero().flatten().tolist():
                            x, y, z = feet[j].tolist()
                            hit = bool(info["foot_toy"][0, j])
                            ok = (
                                not hit
                                and not info["unsafe"][0, j]
                                and info["target_valid"][0, j]
                                and float(info["error"][0, j]) <= 0.05
                            )
                            last[j] = ([x, y, max(0.005, z + 0.005)], ok, hit)
                            if START <= x <= FINISH:
                                landings += 1
                                hits += int(hit)
                                good += int(ok)
                    ended = t >= args.steps or bool(row["done"][0])
                if window:
                    view = window.viewport
                    size = (view.width, view.height) if view and view.width and view.height else None
                    layout = (camera, show_hud and layers.show, size)
                    with window.lock():
                        if layout != camera_layout:
                            set_camera(window.cam, camera, pos[:3], layout[1], size, half_width=task.half_width)
                            camera_layout = layout
                        data.qpos[:] = pos
                        data.ctrl[:] = target
                        data.time = t * DT
                        mujoco.mj_forward(shown, data)
                        if camera == "follow":
                            window.cam.lookat[:] = pos[:3] + [0.2, 0.0, -0.13]
                        window.user_scn.ngeom = 0
                        if layers.waypoint:
                            draw_waypoint(
                                window.user_scn, pos, waypoint["reached"], half_width=half_gate,
                                target=waypoint.get("target_xy_m"), yaw=waypoint.get("target_yaw_rad", 0.),
                            )
                        scene_layers(window.user_scn, frame, layers)
                        if marks:
                            plan = infos[-1]["landing_plan"] if infos else task.aim(
                                *state[:2], env.phase, pace=task.commanded_speed(*state[:2], env.route))
                            markers(window.user_scn, plan, last)
                    if show_hud:
                        hud(
                            window,
                            episode_title,
                            task,
                            kd,
                            t,
                            paused,
                            pos,
                            control,
                            hits,
                            good,
                            landings,
                            marks,
                            layers,
                            waypoint,
                            gap,
                            feet_view,
                        )
                        layers.panel(window, frame)
                    window.sync()
                    time.sleep(
                        max(0.0, (0.04 if paused else DT / args.speed) - (time.monotonic() - tic))
                    )
                if ended:
                    break
            if rows:
                stats = statistics(task, stack(rows), stack(infos))
                if limit_n is not None:
                    first_hit = next((i for i in infos if i["first_toy_substep"][0]), infos[-1])
                    j = int(first_hit["first_toy_body"][0])
                    stats.update(
                        toy_limit_n=limit_n, continue_on_contact=keep_walking,
                        toy_termination=bool(infos[-1]["toy_termination"][0]),
                        first_body=BODIES[j] if j >= 0 else None,
                        first_force_n=float(first_hit["first_toy_force_n"][0]),
                        first_substep=int(first_hit["first_toy_substep"][0]) or None,
                    )
                print(
                    json.dumps(
                        dict(
                            controller=tag, dr_profile=args.dr_profile, waypoint_mode=mode, waypoint_seed=fan_seed,
                            contact_cone=cone, trained_contact_cone=trained if ck else None, floor_mu=mu,
                            firm_floor=args.firm_floor,
                            max_floor_penetration_mm=dict(zip(LEGS, peak.tolist())) if gap is not None else None,
                            gait=cfg.get("gait", "trot"),
                            steps=t,
                            x_m=float(pos[0]),
                            waypoint=waypoint,
                            toys=cfg["toys"],
                            seed=cfg["seed"],
                            **stats,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
            if not window or (args.once and ended) or not window.is_running():
                return
            if ended:
                time.sleep(0.6)


if __name__ == "__main__":
    run(options())
