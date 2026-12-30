# Modified for the standalone Toy distillation entry point.
"""Run one frozen FMN joint student in Toy Lab and inspect its delivered ToF."""
import argparse
from collections import deque
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import time

HELP = "Space pause/run   Right step   T ToF   V camera   R reset"
NETWORK_HELP = "   N network map"
MEMORY_HELP = "   M geometry   X vetoes"
MEMORY_VIEWS = ("all", "latest", "history", "off")


def options(argv=None):
    from .distill import _spatial_options

    p = argparse.ArgumentParser(prog="bash distill.sh play", description=__doc__)
    p.add_argument("--toy-root", type=Path, required=True, help="Toy C-DR Lab checkout")
    p.add_argument("--checkpoint", type=Path, required=True, help="FMN student.pt or latest.pt")
    p.add_argument("--robot-mesh-dir", type=Path, help="Original T1 STL directory if used by this student")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    p.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--toys", type=int, help="Default to the saved mixed layout, course level or config.toys")
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--seed", type=int)
    layout.add_argument("--random-layout", action="store_true", help="Draw one new layout per launch and report its seed")
    p.add_argument("--vision-dr", choices=("off", "v25"), help="Default to the student's saved camera profile")
    p.add_argument("--require-zero-ik", action="store_true", help="Refuse an assisted checkpoint")
    p.add_argument("--full-dr", action="store_true", help="Require full deploy physics and strong V25 on every reset")
    _spatial_options(p, play=True)
    p.add_argument("--tof", action=argparse.BooleanOptionalAction, default=True,
                   help="Show the ToF and network panel (T)")
    p.add_argument("--network-map", action=argparse.BooleanOptionalAction, default=True,
                   help="Project the learned field onto the floor (N), if present")
    p.add_argument("--require-safety-map", action="store_true",
                   help="Require a sole/tire touchdown probability head, not a proximity score")
    p.add_argument("--pause-on-miss", action="store_true",
                   help="Pause after a toy touchdown scored at least 90%% safe. Requires a sole head")
    p.add_argument("--footholds", choices=MEMORY_VIEWS, default="off",
                   help="Optional geometric ToF samples, separate from network predictions (M)")
    p.add_argument("--veto", action=argparse.BooleanOptionalAction, default=True,
                   help="Show rejected Mix D/F samples with red centres (X)")
    p.add_argument("--dump-tof", type=Path, help="Write aligned raw and policy depth, plus spatial memory and F forecasts when present, to .npz")
    p.add_argument("--headless", action="store_true", help="Run one episode without opening a viewer")
    p.add_argument("--steps", type=int, help="Stop early without changing the episode deadline")
    p.add_argument("--once", action="store_true", help="Close the window at the end of one episode")
    p.add_argument("--camera", choices=("follow", "full", "top"), default="follow")
    p.add_argument("--paused", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--speed", type=float, default=1., help="Display speed only")
    a = p.parse_args(argv)
    if a.random_layout:
        import secrets
        a.seed = secrets.randbelow(2**31)
    if a.pause_on_miss:
        if a.headless:
            p.error("--pause-on-miss needs a viewer")
        a.require_safety_map = True
    if a.headless and a.paused:
        p.error("Cannot pause a headless run")
    if a.full_dr and a.vision_dr == "off":
        p.error("--full-dr requires V25")
    if a.paused is None:
        a.paused = not a.headless
    if a.steps is not None and a.steps < 1:
        p.error("--steps must be positive")
    if not 0. < a.speed <= 10.:
        p.error("--speed must be in (0, 10]")
    if a.dump_tof and a.dump_tof.suffix != ".npz":
        p.error("--dump-tof requires a .npz file")
    if a.device == "cpu":
        a.lab_graph = False
    return a


def configuration(opts, ck):
    from .distill import _vision_geometry
    from .distill_protocol import packet_history
    from .distill_course import Course, domain_mix, gait_name

    cfg = ck["config"]
    a = argparse.Namespace(**vars(opts), num_envs=1, out=None, eval=True, eval_teacher=False)
    if getattr(a, "front_square", None) is None:
        a.front_square = cfg.get("front_square", False)
    a.mix_i = bool(cfg.get("mix_i"))
    a.packet_dr = packet_history(cfg)
    mixed = None
    if "rl_finetune" in cfg:
        from .rl_finetune import VERSION as RL_VERSION, LAYOUT_ITERS, layout
        spec = cfg["rl_finetune"]
        if (spec["version"] != RL_VERSION or spec["layout_iters"] != LAYOUT_ITERS
                or ck["iteration"] < 1):
            raise ValueError("Incompatible standalone RL playback schedule")
        if "gait_schedule" in spec:
            if cfg.get("v5_direct"):
                from .v5_course import Course
            else:
                from .rl_gait_course import Course
            mixed = Course.restore(ck).previous()
        else:
            mixed = layout(ck["iteration"], spec["seed"])
        if a.seed is None:
            a.seed = spec["seed"] + mixed.layout
    elif a.mix_i:
        from .mix_i import MixI, VERSION
        # Mix I saves the completed iteration, not the last MixedLayout. Rebuild
        # that iteration (not the next one) even when overriding the toy count,
        # so the saved physical and visual DR shares still apply.
        iteration = ck["iteration"]
        end = cfg["mixed_schedule"]["end"]
        state = ck["mix_g"]
        if cfg["mix_i"] != VERSION or state["iteration"] != iteration or not 1 <= iteration <= end:
            raise ValueError("Mix I checkpoint and playback schedule disagree")
        if "motion_k" in cfg:
            from .k_motion_course import MotionCourse
            mixed = MotionCourse(cfg["seed"], cfg["layout_iters"], end, state).last
        else:
            previous = dict(state, iteration=iteration - 1)
            mixed = MixI(cfg["seed"], cfg["layout_iters"], end, previous,
                         k_scratch=cfg.get("k_scratch", False), stable_k="stable_k" in cfg).current(iteration)
    elif "mixed_schedule" in cfg:
        from .distill_mix import schedule
        spec = cfg["mixed_schedule"]
        if cfg.get("adaptive_distill"):
            from .distill_mix import MixedLayout
            mixed = MixedLayout(**ck["mix_g"]["last"])
        else:
            mixed = schedule(spec, cfg["seed"], cfg["layout_iters"], max(spec["start"]+1, ck["iteration"]))
    if mixed is not None:
        if a.toys is None:
            a.toys = mixed.toys
        if a.seed is None:
            a.seed = cfg["seed"] + mixed.layout
    if a.toys is None:
        a.toys = Course(**ck["course"]).toys if ck.get("course") else cfg.get("toys", 4)
    if a.seed is None:
        a.seed = cfg.get("seed", 0)
    if not 0 <= a.seed < 2**31 or not 0 <= a.toys <= 128:
        raise ValueError("Expected seed in [0, 2^31) and 0..128 toys")
    a.vision_dr = a.vision_dr or cfg.get("vision_dr", "v25")
    a.gait_hz = ck.get("frequency")
    a.teacher_speed = cfg.get("teacher_speed", .2)
    a.student_gait = gait_name(a.teacher_speed, cfg.get("gait"))
    for key, default in (("sync_read", False), ("vision_seed_mode", "legacy"),
                         ("contact_cone", "pyramidal"), ("adaptive_speed", False),
                         ("toy_shapes", "classic"), ("progressive_dr", False),
                         ("progressive_timeout", False), ("finish_lead_m", 0.), ("fan_fov_deg", 60)):
        setattr(a, key, cfg.get(key, default))
    _vision_geometry(a, cfg)
    a.full_share, a.heavy_probability = domain_mix(a.toys, a.progressive_dr)
    if mixed is not None:
        a.full_share, a.heavy_probability = mixed.full, mixed.heavy
    a.eval_full_dr = a.full_dr
    if a.full_dr:
        a.full_share = a.heavy_probability = 1.
        a.vision_dr = "v25"
    elif a.vision_dr == "off":
        a.heavy_probability = 0.
    return a


def _live_dr(stream, a, tick):
    """Read the first exposure and physics before any terminal auto-reset."""
    from .distill_rollout import _physical_dr, _vision_dr

    sampled = {**_physical_dr(stream.env.legs), **_vision_dr(stream.camera, tick)}
    values = {k: float(v) for k, v in sampled.items()}
    visual = stream.camera.visual
    if a.full_dr and (values["dr_physics_full_share"] != 1. or values.get("dr_vision_heavy_share") != 1.
                      or values.get("dr_vision_strength_mean") != 1. or visual is None or not visual.enhanced
                      or not (visual.params["strength"].eq(1.) & visual.steps.gt(0)).all()):
        raise RuntimeError("Full DR verification failed before the first student action")
    return values


def snapshot(camera, row):
    """Copy metric optical Z on delivery, before the next in-place sensor write."""
    return dict(raw_m=camera.raw_image[0].cpu().numpy().copy(),
                policy_m=row["depth"][0].cpu().numpy().copy(),
                fresh=camera.preview_fresh, policy_fresh=bool(row["fresh"][0]),
                age_s=camera.preview_age_s)


def save_frames(path, frames, dt):
    import numpy as np
    from .tof_reduce import NEAR, FAR

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.stack([row[k] for row in frames]) for k in frames[0]},
                        time_s=np.arange(len(frames)) * dt, near_m=NEAR, invalid_m=FAR)


def depth_rgb(z):
    """One shared log-depth scale. The 6 m sentinel is always black."""
    import numpy as np
    from .tof_reduce import NEAR, FAR

    stops = [.25, .55, 1., 2., 4., 6.]
    colors = [(255, 192, 74), (245, 239, 146), (67, 220, 190),
              (50, 141, 216), (66, 69, 163), (66, 34, 103)]
    valid = np.isfinite(z) & (z >= NEAR) & (z < FAR)
    values = np.log(np.where(valid, z, NEAR))
    rgb = np.stack([np.interp(values, np.log(stops), c) for c in zip(*colors)], -1).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def _safety_rgb(safety, observed):
    """Red to green at a fixed probability scale. Forward up, robot left on the left."""
    import numpy as np

    valid = observed & np.isfinite(safety) & (safety >= 0.) & (safety <= 1.)
    colors = [(227, 66, 65), (248, 193, 81), (39, 197, 122)]
    values = np.where(valid, safety, 0.)
    rgb = np.stack([np.interp(values, [0., .5, 1.], c) for c in zip(*colors)], -1).astype(np.uint8)
    rgb[~valid] = (95, 106, 122)
    return rgb[::-1, ::-1].copy()


def _safety_panel(canvas, d, frame):
    import numpy as np
    from PIL import Image
    from tools.overlay import label, AQUA, AMBER, MUTED

    from .play_risk import display_field

    sole = "foothold_safety" in frame
    green, seen = display_field(frame)
    rgb = _safety_rgb(green, seen)
    d.line((12, 288, 600, 288), fill="#33465c")
    canvas.paste(Image.fromarray(rgb).resize((192, 256), Image.Resampling.NEAREST), (12, 302))
    label(d, (224, 302), "NN SAFETY   /   TOYS ONLY" if sole else "NN TOY PROXIMITY", AQUA, 16, True)
    label(d, (224, 332), "P(no toy hit at sole / tire touchdown)" if sole else "Learned score from toy distance", size=14)
    scale = np.linspace(1., 0., 330)[None, :]
    bar = _safety_rgb(scale, np.ones_like(scale, dtype=bool))
    canvas.paste(Image.fromarray(bar).resize((330, 12)), (224, 367))
    label(d, (224, 384), "0%  hit" if sole else "1.0  near", size=13)
    label(d, (469, 384), "100%  clear" if sole else "0.0  far", size=13)
    d.rectangle((224, 415, 239, 430), fill=(95, 106, 122))
    label(d, (249, 413), f"Unknown    /    {seen.mean():.0%} observed", MUTED, 14)
    label(d, (224, 448), f"Top = front   Left = +Y   {128/seen.shape[0]:g} cm cells", size=14)
    label(d, (224, 473), "Last delivery   X -36..92   Y -48..48 cm" if seen.shape[0] == 64 else "X -36..92 cm      Y -48..48 cm", MUTED, 14)
    label(d, (224, 508), "Does not check reachability," if sole else "No touchdown probability", AMBER, 14, True)
    label(d, (224, 532), "leg or axle clearance." if sole else "head in this checkpoint.", AMBER, 14, True)


def _landing_panel(canvas, d, check):
    """Show the exact prior raster for the latest scored touchdown, never a later frame."""
    from PIL import Image
    from tools.overlay import label, AQUA, AMBER, MUTED

    d.line((12, 573, 600, 573), fill="#33465c")
    stats, event = check.reader.report(), check.last
    n = stats["sole_field_count"]
    label(d, (166, 588), f"TOUCHDOWN    {n} scored / {stats['sole_field_aligned_count']} aligned", AQUA, 15, True)
    if event is None:
        label(d, (166, 625), "Waiting for a landing in an observed cell.", MUTED, 14)
        return
    rgb = _safety_rgb(event["field"], event["seen"])
    canvas.paste(Image.fromarray(rgb).resize((132, 176), Image.Resampling.NEAREST), (14, 586))
    i, j = event["cell"]
    h, w = event["seen"].shape
    x, y = 14 + 132 * (1. - (j + .5) / w), 586 + 176 * (1. - (i + .5) / h)
    for r, color in ((8, "black"), (6, "white")):
        d.ellipse((x-r, y-r, x+r, y+r), outline=color, width=2)
    label(d, (166, 615), f"Map #{event['source_tick']}   /   {event['leg']} landed #{event['tick']}", MUTED, 14)
    actual = "TOY HIT" if event["hit"] else "CLEAR"
    label(d, (166, 642), f"Predicted safe {event['safety']:.1%}    {actual}",
          "#ff826e" if event["hit"] else "#6be0ab", 17, True)
    label(d, (166, 679), f"Mean safe {1.-stats['sole_field_pred']:.1%}    Measured {1.-stats['sole_field_actual']:.1%}", size=15)
    label(d, (166, 706), f"Brier {stats['sole_field_brier']:.4f}    Lower is better", size=14)
    count, hits, _ = check.bins[-1]
    label(d, (166, 734), f"Predicted >=90% safe    {int(hits)} toy hits / {int(count)} landings", AMBER, 14)


def panel(frame, check=None):
    import numpy as np
    from PIL import Image, ImageDraw
    from tools.overlay import label, AQUA, AMBER, MUTED

    has_field = "foothold_safety" in frame or "risk_field_prob" in frame
    canvas = Image.new("RGB", (612, 776 if check is not None else 572 if has_field else 288), "#0c1627")
    d = ImageDraw.Draw(canvas)
    label(d, (12, 10), "TOF   /   OPTICAL Z", AQUA, 14, True)
    flag = "NEW" if frame["fresh"] else "HOLD"
    label(d, (380, 10), f"{flag}    Exposure age {1000 * frame['age_s']:.0f} ms", AMBER, 13, True)
    for left, name, key in ((12, "V25  288 x 190", "raw_m"), (312, "Student  72 x 42", "policy_m")):
        z = frame[key]
        valid = (z < 6.).mean()
        label(d, (left, 35), name, size=13, bold=True)
        label(d, (left + 195, 35), f"{valid:5.1%} valid", MUTED, 12)
        image = Image.fromarray(depth_rgb(z)).resize((288, 190), Image.Resampling.NEAREST)
        canvas.paste(image, (left, 56))
    scale = np.geomspace(.25, 5.999, 180)[None, :]
    label(d, (12, 258), "0.25 m", size=12)
    canvas.paste(Image.fromarray(depth_rgb(scale)).resize((180, 9)), (65, 262))
    label(d, (253, 258), "6 m", size=12)
    d.rectangle((313, 260, 325, 272), fill="black", outline="#677589")
    label(d, (333, 258), "Invalid / no return", MUTED, 12)
    if has_field:
        _safety_panel(canvas, d, frame)
    if check is not None:
        _landing_panel(canvas, d, check)
    return canvas


def _project_footholds(points, qpos, mode, veto):
    """Display only. Memory is already aligned to the current heading, even on held frames."""
    import numpy as np
    from .foot_memory import POINTS

    latest = np.arange(len(points)) < POINTS
    mask = np.isfinite(points).all(axis=1) & (points[:, 2] != 0.)
    if mode == "latest":
        mask &= latest
    elif mode == "history":
        mask &= ~latest
    elif mode == "off":
        mask[:] = False
    if not veto:
        mask &= points[:, 2] > 0.
    # Free root quaternion is wxyz. Rotate (forward, left) by yaw only,
    # never applying body roll, pitch or a second latency correction.
    w, x, y, z = qpos[3:7]
    yaw = np.arctan2(2. * (w * z + x * y), 1. - 2. * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    xy = points[mask, :2] @ np.array([[c, s], [-s, c]]) + qpos[:2]
    return xy, latest[mask], points[mask, 2] < 0.


def _draw_footholds(scene, points, qpos, mode, veto):
    from tools.overlay import CYAN, G, GOLD, shape

    if mode == "off":
        return "Geometric points hidden"
    xy, latest, blocked = _project_footholds(points, qpos, mode, veto)
    for (x, y), new, rejected in zip(xy, latest, blocked):
        radius, height, color = (.017, .008, CYAN) if new else (.012, .003, GOLD)
        shape(scene, G.mjGEOM_CYLINDER, (radius, .001, 0.), (x, y, height), color)
        if rejected:
            shape(scene, G.mjGEOM_CYLINDER, (.65 * radius, .001, 0.),
                  (x, y, height + .0025), (1., .04, .05, 1.))
    status = f"red veto {blocked.sum()}" if veto else "vetoes hidden"
    return (f"ToF geometry [{mode}]   cyan latest {latest.sum()}   "
            f"gold history {(~latest).sum()}   {status}")


def _present_panel(window, frame, check):
    import mujoco
    import numpy as np
    from PIL import Image

    view = window.viewport
    size = (view.width, view.height) if view else None
    if frame is None or not size or min(size) < 100:
        window.clear_images()
        return 0
    image = panel(frame, check)
    height_fraction = .85 if check is not None else .63 if "risk_field_prob" in frame else .33
    scale = min(1.2, .42 * view.width / image.width, height_fraction * view.height / image.height)
    w, h = int(image.width * scale) // 4 * 4, int(image.height * scale)
    rect = mujoco.MjrRect(view.width - w - 10, view.height - h - 10, w, h)
    window.set_images((rect, np.asarray(image.resize((w, h), Image.Resampling.NEAREST))))
    return w


def _review_miss(window, frame, check, keys):
    """Keep the original pre-action scene, even when Lab auto-resets on that tick."""
    import mujoco

    _present_panel(window, frame, check)
    title = f"TOY HIT   {check.last['leg']} predicted {check.last['safety']:.1%} safe   /   Pre-action view   /   Space resume"
    window.set_texts([(int(mujoco.mjtFont.mjFONT_SHADOW), int(mujoco.mjtGridPos.mjGRID_TOPLEFT), title, "")])
    while window.is_running():
        window.sync()
        while keys:
            if keys.popleft() in (32, 262):
                return
        time.sleep(.04)


def show(window, model, data, env, step, title, camera, changed, paused, frame,
         *, points=None, mode="off", veto=True, network=None, check=None):
    import mujoco
    import numpy as np
    from . import play_risk
    from tools.lab_play import mirror
    from tools.overlay import draw_front_square, draw_waypoint
    from tools.sim_play import set_camera

    view = window.viewport
    size = (view.width, view.height) if view and view.width and view.height else None
    panel_width = _present_panel(window, frame, check)
    with window.lock():
        mirror(data, env.legs.state(), step, env.step_dt)
        mujoco.mj_forward(model, data)
        pos = data.qpos[:3]
        if changed:
            set_camera(window.cam, camera, pos, panel=frame is not None, viewport=size, half_width=env.legs.task.half_width,
                       front_square=env.legs.task.front_square, panel_width=panel_width)
        elif camera == "follow":
            window.cam.lookat[:] = pos + [.2, 0., -.13]
        window.user_scn.ngeom = 0
        if env.legs.task.front_square:
            draw_front_square(window.user_scn)
        x, y, yaw = env.legs.route[0, :3].tolist()
        draw_waypoint(window.user_scn, pos, target=(x, y), yaw=yaw, half_width=env.legs.task.half_width - .14)
        if network is not None:
            map_legend = play_risk.draw(window.user_scn, network, data.qpos, _safety_rgb)
        if points is not None:
            legend = _draw_footholds(window.user_scn, points, data.qpos, mode, veto)
    text = (title + f"\n{'PAUSED' if paused else 'RUN'}   {step}   {data.time:.2f} s"
            f"   X {pos[0]:.2f} m   vx {data.qvel[0]:.2f} m/s")
    if network is not None:
        text += "\n" + map_legend
    if points is not None and mode != "off":
        text += "\n" + legend
    if frame is not None and "future_prob" in frame:
        text += "\n120 ms  contact / >60 N   " + "   ".join(
            f"{leg} {p:.1%}/{hard:.1%}" for leg, (p, hard) in zip(("FL", "FR", "RL", "RR"), frame["future_prob"]))
    grid, font = mujoco.mjtGridPos, int(mujoco.mjtFont.mjFONT_SHADOW)
    window.set_texts([(font, int(grid.mjGRID_TOPLEFT), text, ""),
                      (font, int(grid.mjGRID_BOTTOMLEFT), HELP + NETWORK_HELP + (MEMORY_HELP if points is not None else ""), "")])
    window.sync()


def play(env, model, a, title):
    from . import play_risk
    from .distill_rollout import Stream
    from .vision_dr import V25_RAMP_STEPS

    class LiveStudent(Stream):
        # Prepare precisely one action at the displayed pose. While paused,
        # reuse its exposure, memory state and command without advancing Lab.
        def prepare(self, tick):
            legs = self.env.legs
            self.pending = super()._student(legs, legs.policy_state(), tick)
            return self.pending[1]

        def _student(self, legs, measured, control_steps, *, state=None):
            command, self.pending = self.pending, None
            return command

    keys = deque()
    paused, camera, changed, visible = a.paused, a.camera, True, a.tof
    has_memory = getattr(model, "foot_memory", None) is not None
    mode, veto, network = a.footholds, a.veto, a.network_map
    field = getattr(model, "risk_field", None)
    sole = bool(getattr(field, "sole", False))
    overrides = {name: getattr(a, name) for name in ("ablate_candidate", "foot_read") if getattr(a, name)}
    policy = "override" if overrides else "checkpoint"
    title = f"STUDENT ONLY   {title}   {a.sha256[:12]}"
    alpha = getattr(model, "ik_alpha", 0.)
    if hasattr(model, "_slow_trot_v1"):
        title += f"   {a.gait_hz:g} Hz   IK {alpha:g}" + (" ASSISTED" if alpha else "")
    action_profile = getattr(model, "action_profile", None)
    if action_profile:
        title += f"   Actions {action_profile}"
    if getattr(model, "risk_field", None) is not None:
        title += f"   Map {field.map_mode}"
        if getattr(getattr(model, "spatial_actor", None), "inputs", None) == "pure":
            title += "   Map: aux only"
    if overrides:
        title += "\nOVERRIDE   " + "   ".join(f"{key}={value}" for key, value in overrides.items())
    one_episode = a.once or a.headless or bool(a.dump_tof)

    def finish(reason):
        # Before the first executed tick, legs.info may belong to a previous episode.
        info = env.legs.info if step else None
        events = int(info["episode_toy_events"][0]) if info else 0
        peak = float(info["episode_peak_toy_force_n"][0]) if info else 0.
        audit = stream.control_audit()
        if audit["control_ticks"] != step:
            raise RuntimeError("Student action count does not match playback")
        result = dict(controller="student", student_only=True, episode=episode, control_audit=audit,
                      iteration=a.iteration, sha256=a.sha256, seed=a.seed, toys=a.toys, start_mode=a.start_mode,
                      front_square=a.front_square,
                      action_profile=action_profile, policy_mode=policy, policy_overrides=overrides,
                      ablate_candidate=a.ablate_candidate,
                      vision_dr=a.vision_dr, mix_i_dr=a.mix_i, full_dr=a.full_dr, actual_dr=dr,
                      physics_full_probability=a.full_share, vision_heavy_probability=a.heavy_probability,
                      steps=step, seconds=step * env.step_dt, reason=reason, toy_events=events, peak_force_n=peak,
                      truncated=reason in ("manual_reset", "closed", "truncated"),
                      goal=reason == "goal", gentle_goal=reason == "goal" and events <= 2 and peak <= 60.)
        if hasattr(model, "_slow_trot_v1"):
            result.update(ik_alpha=alpha, gait_hz=a.gait_hz, nominal_speed_mps=a.teacher_speed,
                          ik_pure_updates=model.ik_fade.pure_updates if model.ik_fade else a.iteration,
                          teacher_fraction=0., assisted=alpha > 0.,
                          risk_beta=model.spatial_actor.landing_reader.v4_beta.item())
        field = getattr(model, "risk_field", None)
        if field is not None:
            result.update(map_mode=field.map_mode, field_rank=field.sweep is not None,
                          field_target="sole_toy_touchdown" if sole else "toy_proximity")
        if check is not None and a.toys:
            result["landing_check"] = check.report()
        if has_memory:
            result["foot_read"] = model.foot_memory.read_mode
        if a.dump_tof and frames:
            save_frames(a.dump_tof, frames, env.step_dt)
            result["dump_tof"] = str(a.dump_tof)
        print(json.dumps(result, allow_nan=False), flush=True)
        return result

    with ExitStack() as stack:
        window = None
        if not a.headless:
            import mujoco
            from tools.sim_play import CAMERAS, open_viewer

            display = copy.copy(env.sim.mj_model)
            data = mujoco.MjData(display)
            window = stack.enter_context(open_viewer(display, data, keys.append))
            print(HELP + NETWORK_HELP + (MEMORY_HELP if has_memory else ""), flush=True)
        reset, episode, result = True, 0, None
        while not episode or window is None or window.is_running():
            start = time.monotonic()
            single = False
            while keys:
                key = keys.popleft()
                if key == 32:
                    paused = not paused
                elif key == 262:
                    paused = single = True
                elif key == ord("T"):
                    visible = not visible
                    changed = True
                elif key == ord("N"):
                    network = not network
                elif key == ord("M") and has_memory:
                    mode = MEMORY_VIEWS[(MEMORY_VIEWS.index(mode) + 1) % len(MEMORY_VIEWS)]
                elif key == ord("X") and has_memory:
                    veto = not veto
                elif key == ord("V"):
                    camera = CAMERAS[(CAMERAS.index(camera) + 1) % len(CAMERAS)]
                    changed = True
                elif key == ord("R") and not reset:
                    result = finish("manual_reset")
                    if one_episode:
                        return result
                    reset = True
            if reset:
                if episode:
                    env.reset()
                episode += 1
                env.begin_rollout(episode)
                stream = LiveStudent(env, None, model, a.seed, a.vision_dr,
                                     vision_seed_mode=a.vision_seed_mode, heavy_probability=a.heavy_probability)
                stream.require_student_only()
                stream.camera.enable_preview()
                stream.measure_field = sole
                check = play_risk.LandingCheck(stream.reset) if sole else None
                step, frames, prepared, reset = 0, [], False, False
            tick = V25_RAMP_STEPS + step
            if not prepared:
                obs = stream.prepare(tick)
                if step == 0:
                    dr = _live_dr(stream, a, tick)
                    physics = "full" if dr["dr_physics_full_share"] else "weak"
                    vision = "off" if a.vision_dr == "off" else ("strong" if dr["dr_vision_heavy_share"] else "light")
                    header = f"{title}\nEpisode {episode}   Physics {physics}   Vision {vision}   Display {a.speed:g}x"
                    if result:
                        header += (f"\nPrevious {result['reason']}   Events {result['toy_events']}"
                                   f"   Peak {result['peak_force_n']:.1f} N")
                    print(header, flush=True)
                frame = snapshot(stream.camera, obs) if window or a.dump_tof else None
                # Snapshot the memory used for this exact action before physics advances.
                # Pausing or toggling an overlay must never tick the student again.
                points = None
                if frame is not None:
                    play_risk.capture(model, stream.state, frame)
                if frame is not None and has_memory:
                    points = model.foothold_points(stream.state)[0].detach().float().cpu().numpy().copy()
                    if a.dump_tof:
                        read = model.foot_memory.cached(stream.state)[0].reshape(-1, 4)
                        frame["foot_bank"] = points
                        frame["foot_read"] = read.detach().float().cpu().numpy().copy()
                prepared = True
            if window:
                if not window.is_running():
                    break
                show(window, display, data, env, step, header, camera, changed, paused, frame if visible else None,
                     points=points, mode=mode, veto=veto, network=frame if network else None, check=check)
                changed = False
                delay = .04 if paused else env.step_dt / a.speed
                time.sleep(max(0., delay - (time.monotonic() - start)))
                if not window.is_running():
                    break
                if paused and not single:
                    continue
            row = stream._step(tick, None)
            if check is not None:
                missed = check.record(row, env.legs.info, step, frame if a.dump_tof else None)
                if missed and a.pause_on_miss:
                    _review_miss(window, frame, check, keys)
                    visible = changed = True
            if a.dump_tof:
                frames.append(frame)
            step += 1
            prepared = False
            done = bool(row["done"][0])
            if not done and (a.steps is None or step < a.steps):
                continue
            info = env.legs.info
            reason = next((k for k in ("numeric_reset", "goal", "fall", "outside", "timeout")
                           if done and bool(info[k][0])), "truncated")
            result = finish(reason)
            if one_episode:
                return result
            reset = True
        if not reset:
            return finish("closed")


def main(argv=None):
    opts = options(argv)
    from .distill import resolve_toy, read_student, _apply_spatial_options, _model_limits
    resolve_toy(opts.toy_root)
    import torch
    import warp as wp
    from .distill_env import scene

    torch.set_num_threads(2)
    wp.init()
    with ExitStack() as stack, torch.no_grad():
        if opts.device.startswith("cuda"):
            stack.enter_context(torch.cuda.device(opts.device))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            stack.enter_context(torch.cuda.stream(stream))
            stack.enter_context(wp.ScopedStream(wp.stream_from_torch(stream)))
        stack.enter_context(wp.ScopedDevice(opts.device))
        model, ck = read_student(opts.checkpoint.expanduser())
        if opts.require_zero_ik and model.ik_alpha != 0.:
            raise ValueError("This checkpoint still uses IK assistance")
        a = configuration(opts, ck)
        _apply_spatial_options(model, a)
        if a.require_safety_map and not a.collect_sole:
            raise ValueError("No learned sole/tire touchdown probability in this checkpoint. "
                             "Use K-Footholds V2 or omit --require-safety-map and --pause-on-miss "
                             "to see the available predictions.")
        a.iteration = ck["iteration"]
        a.sha256 = ck["sha256"]
        model.to(a.device).eval()
        torch.manual_seed(a.seed)
        env = scene(a, a.seed, a.toys, None)
        stack.callback(env.close)
        _model_limits(model, env.legs)
        title = f"FMN   #{a.iteration}   {a.student_gait}   {a.toys} toys   seed {a.seed}   {a.vision_dr}   {a.start_mode}"
        if a.front_square:
            title += "   front square"
        return play(env, model, a, title)


if __name__ == "__main__":
    main()
