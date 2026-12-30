"""Record native V5-Direct Play, with one aligned control audit per tick."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

from observe import CODE, LEGS, OUTPUT, WORK, run_dir, snapshot, source, stamp, store

VIEW = (640, 480)
VIDEO = (960, 550)
FPS = 25
STRIDE = 2
DT = .02


def encoder():
    fallback = WORK.parent / "local/video/ffmpeg"
    return os.environ.get("FFMPEG") or shutil.which("ffmpeg") or str(fallback)


def encode(video):
    return [encoder(), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{VIDEO[0]}x{VIDEO[1]}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]


def prepare():
    required = {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void",
                "LIBGL_ALWAYS_SOFTWARE": "1", "GALLIUM_DRIVER": "llvmpipe"}
    if any(os.environ.get(key) != value for key, value in required.items()):
        raise RuntimeError("Use bash ops/play.sh for CPU and Mesa software rendering")
    from forget_me_not.t1 import distill_play as native
    from forget_me_not.t1.distill import resolve_toy
    resolve_toy(CODE)
    return native


class Film:
    def __init__(self, stack, toys):
        import mujoco as mj
        from OpenGL import GL
        from t1.visual import display_model

        self.m = display_model(toys)
        if self.m.nmesh <= 0:
            raise RuntimeError("Full-body T1 mesh assets are required")
        self.d = mj.MjData(self.m)
        self.camera = mj.MjvCamera()
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = VIEW
        self.renderer = mj.Renderer(self.m, width=VIEW[0], height=VIEW[1], max_geom=4096)
        stack.callback(self.renderer.close)
        self.renderer._gl_context.make_current()
        self.driver = GL.glGetString(GL.GL_RENDERER).decode()
        if "llvmpipe" not in self.driver.lower():
            raise RuntimeError(f"Unexpected OpenGL renderer: {self.driver}")

    def scene(self, step, env=None):
        import mujoco as mj
        from tools.lab_play import mirror
        from tools.overlay import draw_front_square, draw_waypoint
        from tools.sim_play import set_camera

        if env is None:
            mj.mj_resetDataKeyframe(self.m, self.d, 0)
        else:
            mirror(self.d, env.legs.state(), step, env.step_dt)
        mj.mj_forward(self.m, self.d)
        set_camera(self.camera, "follow", self.d.qpos[:3])
        self.renderer.update_scene(self.d, camera=self.camera)
        scene = self.renderer.scene
        if env is not None:
            if env.legs.task.front_square:
                draw_front_square(scene)
            x, y, yaw = env.legs.route[0, :3].tolist()
            draw_waypoint(scene, self.d.qpos[:3], target=(x, y), yaw=yaw,
                          half_width=env.legs.task.half_width - .14)
        return self.renderer.render()


def compose(rgb, frame, depth_rgb, title, step, empty):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", VIDEO, "#101824")
    canvas.paste(Image.fromarray(rgb), (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    muted, white = "#adc0d2", "#eef6fc"
    draw.rectangle((0, 0, 640, 34), fill="#101824")
    draw.text((12, 8), title, font=font, fill=white)
    for key, label, y in (("raw_m", "Raw ToF 288 x 190", 12), ("policy_m", "Policy depth 72 x 42", 246)):
        draw.text((656, y), label, font=font, fill=white)
        image = Image.fromarray(depth_rgb(np.squeeze(frame[key]))).resize((288, 190), Image.Resampling.NEAREST)
        canvas.paste(image, (656, y + 27))
    draw.text((656, 469), f"ToF age {frame['age_s'] * 1000:.0f} ms   "
              f"{'fresh' if frame['fresh'] else 'held'}", font=font, fill=muted)
    draw.rectangle((0, 458, 640, 480), fill="#101824")
    draw.text((12, 465), f"{step * DT:6.2f} s   X {frame['base_x_m']:+.2f} m   "
              f"Net X {frame['episode_dx_m']:+.2f} m   Toy events {frame['episode_toy_events']}   "
              f"Peak {frame['episode_peak_toy_force_n']:.1f} N", font=font, fill=white)
    draw.text((12, 495), "200 ms center/base query   FOOT >0.5 N / whole leg / hard >60 N",
              font=font, fill=muted)
    if empty:
        draw.text((690, 495), "Empty course: risk unassessed", font=font, fill="#ffce89")
    for i, leg in enumerate(LEGS):
        risk = frame["v5_path_prob"][i, 0]
        value = " / ".join(f"{p:.1%}" for p in risk) if frame["v5_path_active"][i, 0] else "unavailable"
        draw.text((12 + i * 237, 523), f"{leg.upper()} {value}", font=font, fill=white)
    return canvas.tobytes()


def static_check():
    import numpy as np
    from t1.course import layout

    native = prepare()
    with ExitStack() as stack:
        film = Film(stack, layout(31517, 8, "deploy", 1.1, "rich", front_square=True))
        image = film.scene(0)
        if image.shape != (*VIEW[::-1], 3) or np.std(image) <= 1.:
            raise RuntimeError("Unexpected full-body render")
        command = encode(os.devnull)[:-3] + ["-f", "null", "-"]
        command[command.index("-s") + 1] = f"{VIEW[0]}x{VIEW[1]}"
        subprocess.run(command, input=image.tobytes(), check=True)
        print(json.dumps(dict(status="ok", static_only=True, renderer=film.driver, meshes=film.m.nmesh,
                              frame=image.shape, native=native.__file__)))


def record(out, *, steps, require_zero, fixture, toys=None):
    import numpy as np

    native = prepare()
    from forget_me_not.t1 import play_risk
    from forget_me_not.t1.distill_rollout import Stream
    from forget_me_not.t1.landing_geometry import PATH_ARMS
    from forget_me_not.t1.tof_reduce import RAW_SHAPE, POLICY_SHAPE

    student, video, tof = out / "student.pt", out / "preview.mp4", out / "tof.npz"
    command = ["--toy-root", str(CODE), "--checkpoint", str(student), "--device", "cpu", "--headless",
               "--full-dr", "--dump-tof", str(tof)]
    if steps is not None:
        command.extend(["--steps", str(steps)])
    if toys is not None:
        command.extend(["--toys", str(toys)])
    if require_zero:
        command.append("--require-zero-ik")
    configuration = native.configuration
    original_play, original_snapshot = native.play, native.snapshot
    original_capture, original_step = play_risk.capture, Stream._step
    digests = {key: hashlib.sha256() for key in ("raw_m", "policy_m", "v5_path_prob", "v5_path_active")}

    def checked_configuration(options, ck):
        if ck["config"].get("v5_direct") is not True:
            raise ValueError("Play requires a fresh V5-Direct checkpoint")
        options.start_mode = ck["config"].get("start_mode", "mixed")
        return configuration(options, ck)

    def filmed(env, model, args, title):
        if str(env.device) != "cpu" or env.num_envs != 1 or abs(env.step_dt - DT) > 1e-7:
            raise RuntimeError("Play requires one CPU lane with a 50 Hz control period")
        alpha = model.ik_alpha
        beta = model.spatial_actor.landing_reader.v4_beta.item()
        label = "IK ASSISTED" if alpha > 0. else "ZERO IK"
        if fixture:
            label += " | FIXTURE"
        caption = f"V5-Direct #{args.iteration}  {label}  alpha={alpha:.4g}  beta={beta:.4g}  {args.gait_hz:g} Hz / {args.toys} toys"
        pending = rgb = None
        tick = 0

        def take_snapshot(camera, row):
            digests["raw_m"].update(camera.raw_image[0].numpy().tobytes())
            digests["policy_m"].update(row["depth"][0].numpy().tobytes())
            return original_snapshot(camera, row)

        def capture(policy, state, frame):
            nonlocal pending, rgb
            original_capture(policy, state, frame)
            risk = policy.risk_field._last_trajectory[0].cpu().numpy()
            if risk.shape != (4, 10, 4) or not np.isfinite(risk).all():
                raise RuntimeError("Missing issued V5 trajectory forecast")
            active = risk[..., 3] > .5
            p = risk[..., :3]
            if ((p < 0.) | (p > 1.)).any():
                raise RuntimeError("Invalid issued probability")
            frame["v5_path_active"] = active
            frame["v5_path_prob"] = np.where(active[..., None], p, np.nan).astype(np.float32)
            for key in ("v5_path_prob", "v5_path_active"):
                digests[key].update(frame[key].tobytes())
            pos = env.legs.state()[0][0]
            frame["base_x_m"] = float(pos[0])
            frame["base_y_m"] = float(pos[1])
            frame["target_xy_m"] = env.legs.route[0, :2].cpu().numpy().copy()
            pending = frame
            if tick % STRIDE == 0:
                rgb = film.scene(tick, env)

        def step(stream, control_step, weight):
            nonlocal tick, pending, rgb
            row = original_step(stream, control_step, weight)
            info = env.legs.info
            for key in ("episode_dx_m", "episode_peak_toy_force_n", "toy_contact_s"):
                pending[key] = float(info[key][0])
            pending["episode_toy_events"] = int(info["episode_toy_events"][0])
            for key in ("foot_toy_peak_n", "leg_toy_peak_n", "sole_toy_peak_n", "sole_surface_peak_n"):
                pending[key] = info[key][0].cpu().numpy().copy()
            if rgb is not None:
                pipe.stdin.write(compose(rgb, pending, native.depth_rgb, caption, tick, not args.toys))
            tick += 1
            pending = rgb = None
            return row

        with ExitStack() as stack:
            film = Film(stack, env.legs.task.toys)
            stack.enter_context(patch.object(native, "snapshot", take_snapshot))
            stack.enter_context(patch.object(play_risk, "capture", capture))
            stack.enter_context(patch.object(Stream, "_step", step))
            pipe = stack.enter_context(subprocess.Popen(encode(video), stdin=subprocess.PIPE))
            result = original_play(env, model, args, title)
        audit = result["control_audit"]
        if (pipe.returncode or result["steps"] != tick or not result["student_only"]
                or result["policy_mode"] != "checkpoint" or audit["control_ticks"] != tick
                or audit["teacher_commands"] != 0 or audit["student_commands"] != tick):
            raise RuntimeError("Failed encoder or mismatched native playback audit")
        result.update(renderer=film.driver, meshes=film.m.nmesh, video_fps=FPS, video_tick_stride=STRIDE,
                      device="cpu", ik_alpha=alpha, v4_beta=beta, ik_assisted=alpha > 0., caption=caption,
                      risk_status="unassessed_replay_only" if args.toys else "unassessed_empty_course")
        return result

    with patch.object(native, "configuration", checked_configuration), patch.object(native, "play", filmed):
        result = native.main(command)
    n = result["steps"]
    with np.load(tof) as data:
        np.testing.assert_allclose(data["time_s"], np.arange(n) * DT, rtol=1e-6)
        for key, shape in (("raw_m", RAW_SHAPE), ("policy_m", POLICY_SHAPE),
                           ("v5_path_prob", (4, 10, 3)), ("v5_path_active", (4, 10))):
            sample = data[key]
            if sample.shape[0] != n or sample.shape[-len(shape):] != shape:
                raise RuntimeError(f"Wrong stored {key} dimensions: {sample.shape}")
            actual = hashlib.sha256(np.ascontiguousarray(sample)).hexdigest()
            if actual != digests[key].hexdigest():
                raise RuntimeError(f"Stored {key} differs from live data")
            result[key] = dict(shape=sample.shape, sha256=actual)
        result["fresh_frames"] = int(data["fresh"].sum())
        result["policy_fresh_frames"] = int(data["policy_fresh"].sum())
        result["final_dx_m"] = float(data["episode_dx_m"][-1])
        result["foot_toy_peak_n"] = data["foot_toy_peak_n"].max(axis=0).tolist()
        result["leg_toy_peak_n"] = data["leg_toy_peak_n"].max(axis=0).tolist()
        result["risk_active_query_ticks"] = data["v5_path_active"].sum(axis=(0, 2)).tolist()
    decoded = subprocess.check_output([encoder(), "-v", "error", "-xerror", "-threads", "1", "-i", str(video),
                                       "-progress", "pipe:1", "-f", "null", "-"], text=True)
    frames = int(decoded.rsplit("frame=", 1)[-1].splitlines()[0])
    if frames != (n + STRIDE - 1) // STRIDE:
        raise RuntimeError("Decoded video duration disagrees with control ticks")
    result.update(video_frames=frames, video=str(video), argv=command, risk_probability_axes={
        "legs": LEGS, "queries": PATH_ARMS[2:], "channels": ("foot_toy", "whole_leg_toy", "hard_toy"),
        "window_ms": 200}, nominal_module_loaded="forget_me_not.t1.nominal_gait" in sys.modules)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=run_dir, nargs="?")
    parser.add_argument("--check", action="store_true", help="Static render and encode only")
    parser.add_argument("--offline", action="store_true", help="Replay a supplied candidate run without a live PID")
    parser.add_argument("--require-zero", action="store_true", help="Require a complete zero-IK episode")
    parser.add_argument("--steps", type=int, help="Positive tick cap for an offline smoke test")
    parser.add_argument("--toys", type=int, help="Override layout density for an offline observation")
    args = parser.parse_args()
    if args.check:
        if args.run or args.offline or args.require_zero or args.steps is not None or args.toys is not None:
            parser.error("--check takes no other options")
        return static_check()
    if not args.run or (not args.offline and (args.require_zero or args.steps is not None or args.toys is not None)):
        parser.error("Provide a run path. Test overrides require --offline.")
    if args.steps is not None and (args.steps <= 0 or args.require_zero):
        parser.error("--steps requires a positive value and cannot be combined with --require-zero")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".play.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.offline:
                raise RuntimeError("Another candidate replay is active")
            print("Skipped: another candidate replay is active")
            return
        card = snapshot(args.run)
        through = card["training_progress"].get("through", 0)
        if not args.offline:
            if card["fixture_only"] or card["status"] != "running" or not through:
                print(f"Skipped: status={card['status']}, saved={through}, fixture={card['fixture_only']}")
                return
            if shutil.disk_usage(OUTPUT).free < 20 * 2**30:
                raise RuntimeError("Local disk reserve below 20 GiB")
            memory_kib = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
            if memory_kib < 8 * 1024**2:
                raise RuntimeError("Available memory below 8 GiB")
        home = OUTPUT / args.run.name
        out = home / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        out.mkdir(parents=True)
        latest = home / ("offline_latest.json" if args.offline else "replay_latest.json")
        try:
            os.link(source(args.run, "student.pt"), out / "student.pt", follow_symlinks=False)
            result = record(out, steps=args.steps, require_zero=args.require_zero, fixture=card["fixture_only"],
                            toys=args.toys)
            if args.require_zero and (result["ik_alpha"] != 0. or result["truncated"] or result["nominal_module_loaded"]):
                raise RuntimeError("Need a complete zero-IK playback with no nominal module")
            result.update(status="ok", updated=stamp(), directory=str(out), run=str(args.run), offline=args.offline,
                          saved_iteration_at_start=through, fixture_only=card["fixture_only"],
                          layout_toys_overridden=args.toys is not None)
            store(out / "play.json", result)
            store(latest, result)
            print(out / "play.json")
        except Exception as exc:
            store(latest, dict(status="error", updated=stamp(), directory=str(out), error=repr(exc)))
            raise


if __name__ == "__main__":
    main()
