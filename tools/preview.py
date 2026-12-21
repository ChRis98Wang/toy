"""Render a full view of the collision scene from the same MJCF the simulation runs."""

from pathlib import Path
import argparse
import sys

import mujoco
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1.course import layout
from t1.visual import display_model
from tools.overlay import draw_waypoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--toys", type=int, default=112)
    p.add_argument("--waypoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out", type=Path, default=Path("runs/course.png"))
    args = p.parse_args()
    model = display_model(layout(args.seed, args.toys))
    model.vis.global_.offwidth = 1500
    model.vis.global_.offheight = 850
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [1.36, 0, 0.09]
    cam.distance, cam.azimuth, cam.elevation = 3.1, 68.0, -37.0
    with mujoco.Renderer(model, width=1500, height=850) as renderer:
        renderer.update_scene(data, camera=cam)
        if args.waypoint:
            draw_waypoint(renderer.scene, data.qpos)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        Image.fromarray(renderer.render()).save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
