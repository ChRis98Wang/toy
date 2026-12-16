"""Read-only MuJoCo model audit. No mjlab, TGI or Isaac imports here."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np


# The supplied reference kit ships as a directory of scripts, not an installed
# package. Verify the original manifest before resolving its sibling imports.
_MANIFEST_SHA256 = "5162ad02eeca81e13405c60a46b95276661b3711ac3301c512f5212887febd18"
LEGS = ("FL", "FR", "RL", "RR")
MOTORS = tuple(f"{leg}_{axis}" for leg in LEGS for axis in ("HIP_ROLL", "HIP_PITCH", "KNEE"))
WHEELS = ("RL_FOOT_Joint", "RR_FOOT_Joint")
SUBSTEPS = 10
DT = 0.002
CONTROL_DT = SUBSTEPS * DT


def reference_kit():
    """Load the pinned reference in the offline validator only, leaving sys.path alone."""
    location = os.environ.get("T1_ROM_DIR")
    if not location:
        raise ValueError("Set T1_ROM_DIR to the extracted T1_RoM directory outside this repository")
    root = Path(location).expanduser().resolve(strict=True)
    manifest = (root / "SHA256SUMS").read_bytes()
    if sha256(manifest).hexdigest() != _MANIFEST_SHA256:
        raise ValueError("Unexpected T1_RoM reference version. Check the original archive.")
    expected = {name: digest for digest, name in (line.split() for line in manifest.decode().splitlines())}
    scripts = ("full", "rom", "rig", "test_cases", "validation", "foot_test")
    inputs = ("t1.xml", "T1-V2.urdf", "results/template.npz", *(name + ".py" for name in scripts))
    checked = {}
    for name in inputs:
        data = (root / name).read_bytes()
        if sha256(data).hexdigest() != expected[name]:
            raise ValueError(f"Reference checksum mismatch: {name}. Use the pristine reference copy.")
        checked[name] = data
    # These modules import one another by simple name. Avoid imports from the
    # current directory and stale bytecode. Restore all names, including 'rom'.
    original = {name: sys.modules.get(name) for name in scripts}
    modules = {}
    try:
        for name in scripts:
            filename = str(root / (name + ".py"))
            module = ModuleType(name)
            module.__file__ = filename
            modules[name] = sys.modules[name] = module
            exec(compile(checked[name + ".py"], filename, "exec"), vars(module))
    finally:
        for name, prior in original.items():
            if prior is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior
    return SimpleNamespace(root=root, **modules)


def _check_clock(kit, m, qpos, ids):
    """Verify a complete 50 Hz hold, recomputing PD at every integration step."""
    import mujoco as mj
    d = mj.MjData(m)
    d.qpos[:] = qpos
    target = kit.full.gait(0., speed=0., lift=0.)
    samples = []
    wrench = np.empty(6)
    for tick in range(SUBSTEPS):
        pd = 80.*(target-d.qpos[7+kit.full.ACT]) - 4.*d.qvel[6+kit.full.ACT]
        kit.full.pd_step(m, d, target)
        np.testing.assert_allclose(d.ctrl, np.clip(pd, -32., 32.))
        np.testing.assert_allclose(d.time, (tick+1)*DT)
        normal = np.zeros(4)
        for j, contact in enumerate(d.contact):
            g0, g1 = contact.geom
            other = g1 if g0 == 0 else g0
            if 0 in (g0, g1) and other in ids:
                mj.mj_contactForce(m, d, j, wrench)
                normal[ids.index(other)] += wrench[0]
        samples.append(normal)
    if not np.all(np.asarray(samples) > 1.):
        raise ValueError("Expected persistent four-foot loading in the settled reference pose")
    return np.array(samples).tolist()


def audit(kit):
    """Check the model actually compiled, including inertial and motor indexing."""
    import mujoco as mj

    m = kit.full.model()
    if (m.nbody - 1, m.nq, m.nv, m.nu) != (17, 21, 20, 12):
        raise ValueError("Expected T1-V2 with 17 inertial links, free base, 14 joints and 12 motors")
    np.testing.assert_allclose([m.opt.timestep, kit.full.CTRL, m.body_mass.sum()],
                               [DT, CONTROL_DT, 16.190977], atol=1e-10, rtol=0)
    if tuple(m.actuator(i).name for i in range(m.nu)) != MOTORS:
        raise ValueError("T1 motor order differs from the supplied reference")
    joint_ids = [m.joint(n + "_Joint").id for n in MOTORS]
    wheel_ids = [m.joint(n).id for n in WHEELS]
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], joint_ids)
    np.testing.assert_array_equal(m.jnt_dofadr[joint_ids], 6 + kit.full.ACT)
    np.testing.assert_array_equal(m.jnt_dofadr[wheel_ids], np.array([15, 19]))
    np.testing.assert_allclose(m.dof_damping[m.jnt_dofadr[wheel_ids]], 0.5)
    np.testing.assert_allclose(m.actuator_ctrlrange, np.tile([-32., 32.], (12, 1)))
    np.testing.assert_allclose(m.actuator_gear[:, 0], 1.)
    np.testing.assert_allclose(m.actuator_biasprm, 0.)
    if m.geom("ground").id != 0 or np.sum(m.geom_type == mj.mjtGeom.mjGEOM_PLANE) != 1:
        raise ValueError("Expected exactly one ground plane at geometry zero")
    ids = [m.geom(leg + "_FOOT_Link_0").id for leg in LEGS]
    np.testing.assert_array_equal(m.geom_type[ids], int(mj.mjtGeom.mjGEOM_CYLINDER))
    np.testing.assert_allclose(m.geom_size[ids, :2], [[.022, .0125]]*2 + [[.070, .015]]*2)
    rom = kit.rig.reduction(m)
    props = kit.rig.properties(m, rom)  # Includes URDF inertia and energy cross-check.
    np.testing.assert_allclose(rom.J, [.000837001, .000842], atol=1e-10, rtol=0)
    d = mj.MjData(m)
    d.qpos[:] = props["settled_qpos"]
    mj.mj_forward(m, d)
    axes = d.xaxis[wheel_ids]
    if np.any(axes[:, 1] < .95):
        raise ValueError("Unexpected rear wheel orientation")
    gauge = kit.foot_test.static_test(m, rom, props)
    if [gauge[k]["feasible"] for k in ("FL+FR+RL+RR", "FL+RR", "FR+RL")] != [True, False, False]:
        raise ValueError("Static feasibility does not match the certified reference")
    report = dict(
        engine="MuJoCo", version=mj.__version__, physics_hz=1 / DT, control_hz=1 / CONTROL_DT,
        substeps=SUBSTEPS, kp=80., kd=4., effort_limit_Nm=32.,
        actuator_joint_order=[m.joint(j).name for j in joint_ids],
        passive_wheels=WHEELS, geom_order=LEGS,
        foot_centres_world_m=d.geom_xpos[ids].tolist(),
        foot_rotation_world=d.geom_xmat[ids].reshape(4,3,3).tolist(),
        settled_normal_loads_by_substep_N=_check_clock(kit, m, props["settled_qpos"], ids),
        cylinder_radius_halfwidth_m=m.geom_size[ids, :2].tolist(),
        wheel_axes_world=axes.tolist(), physical_properties=props, static_lp=gauge,
    )
    return m, report


def write_report(result, output=None):
    text = json.dumps(result, indent=2, allow_nan=False)
    if output is None:
        print(text)
    else:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"Wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    _, result = audit(reference_kit())
    write_report(result, args.output)
