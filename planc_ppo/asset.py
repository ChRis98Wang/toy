"""Build a floating T1 collision-only USD from the local T1-V2 URDF.

The USD has no floor, no motor drives and no mesh references. Keep it outside
version control. This tool needs OpenUSD, NumPy and SciPy only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

BODY = "/T1/"
LEGS = ("FL", "FR", "RL", "RR")
WHEELS = ("RL_FOOT_Joint", "RR_FOOT_Joint")
ACTIVE = tuple(f"{l}_{j}_Joint" for l in LEGS for j in ("HIP_ROLL", "HIP_PITCH", "KNEE"))


def xyz(s):
    x = np.array([float(v) for v in s.split()])
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Expected three finite coordinates")
    return x


def frame(node):
    origin = node.find("origin")
    attrs = {} if origin is None else origin.attrib
    return xyz(attrs.get("xyz", "0 0 0")), Rotation.from_euler("xyz", xyz(attrs.get("rpy", "0 0 0")))


def principal(link):
    inertial = link.find("inertial")
    com, orientation = frame(inertial)
    mass = float(inertial.find("mass").attrib["value"])
    d = inertial.find("inertia").attrib
    inertia = np.array([[float(d["i"+min(i,j)+max(i,j)]) for j in "xyz"] for i in "xyz"])
    values, axes = np.linalg.eigh(inertia)
    if values.min() <= 0 or mass <= 0:
        raise ValueError(f"Nonphysical inertia for {link.get('name')}")
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return mass, com, values, orientation * Rotation.from_matrix(axes)


def build(urdf: Path, out: Path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics as P, UsdShade

    if out.exists():
        raise FileExistsError(f"Use a new USD path: {out}")
    if out.suffix not in {".usda", ".usdc", ".usd"}:
        raise ValueError("Select a USD output file")
    root = ET.parse(urdf).getroot()
    links = {n.attrib["name"]: n for n in root.findall("link")}
    joints = {n.attrib["name"]: n for n in root.findall("joint")}
    if len(links) != 17 or set(joints) != set(ACTIVE + WHEELS + ("FL_FOOT_Joint", "FR_FOOT_Joint")):
        raise ValueError("This exporter expects the T1-V2 articulation")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    P.SetStageKilogramsPerUnit(stage, 1.0)
    body = UsdGeom.Xform.Define(stage, "/T1").GetPrim()
    stage.SetDefaultPrim(body)
    P.ArticulationRootAPI.Apply(body)
    material = UsdShade.Material.Define(stage, "/T1/material")
    mat = P.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(0.8)
    mat.CreateDynamicFrictionAttr(0.8)
    mat.CreateRestitutionAttr(0.)
    poses = {"BASELINK": (np.zeros(3), Rotation.identity())}
    parents = {n.find("child").get("link"): n for n in joints.values()}

    def pose(name):
        if name not in poses:
            joint = parents[name]
            p, r = pose(joint.find("parent").get("link"))
            x, q = frame(joint)
            poses[name] = (p + r.apply(x), r * q)
        return poses[name]

    def quat(rot):
        return Gf.Quatf(*map(float, np.roll(rot.as_quat(), 1)))

    def tr(prim, p, r):
        x = UsdGeom.Xformable(prim)
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
        x.AddOrientOp().Set(quat(r))

    mass_total, collisions = 0., 0
    for name, link in links.items():
        prim = UsdGeom.Xform.Define(stage, BODY + name).GetPrim()
        tr(prim, *pose(name))
        P.RigidBodyAPI.Apply(prim)
        mass, com, moments, rotation = principal(link)
        mass_total += mass
        api = P.MassAPI.Apply(prim)
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, moments)))
        api.CreatePrincipalAxesAttr(quat(rotation))
        for i, geom in enumerate(link.findall("collision")):
            shape, = list(geom.find("geometry"))
            path = BODY + name + f"/collision_{i}"
            if shape.tag == "box":
                obj = UsdGeom.Cube.Define(stage, path)
                obj.CreateSizeAttr(1.)
            elif shape.tag == "cylinder":
                obj = UsdGeom.Cylinder.Define(stage, path)
                obj.CreateRadiusAttr(float(shape.attrib["radius"]))
                obj.CreateHeightAttr(float(shape.attrib["length"]))
                obj.CreateAxisAttr("Z")
            else:
                raise ValueError(f"Missing exporter for collision type {shape.tag}")
            tr(obj.GetPrim(), *frame(geom))
            if shape.tag == "box":
                obj.AddScaleOp().Set(Gf.Vec3f(*map(float, xyz(shape.get("size")))))
            P.CollisionAPI.Apply(obj.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(material, materialPurpose="physics")
            collisions += 1
    if abs(mass_total - 16.190977) > 1e-4:
        raise ValueError(f"T1 mass mismatch: {mass_total}")
    UsdGeom.Scope.Define(stage, "/T1/joints")
    for name, j in joints.items():
        path = BODY + "joints/" + name
        if j.get("type") == "fixed":
            joint = P.FixedJoint.Define(stage, path)
        else:
            joint = P.RevoluteJoint.Define(stage, path)
            axis = xyz(j.find("axis").get("xyz"))
            if not np.array_equal(axis, [1, 0, 0] if "ROLL" in name else [0, 1, 0]):
                raise ValueError(f"Unexpected joint axis {name}")
            joint.CreateAxisAttr("X" if axis[0] else "Y")
            if name not in WHEELS:
                lim = j.find("limit")
                joint.CreateLowerLimitAttr(float(np.degrees(float(lim.get("lower")))))
                joint.CreateUpperLimitAttr(float(np.degrees(float(lim.get("upper")))))
        parent, child = [j.find(tag).get("link") for tag in ("parent", "child")]
        joint.CreateBody0Rel().SetTargets([BODY + parent])
        joint.CreateBody1Rel().SetTargets([BODY + child])
        p, r = frame(j)
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, p)))
        joint.CreateLocalRot0Attr(quat(r))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.))
        joint.CreateCollisionEnabledAttr(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(out)):
        raise RuntimeError("USD export failed")
    saved = Usd.Stage.Open(str(out))
    if sum(p.HasAPI(P.RigidBodyAPI) for p in saved.Traverse()) != 17:
        raise RuntimeError("Missing rigid bodies after export")
    return dict(links=len(links), collision_shapes=collisions, mass_kg=mass_total,
                motors=ACTIVE, passive=WHEELS, fixed_front_joints=2,
                urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
                usd_sha256=hashlib.sha256(out.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.urdf is None:
        if not os.getenv("T1_ROM_DIR"):
            parser.error("Set T1_ROM_DIR or specify --urdf")
        args.urdf = Path(os.environ["T1_ROM_DIR"]) / "T1-V2.urdf"
    print(json.dumps(build(args.urdf, args.output), indent=2))


if __name__ == "__main__":
    main()
