"""Optional toy course variants. Ranges are simulation pilots, not hardware fits."""

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random


@dataclass(frozen=True)
class Profile:
    toy_scale: tuple[float, float]
    density_scale: tuple[float, float]
    tangential_scale: tuple[float, float]


PROFILES = {
    "pilot": Profile((0.93, 1.00), (0.97, 1.03), (0.90, 1.10)),
    "holdout": Profile((0.85, 0.92), (1.04, 1.07), (0.80, 0.89)),
}
TRAIN_PROFILES = ("off", "pilot", "dynamics", "deploy")
EVAL_PROFILES = ("off", *PROFILES, "dynamics", "deploy")
DR_VERSION = 1
DYNAMICS_VERSION = 2
DEPLOY_VERSION = 1


def sub_seed(seed, domain, *, version=DR_VERSION):
    return int.from_bytes(
        hashlib.blake2b(f"toy-dr-v{version}:{seed}:{domain}".encode(), digest_size=8).digest(),
        "big",
    ) % (2**63)


def add_option(parser, *, evaluation=False):
    parser.add_argument(
        "--dr-profile",
        choices=EVAL_PROFILES if evaluation else TRAIN_PROFILES,
        default="off",
        help="Opt in to Toy simulation DR; default preserves nominal course and physics.",
    )


def compile_robot(root, name, seed):
    if name in ("off", "dynamics", "deploy"):
        return
    rng = random.Random(sub_seed(seed, "density"))
    for inertial in root.iter("inertial"):
        scale = rng.uniform(*PROFILES[name].density_scale)
        inertial.set("mass", str(float(inertial.get("mass")) * scale))
        diagonal = inertial.get("diaginertia").split()
        inertial.set("diaginertia", " ".join(str(float(value) * scale) for value in diagonal))


def checkpoint_config(name):
    if name == "deploy":
        return {"profile": name, "version": DEPLOY_VERSION}
    if name == "dynamics":
        return {"profile": name, "version": DYNAMICS_VERSION}
    return None if name == "off" else {"profile": name, "version": DR_VERSION}


def pack_checkpoint(name):
    cfg = checkpoint_config(name)
    return {} if cfg is None else {"domain": cfg}


def check_checkpoint(checkpoint, name):
    if checkpoint is not None and checkpoint.get("domain") != checkpoint_config(name):
        raise ValueError("Checkpoint DR profile/version differs; continue its original configuration")


def manifest(env, name, seed, toys, *, evaluation=False, stage=None):
    # Isaac Lab source installs may provide mujoco-core without a "mujoco"
    # distribution record. Report the library the simulator actually loaded.
    import mujoco
    backend = "isaaclab" if getattr(env, "lab_backend", False) else "mjlab"
    legs = env.action_manager.get_term("legs")
    native = env.sim.mj_model
    tangential = env.sim.model.geom_friction[:4, :, 0].detach().cpu()
    # The vector can be expanded per lane by the event. Use representative named geoms.
    ids = {
        n: next((i for i in range(native.ngeom) if native.geom(i).name.rsplit("/", 1)[-1] == n), None)
        for n in ("floor", "toy_000", "foot_FL", "foot_RL")
    }
    data = {
        **checkpoint_config(name),
        "task": "Toy T1 strict",
        "waypoint_mode": legs.cfg.waypoint_mode,
        "field_width_m": 2 * legs.task.half_width,
        "asset_sha256": hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "assets/t1.xml").read_bytes()
        ).hexdigest(),
        "backend": {backend: version(backend), "mujoco": mujoco.mj_versionString(), "mujoco-warp": version("mujoco-warp")},
        "stage": stage,
        "seed": seed,
        "toys": toys,
        "toy_limit_n": legs.cfg.limit_n,
        "control_hz": 1 / env.step_dt,
        "physics_hz": 1 / env.physics_dt,
        "ranges_are": "engineering simulation pilot; not calibrated to hardware",
        "geometry_sha256": hashlib.sha256(repr(legs.task.toys).encode()).hexdigest(),
        "tangential_friction_readback_first_lanes": {
            k: tangential[..., i].reshape(-1).tolist() for k, i in ids.items() if i is not None
        },
    }
    if name == "dynamics":
        return {**data, **legs.dynamics.report()}
    if name == "deploy":
        return {**data, **legs.dynamics.report(), "feedback": legs.feedback.report()}
    profile = PROFILES[name]
    return {
        **data,
        "domains": {
            "toy_size_scale": {"bounds": profile.toy_scale, "units": "multiplier", "sample": "uniform per toy and compiled course"},
            "link_density_scale": {"bounds": profile.density_scale, "units": "multiplier", "sample": "uniform per link and compiled course; mass and inertia scale together"},
            "tangential_friction_scale": {"bounds": profile.tangential_scale, "units": "multiplier", "sample": "seeded shared at evaluation startup" if evaluation else "uniform per environment reset; common scale for collision geoms"},
        },
        "body_mass_kg": native.body_mass.tolist(),
        "body_principal_inertia_kg_m2": native.body_inertia.tolist(),
        "unmodeled": ["physical depth/ToF", "actuator uncertainty", "restitution", "push disturbances", "additional initial-state noise"],
    }


def write_manifest(out, env, name, seed, toys, *, evaluation=False, stage=None):
    if name == "off":
        return
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dr_resolved.json"
    data = json.loads(path.read_text()) if path.exists() else {"profiles": []}
    data["profiles"].append(manifest(env, name, seed, toys, evaluation=evaluation, stage=stage))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
