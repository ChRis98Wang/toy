"""Independent offline T1 counterfactual from a pre-swing integration snapshot.

Only commanded kinematics, the snapshot and the requested FL shift are available
to the load planner. Solver trajectories are generated AFTER the forecasts. The
controller deliberately matches the reference kit's kinematic displacement test.
It does not track the optimized loads and is not a trained PLANC policy.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .model import audit, reference_kit, write_report, LEGS, DT, SUBSTEPS, CONTROL_DT
from .rom import step

OFFSETS_MM = (0, -30, 30)
HZ = 1.65
NODES = 25  # 500 ms. Includes post-touchdown support and the opposite swing.
ROLLOUT = 35  # 700 ms captures the following FR/RL touchdown as well.
SHIFTS = np.array([0., .5, .5, 0.])


def state(m, d, kit):
    import mujoco as mj
    mj.mj_subtreeVel(m, d)
    return np.concatenate((d.subtree_com[1], d.subtree_linvel[1],
                           d.subtree_angmom[1], d.qvel[6 + kit.full.WH]))


def compare_step(kit, m):
    """Test the Torch recurrence against the external NumPy implementation."""
    rng = np.random.default_rng(23)
    reference = kit.rig.reduction(m)
    x = rng.normal(size=(8, 11))
    prediction = torch.from_numpy(x.copy())
    error = np.zeros(11)
    for tick in range(120):
        f, p, hub, axes, moments, alpha = (rng.normal(size=(8, n, 3)) for n in [4, 4, 2, 2, 4, 2])
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        f *= 25.
        args = (f, p, hub, axes, moments, alpha[..., 0])
        x = reference.step(x, *args)
        prediction = step(prediction, *map(torch.from_numpy, args))
        error = np.maximum(error, np.max(np.abs(prediction.numpy()-x), axis=0))
    np.testing.assert_allclose(error, 0., atol=1e-10)
    return error.tolist()


def initial_snapshot(m, kit, phase, speed, cycle):
    """The same full integration state, including warm-start, for all three trials."""
    import mujoco as mj
    start = int(np.floor(((cycle + .05 - phase) / HZ) / CONTROL_DT))
    gait = kit.full.gait
    data = kit.full.init(m, gait(phase, speed))
    steps = phase + np.arange(1, start+1) * CONTROL_DT * HZ
    for target in gait(steps, speed):
        for _ in range(SUBSTEPS):
            kit.full.pd_step(m, data, target)
    flags = mj.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mj.mj_stateSize(m, flags))
    mj.mj_getState(m, data, values, flags)
    return values, start


def restore(m, values):
    import mujoco as mj
    d = mj.MjData(m)
    mj.mj_setState(m, d, values, mj.mjtState.mjSTATE_INTEGRATION)
    return d


def targets(kit, phase, speed, cycle, start):
    """Reference kit's FL ±30 mm hip-roll experiment. No future pose inputs."""
    ticks = start + np.arange(1, ROLLOUT+1)
    commands = kit.full.gait(phase + ticks * CONTROL_DT * HZ, speed)
    phase_lift = cycle + .05
    progress = np.clip((ticks * CONTROL_DT * HZ + phase - phase_lift) / .4, 0., 1.)
    gain = 10 * progress**3 - 15 * progress**4 + 6 * progress**5
    vertical = .378 - .079*np.sin(np.pi*progress)**2
    shifted = np.repeat(commands[None], len(OFFSETS_MM), axis=0)
    shifted[..., 0] += np.arcsin(.001 * np.asarray(OFFSETS_MM)[:, None] * gain / vertical)
    return shifted


def geometry_at(m, d, kit, point):
    """World-frame leg Jacobians, biases and carrier angular rates at specified q, qdot."""
    import mujoco as mj
    active = (6 + kit.full.ACT).reshape(4, 3)
    wheel = kit.full.WH + 1
    bias = np.empty(m.nv)
    mj.mj_rne(m, d, 0, bias)
    jac = np.empty((4, 3, 3))
    jt, jr = np.empty((2, 3, m.nv))
    hubs, omega, velocity = [], [], []
    for i, leg in enumerate(LEGS):
        body = m.body(leg + "_FOOT_Link").id
        mj.mj_jac(m, d, jt, None, point[i], body)
        jac[i] = jt[:, active[i]]
        if i >= 2:
            axis = d.xaxis[wheel[i-2]]
            # Point on the axle directly above the predicted floor contact.
            p = point[i] + np.array([0., 0., .070])
            hubs.append(p)
            mj.mj_jac(m, d, jt, jr, p, body)
            omega.append(jr @ d.qvel - axis * d.qvel[m.jnt_dofadr[wheel[i-2]]])
            velocity.append(jt @ d.qvel)
    return dict(jacobian=jac, bias=bias[active], axle=d.xaxis[wheel].copy(),
                hub=np.array(hubs), hub_velocity=np.array(velocity), carrier_omega=np.array(omega))


def feet(m, d):
    ids = np.array([m.geom(leg + "_FOOT_Link_0").id for leg in LEGS])
    bodies = m.geom_bodyid[ids]
    centres = d.xpos[bodies] + (d.xmat[bodies].reshape(4,3,3) @ m.geom_pos[ids, :, None])[..., 0]
    centres[:, 2] = 0.
    return centres


def solve_static(kit, m, props):
    import mujoco as mj
    from .force_planner import plan_forces
    d = mj.MjData(m)
    d.qpos[:] = props["settled_qpos"]
    mj.mj_forward(m, d)
    x = torch.from_numpy(state(m, d, kit))[None]
    points = feet(m, d)
    geo = {k: torch.as_tensor(v)[None, None, None] for k, v in geometry_at(m, d, kit, points).items()}
    schedule = torch.tensor([[1,1,1,1], [1,0,0,1], [0,1,1,0]], dtype=torch.bool)[None,:,None]
    result = plan_forces(x, geo, torch.from_numpy(points)[None,None,None].expand(1,3,1,4,3),
                         schedule, limits=dict(static=True, mu=.8))
    ok = result.feasible[0].tolist()
    if ok != [True, False, False]:
        raise ValueError(f"Static planner differs from independent LP: {ok}")
    return dict(support_order=["all", "FL+RR", "FR+RL"], feasible=ok,
                normal_loads_N=result.forces[0, 0, 0, :, 2].tolist(),
                reason=result.reason[0].tolist())


def predict(kit, m, initial, commands, phase0, speed):
    """Forecast quadruped motion before any of the three simulations runs."""
    import mujoco as mj
    from .force_planner import plan_forces

    d = restore(m, initial)
    mj.mj_forward(m, d)
    x0 = state(m, d, kit)
    start = d.qpos.copy()
    yaw = np.arctan2(d.xmat[1, 3], d.xmat[1, 0])
    command_v = np.array([speed*np.cos(yaw), speed*np.sin(yaw), 0.])
    t = CONTROL_DT * np.arange(NODES)
    stance = ((phase0 + HZ*t[:,None] + SHIFTS - .05) % 1.) >= .4
    stance = np.repeat(stance[None], len(commands), axis=0)
    after_fl = np.flatnonzero(~stance[0,:-1,0] & stance[0,1:,0])[0] + 1
    touchdown = ((.45 - phase0) % 1.) / HZ
    # Nominal absolute XY target from flat-base IK at scheduled touchdown.
    d.qpos[:3] = start[:3] + command_v * touchdown
    d.qpos[3:7] = [np.cos(.5*yaw), 0., 0., np.sin(.5*yaw)]
    d.qpos[7 + kit.full.ACT] = kit.full.gait(.45, speed)
    mj.mj_kinematics(m, d)
    landing = feet(m, d)[0, :2]
    goals = landing + np.column_stack([np.zeros(3), np.asarray(OFFSETS_MM)*.001])

    # A frozen base orientation and constant forward command define an approximate
    # kinematic reference. No contact, force, or root pose from a future frame.
    position = np.empty((len(commands), NODES, 4, 3))
    batch = {}
    for k, row in enumerate(commands):
        d = restore(m, initial)
        mj.mj_forward(m, d)
        p = feet(m, d)
        for j in range(NODES):
            if j:
                d.qpos[:3] = start[:3] + command_v*t[j]
                d.qpos[7 + kit.full.ACT] = row[j-1]
                d.qvel[:] = 0.
                d.qvel[:3] = command_v
                d.qvel[6 + kit.full.ACT] = (row[j] - row[j-1]) / CONTROL_DT
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                mj.mj_comVel(m, d)
                p[2:] = feet(m, d)[2:]
            if j >= after_fl:
                p[0, :2] = goals[k]
            position[k,j] = p
            for name, value in geometry_at(m, d, kit, p).items():
                if name not in batch:
                    batch[name] = np.empty((1, len(commands), NODES, *value.shape))
                batch[name][0,k,j] = value
    geo = {name: torch.from_numpy(value) for name, value in batch.items()}

    # Only the starting velocity and angular momentum are used to set the
    # desired wrench. These feed-forward gains integrate to a unit correction.
    decay = np.exp(-t / .10)
    decay /= decay.sum() * CONTROL_DT
    ref = dict(acc=torch.as_tensor(decay[:,None] * (command_v - x0[3:6]))[None,None],
               moment=torch.as_tensor(-decay[:,None] * x0[6:9])[None,None])
    result = plan_forces(torch.as_tensor(x0)[None], geo, torch.as_tensor(position)[None],
                         torch.as_tensor(stance)[None], ref, dict(dt=CONTROL_DT, mu=.80))

    # Optional independent comparator from the reference kit's flat calibration.
    with np.load(kit.root / "results/template.npz", allow_pickle=False) as f:
        profile = (f["phi"], f["wrench"])
    phase = kit.validation.predict(kit.rig.reduction(m), profile, x0[None],
                                   np.array([yaw]), np.array([phase0]), steps=NODES)[:, 0]
    hold = np.repeat(x0[None], NODES, axis=0)
    hold[:, :3] += (t + CONTROL_DT)[:,None] * x0[3:6]
    return result, goals, after_fl, np.vstack((x0, phase)), np.vstack((x0, hold))


def simulate(kit, m, initial, commands, goal):
    """Measure contacts every 2 ms. Record actual states at control boundaries."""
    import mujoco as mj
    d = restore(m, initial)
    probe = mj.MjData(m)
    ids = [m.geom(leg + "_FOOT_Link_0").id for leg in LEGS]
    by_id = {gid: i for i, gid in enumerate(ids)}
    unloaded = np.zeros(4, dtype=int)
    events = dict.fromkeys(LEGS)
    states = []
    loads = np.zeros((len(commands)*SUBSTEPS, 4))
    forces = np.zeros((len(commands), 4, 3))
    net_moment = np.zeros((len(commands), 3))
    wrench = np.empty(6)
    for k, command in enumerate(commands):
        # Never run forward dynamics on the live state between mj_step calls.
        probe.qpos[:] = d.qpos
        probe.qvel[:] = d.qvel
        mj.mj_forward(m, probe)
        states.append(state(m, probe, kit))
        for substep in range(SUBSTEPS):
            kit.full.pd_step(m, d, command)
            # Contacts and body transforms still belong to the start of this substep.
            tick = k*SUBSTEPS + substep
            cop = np.zeros((4, 2))
            for j, contact in enumerate(d.contact):
                g0, g1 = contact.geom
                if 0 not in (g0, g1):
                    continue
                leg = by_id.get(g1 if g0 == 0 else g0)
                if leg is None:
                    continue
                mj.mj_contactForce(m, d, j, wrench)
                loads[tick,leg] += wrench[0]
                cop[leg] += contact.pos[:2] * wrench[0]
                rotation = contact.frame.reshape(3, 3).T * (1. if g0 == 0 else -1.)
                force = rotation @ wrench[:3]
                forces[k,leg] += force / SUBSTEPS
                moment = np.cross(contact.pos - d.subtree_com[1], force) + rotation @ wrench[3:]
                net_moment[k] += moment / SUBSTEPS
            for i, leg in enumerate(LEGS):
                if events[leg] is not None:
                    continue
                normal = loads[tick,i]
                if normal < 1.:
                    unloaded[i] += 1
                    continue
                if unloaded[i] >= SUBSTEPS:
                    gid = ids[i]
                    xy = d.geom_xpos[gid, :2]
                    radius, half = m.geom_size[gid, :2]
                    axis = d.geom_xmat[gid].reshape(3, 3)[:2, 2]
                    size = radius*np.sqrt(np.maximum(0., 1.-axis**2)) + half*np.abs(axis)
                    event = dict(time_ms=2*tick, unloaded_ms=int(2*unloaded[i]),
                                 center_xy_m=xy.tolist(), cop_xy_m=(cop[i]/normal).tolist(),
                                 normal_N=float(normal), footprint_half_extents_m=size.tolist())
                    if leg == "FL":
                        margin = .05 - (np.abs(xy-goal) + size).max()
                        event.update(center_error_mm=1000*np.linalg.norm(xy-goal),
                                     cop_error_mm=1000*np.linalg.norm(cop[i]/normal-goal),
                                     square_margin_mm=1000*margin, inside_square=bool(margin > 0.))
                    events[leg] = event
                unloaded[i] = 0
    # As with the force samples, these are states at interval starts.
    return dict(first_contact=events, state=np.array(states), normal_loads_N=loads.tolist(),
                average_forces_N=forces.tolist(), average_net_moment_Nm=net_moment.tolist())


def errors(predicted, actual):
    delta = predicted-actual
    return dict(com_mm=1000*np.linalg.norm(delta[:3]), velocity_mps=np.linalg.norm(delta[3:6]),
                angular_momentum_Nms=np.linalg.norm(delta[6:9]),
                wheel_radps=np.abs(delta[9:]).tolist())


def trial_report(result, k, after_fl, goal, phase, hold, measured):
    from .force_planner import REASONS
    forces = result.forces[0,k].numpy()
    path = result.rom_state[0,k].numpy()
    points = result.points[0,k].numpy()
    arms = points-path[:-1,None,:3]
    moments = np.cross(arms, forces).sum(1)
    residual = result.residual[0,k].numpy()
    fl = measured["first_contact"]["FL"]
    nodes = [1, 5, 12]
    if fl:
        after = (fl["time_ms"] + 100 + 19)//20
        if after <= NODES:
            nodes.append(after)
    truth = measured["state"]
    metrics = {str(20*j): {label: errors(p[j], truth[j]) for label, p in (
               ("planner", path), ("phase_table", phase), ("constant", hold))} for j in nodes}
    measured["state"] = truth.tolist()
    return dict(
        offset_mm=OFFSETS_MM[k], target_xy_m=goal.tolist(),
        feasible=bool(result.feasible[0,k]), reason=int(result.reason[0,k]),
        failures=[name for bit, name in REASONS.items() if int(result.reason[0,k]) & bit],
        violations={name: float(value[0,k]) for name, value in result.violations.items()},
        cost=float(result.cost[0,k]) if result.feasible[0,k] else None,
        cost_terms={name: float(value[0,k]) for name, value in result.costs.items()},
        planned_fl_ms=int(20*after_fl),
        fl_timing_error_ms=int(fl["time_ms"]-20*after_fl) if fl else None,
        fl_normal_N_at_planned_contact=float(forces[after_fl,0,2]),
        fl_arm_at_planned_contact_m=arms[after_fl,0].tolist(),
        post_touchdown_covered=len(nodes) == 4, errors_at_ms=metrics,
        plan=dict(state=path.tolist(), points_m=points.tolist(), forces_N=forces.tolist(),
                  net_moment_Nm=moments.tolist(), force_residual_N=residual[:,:3].tolist(),
                  moment_residual_Nm=residual[:,3:].tolist(), wheel_slip_mps=result.slip[0,k].tolist()),
        measured=measured,
    )


def compare_trials(kit, m, phase=0., speed=.20, cycle=4):
    """Predict from a shared state, then independently replay all interventions."""
    values, start = initial_snapshot(m, kit, phase, speed, cycle)
    commands = targets(kit, phase, speed, cycle, start)
    phase0 = (phase + start*CONTROL_DT*HZ) % 1.
    result, goals, node, table, hold = predict(kit, m, values, commands, phase0, speed)
    feasible = result.feasible[0].numpy()
    best = int(np.argmin(np.where(feasible, result.cost[0].numpy(), np.inf))) if feasible.any() else None
    trials = []
    for k, goal in enumerate(goals):
        measured = simulate(kit, m, values, commands[k], goal)
        trials.append(trial_report(result, k, node, goal, table, hold, measured))
    nominal = trials[0]["measured"]["first_contact"]["FL"]
    # Check timing and displacement against a second, independent implementation.
    reference = kit.foot_test.paired(m, phase, speed, cycle) if all(
        t["measured"]["first_contact"]["FL"] for t in trials) else None
    for i, trial in enumerate(trials[1:]):
        contact = trial["measured"]["first_contact"]["FL"]
        trial["relative"] = None
        if not (nominal and contact):
            continue
        mm = trial["offset_mm"]
        comparison = []
        for key in ("center_xy_m", "cop_xy_m"):
            shift = 1000*(np.asarray(contact[key])-nominal[key])
            comparison.extend([*shift, np.linalg.norm(shift-[0.,mm])])
        comparison.append(contact["time_ms"]-nominal["time_ms"])
        if reference is not None:
            np.testing.assert_allclose(comparison, reference[i][4:], atol=1e-5)
        trial["relative"] = dict(center_delta_mm=comparison[:2], center_error_mm=comparison[2],
                                 cop_delta_mm=comparison[3:5], cop_error_mm=comparison[5],
                                 timing_delta_ms=comparison[6])
    return dict(phase=phase, speed_mps=speed, cycle=cycle, snapshot_control_step=start,
                snapshot_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                selected_offset_mm=None if best is None else OFFSETS_MM[best],
                planner_failure_rate=float((~feasible).mean()),
                missing_contact_rate={leg: sum(t["measured"]["first_contact"][leg] is None
                                              for t in trials)/len(trials) for leg in LEGS},
                paired_reference_checked=reference is not None, trials=trials)


def summarize(comparisons):
    """Aggregate all PD responses but only accepted planner predictions."""
    def stats(values):
        values = list(values)
        if not values:
            return None
        return dict(n=len(values), mean=np.mean(values), median=np.median(values),
                    p95=np.percentile(values, 95))

    trials = [t for case in comparisons for t in case["trials"]]
    accepted = [t for t in trials if t["feasible"]]
    misses = [t for t in trials if not t["feasible"]]
    fl = [t["measured"]["first_contact"]["FL"] for t in trials]
    relative = [t["relative"] for t in trials if t.get("relative")]
    com = {}
    for node in ("20", "100", "240", "first_node_100ms_after_FL"):
        def metrics(t):
            by_time = t["errors_at_ms"]
            return by_time[node] if node in by_time else by_time[max(by_time, key=int)]

        subset = [t for t in accepted if node in t["errors_at_ms"] or t["post_touchdown_covered"]]
        com[node] = {method: stats(metrics(t)[method]["com_mm"] for t in subset)
                     for method in ("planner", "phase_table", "constant")}
    return dict(
        snapshots=len(comparisons), candidates=len(trials), rejected=len(misses),
        failure_rate=len(misses)/len(trials),
        snapshots_with_no_plan=sum(c["selected_offset_mm"] is None for c in comparisons),
        failure_counts={key: sum(key in t["failures"] for t in misses)
                        for key in sorted({k for t in misses for k in t["failures"]})},
        accepted_com_mm=com,
        missing_touchdowns={leg: sum(t["measured"]["first_contact"][leg] is None for t in trials)
                            for leg in LEGS},
        fl_timing_error_ms=stats(t["fl_timing_error_ms"] for t in trials if t["fl_timing_error_ms"] is not None),
        fl_outside_virtual_square=sum(not f["inside_square"] for f in fl if f),
        fl_absolute_mm={key: stats(f[key] for f in fl if f) for key in ("center_error_mm", "cop_error_mm")},
        fl_relative_mm={key: stats(r[key] for r in relative) for key in ("center_error_mm", "cop_error_mm")},
    )


def validate(sweep=False):
    kit = reference_kit()
    model, report = audit(kit)
    step_error = compare_step(kit, model)
    static = solve_static(kit, model, report["physical_properties"])
    first = compare_trials(kit, model)
    extras = []
    if sweep:
        for phase, speed, cycle in product((0., .5), (.19, .20, .21), range(3, 7)):
            if (phase, speed, cycle) != (0., .20, 4):
                extras.append(compare_trials(kit, model, phase, speed, cycle))
    return dict(
        model=report, reference_step_max_abs_error=step_error, static_planner=static,
        protocol="Flat-ground PD target response. No toys, policy, or feedback of planned loads. "
                 "FL footprint checked against a virtual 100 mm square around the FK target. "
                 "States sampled at 20 ms, normal loads at 2 ms. Wheel carrier acceleration set to zero.",
        comparison=first, additional_snapshots=extras, summary=summarize([first, *extras]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sweep", action="store_true", help="Replay all 24 paired reference snapshots")
    args = parser.parse_args()
    torch.set_num_threads(1)
    write_report(validate(args.sweep), args.output)
