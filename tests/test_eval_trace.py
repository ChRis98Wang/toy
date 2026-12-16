import json
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.registry import KD, TASK
from t1 import robot
from t1.task import Task
from tools import strict
from tools.card_toy import load_trace


def test_trace_matches_physics_and_stops_before_autoreset(monkeypatch, tmp_path):
    samples = []
    captured = []

    class ForcedContactEnv(ManagerBasedRlEnv):
        def reset(self):
            result = super().reset()
            legs = self.action_manager.get_term("legs")
            toy = legs.task.toys[0]
            foot = legs.task.feet(legs.state())[0, 0]
            legs.qpos[0, :2] += torch.tensor([toy.x, toy.y]) - foot[:2]
            legs.qpos[0, 2] += toy.h - foot[2] - 0.008
            legs.qpos[1, 3:7] = torch.tensor([0.9539392, 0.0, 0.0, 0.3])
            legs.qvel[1, 3:6] = torch.tensor([0.13, -0.4, 0.5])
            self.sim.forward()
            if captured:
                data = self.sim.wp_data
                advance = self.sim.step

                def observe():
                    pre = {
                        k: wp.to_torch(getattr(data, k)).numpy().copy()
                        for k in ("ctrl", "qpos", "qvel")
                    }
                    advance()
                    post = {
                        k: wp.to_torch(getattr(data, k)).numpy().copy()
                        for k in ("qfrc_actuator", "qacc")
                    }
                    samples.append(pre | post)

                self.sim.step = observe
            captured.append(legs.qpos[:, 0].clone())
            return result

    monkeypatch.setattr(strict, "ManagerBasedRlEnv", ForcedContactEnv)
    args = SimpleNamespace(
        device="cpu",
        toys=16,
        limit_n=0.5,
        guidance=False,
        steps=3,
        checkpoint=[],
        dr_profile="off",
        trace_dir=None,
    )
    plain = list(strict.evaluate(args, seed=101))
    args.trace_dir = tmp_path
    traced = list(strict.evaluate(args, seed=101))
    assert plain == [
        {k: v for k, v in row.items() if k not in ("trace_file", "pre_event")} for row in traced
    ]

    collision, timeout = traced
    assert collision["outcome"] == "collision"
    assert collision["steps"] == collision["first_substep"] == 1
    assert collision["first_time_s"] == collision["first_distance_m"] == 0.0
    assert collision["first_toy"] == "toy_000"
    assert collision["first_body"] == "FL-foot"
    assert collision["pre_event"]["peak_tilt_deg"] == 0
    assert collision["pre_event"]["first_tilt20_s"] is None
    assert collision["pre_event"]["peak_roll_pitch_rate_rad_s"] == 0
    assert timeout["pre_event"]["peak_roll_pitch_rate_rad_s"] > 0.4
    assert collision["contact_leg"] == "FL"
    assert collision["first_force_n"] > 0.5
    assert timeout["outcome"] == "timeout"
    assert timeout["first_time_s"] is None
    assert timeout["steps"] == args.steps

    qpos_ids = np.array(robot.ACTUATED_INDICES) + 7
    dof_ids = np.array(robot.ACTUATED_INDICES) + 6
    for lane, row in enumerate(traced):
        trace = load_trace(tmp_path, row)
        ticks = row["steps"] * 5
        expected = samples[:ticks]
        with np.load(tmp_path / row["trace_file"], allow_pickle=False) as z:
            assert not z["policy_obs_present"] and "actor_proprio" not in z
            assert z["control_t"].shape == (row["steps"],)
            assert z["toy_gap_m"].shape == (row["steps"], 3)
            assert z["toy_gap_groups"].tolist() == ["front_feet", "front_shanks", "other"]
            assert np.isfinite(z["toy_gap_m"]).all()
            if row == collision:
                assert z["toy_gap_m"][0, 0] < 0.02
            assert z["next_root_pos_world_m"][-1, 0] == row["x_m"]
            assert bool(z["toy_termination"][-1]) == (row["reason"] == "toy_termination")
            np.testing.assert_array_equal(z["control_t"], z["joint_t"][::5])
            np.testing.assert_array_equal(z["control_state_q_rad"][:, robot.ACTUATED_INDICES], z["q"][::5])
            np.testing.assert_array_equal(z["control_state_qd_rad_s"][:, robot.WHEEL_INDICES], z["wheel_qd_rad_s"][::5])
            np.testing.assert_array_equal(z["wheel_q_rad"], [sample["qpos"][lane, 7:][[9, 13]] for sample in expected])
            fz = z["contact_force_world_n"][:, :4, 2].reshape(-1, 5, 4).mean(1)
            np.testing.assert_array_equal(z["contact_after"], fz > 2.0)
            assert z["reward"].shape == z["clock_reward"].shape == (row["steps"],)
            assert z["progress_reward"].shape == z["survival_reward"].shape == (row["steps"],)
        for key in ("cmd_t", "joint_t", "imu_t"):
            np.testing.assert_allclose(trace[key], np.arange(ticks) * 0.004, atol=1e-12)
        for field, src, ids in (
            ("q_cmd", "ctrl", slice(None)),
            ("q", "qpos", qpos_ids),
            ("qd", "qvel", dof_ids),
            ("torque", "qfrc_actuator", dof_ids),
            ("gyro", "qvel", slice(3, 6)),
        ):
            np.testing.assert_array_equal(
                trace[field], [sample[src][lane, ids] for sample in expected]
            )
        rotation = np.empty(9)
        accel = []
        for sample in expected:
            mujoco.mju_quat2Mat(rotation, sample["qpos"][lane, 3:7].astype(np.float64))
            accel.append(rotation.reshape(3, 3).T @ sample["qacc"][lane, :3])
        np.testing.assert_allclose(trace["accel"], accel, atol=3e-5, rtol=3e-6)
        assert trace["event_t"] == row["first_time_s"]
        assert trace["contact_leg"] == row["contact_leg"]
        assert trace["torque_kind"] == "solver"
        assert trace["imu_kind"] == "sim_truth"
        assert trace["gyro_frame"] == trace["accel_frame"] == "body"
        assert trace["gravity_removed"] is True
        assert trace["limited"].dtype == trace["saturated"].dtype == np.bool_
    assert len(samples) == 15
    assert samples[5]["qpos"][0, 0] == robot.QPOS0[0]


def test_trace_loader_accepts_optional_streams_and_rejects_paths(tmp_path):
    np.savez(tmp_path / "trace.npz", q_cmd=np.zeros((1, 12)))
    trace = load_trace(tmp_path, {"trace_file": "trace.npz", "first_time_s": 0.0})
    assert trace["q_cmd"].shape == (1, 12)
    assert trace["gyro"] is trace["torque"] is trace["contact_leg"] is None
    assert trace["event_t"] == 0.0
    assert load_trace(tmp_path, {"trace_file": "../trace.npz"}) is None
    assert load_trace(tmp_path, {}) is None


@torch.no_grad()
def test_trace_records_actual_actor_input_for_each_checkpoint_and_phase(monkeypatch, tmp_path):
    task = Task("cpu", seed=101, toys=16)
    agents = [strict.Learner(task, "cpu", hidden=8) for _ in range(2)]
    agents[0]._build(8, 3e-4, legacy=True)  # Compare a saved 154D policy alongside the 394D actor.
    checkpoints = {}
    for index, agent in enumerate(agents):
        # Distinct offsets and norms expose lane swaps or use of the environment's own agent.
        agent.fpm.net[-1].bias.fill_(0.01 * (index + 1))
        agent.policy.extra_norm.mean.fill_(index + 1)
        checkpoints[tmp_path / f"{index}.pt"] = dict(
            task=TASK, hidden=8, iteration=index, wheel_kd=KD, learner=agent.state_dict()
        )
    monkeypatch.setattr(strict, "load", checkpoints.__getitem__)
    args = SimpleNamespace(
        device="cpu", toys=16, limit_n=0.5, guidance=True, steps=3,
        checkpoint=list(checkpoints), dr_profile="off", trace_dir=tmp_path,
    )
    rows = list(strict.evaluate(args, seed=101))
    assert len(rows) == 12
    for row in rows:
        with np.load(tmp_path / row["trace_file"], allow_pickle=False) as z:
            np.testing.assert_equal(z["control_phase"][0], row["phase"])
            np.testing.assert_allclose(z["remaining_s"], [.06, .04, .02], atol=1e-7)
            assert z["waypoint_command"].shape == (3, 5)
            np.testing.assert_array_equal(z["waypoint_command"][:, -1], z["remaining_s"])
            np.testing.assert_allclose(z["waypoint_command"][0], [3.12, 0., 0., 1., .06], atol=1e-6)
            np.testing.assert_array_equal(z["control_phase"][1:], z["command_phase"][:-1])
            np.testing.assert_array_equal(z["action_previous"][1:], z["action_applied"][:-1])
            assert ("placement_xy_m" in z) == row["explicit_targets"]
            assert bool(z["policy_obs_present"]) == (row["controller_mode"] == "policy")
            if row["controller_mode"] != "policy":
                assert "actor_terrain" not in z
                continue
            j = row["checkpoint_index"]
            policy = agents[j].policy
            assert z["obs_proprio_field_widths"].sum() == z["actor_proprio"].shape[1] == agents[j].proprio_dim
            np.testing.assert_array_equal(z["actor_command"], z["actor_proprio"][:, 51:])
            if agents[j].proprio_dim == 56:
                np.testing.assert_array_equal(z["actor_command"], z["waypoint_command"])
            assert z["actor_terrain"].shape == (3, 100 if j == 0 else 324)
            np.testing.assert_array_equal(z["actor_proprio"][:, 6:9], z["projected_gravity"][::5])
            np.testing.assert_array_equal(z["actor_proprio"][:, 37:49], z["action_previous"])
            np.testing.assert_allclose(z["fpm_offset_local_m"], 0.01 * (j + 1))
            pro, scan = map(torch.from_numpy, (z["actor_proprio"], z["actor_terrain"]))
            if j:
                scan = torch.cat((scan, torch.from_numpy(z["actor_foothold_xy_m"]),
                                  torch.from_numpy(z["actor_safe_delta_m"])), -1)
            normalized = torch.cat((policy.obs_norm(pro), policy.extra_norm(scan)), -1)
            np.testing.assert_array_equal(z["actor_input_normalized"], normalized.numpy())
            np.testing.assert_allclose(z["actor_residual"], policy(pro, scan).numpy(), atol=1e-6)
            np.testing.assert_array_equal(z["action_requested"], z["action_applied"])
            applied = torch.from_numpy(z["action_applied"])
            phase = torch.from_numpy(z["command_phase"])
            command = agents[j].task.targets(phase, applied)
            np.testing.assert_allclose(z["q_cmd"][::5], command.numpy(), atol=1e-6)


def test_trace_output_defaults_and_explicit_overrides(monkeypatch, tmp_path):
    targets = []

    def evaluate(args, seed, index):
        targets.append(args.trace_dir)
        return []

    monkeypatch.setattr(strict, "evaluate", evaluate)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["strict", "eval", "--seeds", "101", *map(str, args)])
        strict.main()

    run()
    run("--output", tmp_path / "a.jsonl")
    run("--output", tmp_path / "b.jsonl", "--no-trace")
    run("--output", tmp_path / "c.jsonl", "--trace-dir", tmp_path / "custom")
    assert targets == [None, tmp_path / "a-traces", None, tmp_path / "custom"]
    assert (tmp_path / "b-summary.json").exists() and not (tmp_path / "b-traces").exists()
    with pytest.raises(FileExistsError):
        run("--output", tmp_path / "a.jsonl")
    with pytest.raises(SystemExit):
        run("--no-trace", "--trace-dir", tmp_path)


def test_eval_density_sweep_uses_disjoint_traces_and_groups(monkeypatch, tmp_path):
    output = tmp_path / "sweep.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "strict", "eval", "--toys", "16", "112", "--steps", "1",
        "--seeds", "101", "--output", str(output),
    ])
    strict.main()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 4
    assert {r["toys"] for r in rows} == {16, 112}
    names = {r["trace_file"] for r in rows}
    assert len(names) == 4
    assert names == {f.name for f in (tmp_path / "sweep-traces").glob("*.npz")}
    report = json.loads((tmp_path / "sweep-summary.json").read_text())
    assert report["toys"] == [16, 112] and report["seeds"] == [101]
    groups = report["groups"]
    assert len(groups) == 6
    for group in groups:
        n = 2 if group["phase"] == "all" else 1
        assert group["controller_index"] == group["clean_goals"] == 0
        assert group["reason_counts"] == {"timeout": n}
        assert group["episodes"] == n
        assert group["mean_first_distance_m"] is group["precision_rate"] is None


def test_summary_separates_matching_labels_and_weights_landings():
    def episode(index, phase, reason, x, landings=0, precise=0, distance=None):
        return dict(
            toys=16, controller_index=index, controller_mode="policy", checkpoint_index=index - 1,
            controller="latest.pt@1", phase=phase, reason=reason, x_m=x, field_landings=landings,
            precise=precise, first_distance_m=distance, first_body="FL-foot" if distance is not None else None,
        )

    rows = [
        episode(1, 0.0, "toy_termination", 0.1, 1, 1, 0.0),
        episode(1, 0.5, "goal", 3.2, 9, 5),
        episode(1, 0.0, "toy_termination", 0.7, distance=0.6),
        episode(1, 0.5, "fall", 0.0),
        episode(2, 0.0, "target_blocked", 0.0),
        episode(2, 0.5, "target_blocked", 0.0),
    ]
    groups = {(r["checkpoint_index"], r["phase"]): r for r in strict._summary_groups(rows)}
    assert len(groups) == 6
    a = groups[0, "all"]
    assert a["episodes"] == 4 and a["clean_goals"] == 1 and a["clean_goal_rate"] == 0.25
    assert a["mean_x_m"] == 1.0 and a["mean_first_distance_m"] == 0.3
    assert a["first_distance_count"] == 2 and a["first_body_counts"] == {"FL-foot": 2}
    assert a["precision_rate"] == 0.6
    assert groups[0, 0.5]["mean_first_distance_m"] is None
    assert groups[0, 0.5]["clean_goal_rate"] == 0.5
    assert groups[1, "all"]["reason_counts"] == {"target_blocked": 2}


def test_sweep_preflights_outputs_without_partial_writes(monkeypatch, tmp_path):
    def run(*options):
        monkeypatch.setattr(sys, "argv", [
            "strict", "eval", "--toys", "16", "112", "--seeds", "101", *map(str, options),
        ])
        strict.main()

    monkeypatch.setattr(strict, "evaluate", lambda *a: pytest.fail("No evaluation expected"))
    output = tmp_path / "sweep.jsonl"
    report = tmp_path / "sweep-summary.json"
    for conflict in (output, report, report / "nested"):
        with pytest.raises(SystemExit):
            run("--output", output, "--trace-dir", conflict)
    with pytest.raises(SystemExit):
        run("--toys", 16, 16)
    report.write_text("keep")
    with pytest.raises(FileExistsError):
        run("--output", output, "--no-trace")
    assert report.read_text() == "keep" and not output.exists()
    trace = tmp_path / strict._trace_name(112, 0, 101, 1)
    trace.write_text("existing")
    with pytest.raises(FileExistsError):
        run("--output", tmp_path / "other.jsonl", "--trace-dir", tmp_path)
    assert trace.read_text() == "existing" and not (tmp_path / "other.jsonl").exists()


def test_launch_stability_training_requires_fixed_start():
    args = SimpleNamespace(reward_profile="launch-stability", start_line_only=False)
    with pytest.raises(ValueError, match="--start-line-only"):
        strict.train(args)


@torch.no_grad()
def test_encoded_action_survives_manager_and_direct_reset():
    from qyro_t1.registry import env_cfg
    from t1.sim import Simulator
    from t1.world_reference import WIDTH

    cfg = env_cfg(play=True, toys=0)
    cfg.episode_length_s = 0.04
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        sim = Simulator(legs.task, 1, "cpu", episode_steps=2)
        sim.phase.zero_()
        legs.phase.zero_()
        action = torch.zeros_like(legs.prev)
        # A feasible 0.25 rad roll exceeds the old unit action bound.
        action[:, 0] = 1.25
        env.step(action)
        row, _ = sim.step(action)
        for data in (legs.transition, row):
            torch.testing.assert_close(data["remaining"], torch.tensor([.04]))
            assert data["held"].shape == (1, 4, WIDTH)
            assert not data["held"].any()
            torch.testing.assert_close(data["action"], action)
        plan, residual = legs.held.clone(), legs.prev_residual.clone()
        assert plan.any() and residual.any()
        env.step(action)
        row, _ = sim.step(action)
        for data in (legs.transition, row):
            assert data["done"].all()
            torch.testing.assert_close(data["remaining"], torch.tensor([.02]))
            torch.testing.assert_close(data["held"], plan)
            torch.testing.assert_close(data["prev_residual"], residual)
            assert data["next_held"].any()
        for controller in (legs, sim):
            torch.testing.assert_close(controller.remaining, torch.tensor([.04]))
            assert not controller.held.any()
            assert not controller.prev_residual.any()
    finally:
        env.close()
