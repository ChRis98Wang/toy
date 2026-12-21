"""Regression for one solver fault in a TGI replay and in a real Lab rollout."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from t1.warmup import ModelReplay, clean_lanes


def test_excluded_columns_age_out_without_splicing_episodes():
    replay = ModelReplay()

    def rows(t):
        state = torch.arange(3).expand(t, -1)
        return {"s": (state,), "done": torch.zeros_like(state, dtype=torch.bool), "dr_physics": state}

    x = rows(40)
    assert clean_lanes(x, ()) is x
    assert replay.append(x, {1})["s"][0][0].tolist() == [0, 2]
    assert replay.append(rows(120), {0})["dr_physics"].unique().tolist() == [2]
    assert replay.append(rows(79))["s"][0].shape == (200, 1)
    assert replay.append(rows(1))["s"][0][0].tolist() == [1, 2]
    assert replay.append(rows(120))["s"][0][0].tolist() == [0, 1, 2]
    with pytest.raises(FloatingPointError):
        clean_lanes(x, {0, 1, 2})


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(), reason="private MJCF")
def test_transient_epa_excluded_but_counts_as_failure_and_fatal_stops(tmp_path):
    pytest.importorskip("isaaclab")
    import mujoco_warp as mjw
    import warp as wp
    from qyro_t1.lab_env import LabEnv
    from qyro_t1.episode_log import record_episodes
    from t1.train import stack

    args = SimpleNamespace(device="cpu", num_envs=3, gait="cat-smooth", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed", out=tmp_path)
    env = LabEnv(args, 101, 8, False)
    try:
        env.reset()
        env.begin_rollout(10)
        original = env.sim.post_step

        def inject():
            original()
            flags = wp.to_torch(env.sim.wp_data.overflow)
            if env.sim.ticks == 1:
                flags[1] = int(mjw.OverflowType.EPA_HORIZON)
            if env.sim.ticks == 11:
                flags[2] = 1 << 22

        env.sim.post_step = inject
        action = torch.zeros(3, 12)
        env.step(action)
        assert env.rejected == {1} and env.episode_length_buf.tolist() == [1, 0, 1]
        assert env.legs.transition["reward"][1] == -8.
        assert env.legs.info["numeric_reset"].tolist() == [False, True, False]
        _, episodes = record_episodes(tmp_path, stack([env.legs.transition]), stack([env.legs.info]),
                                      iteration=10, seed=101, toys=8, stage="continue-8", limit_n=.5,
                                      gait="cat-smooth")
        assert len(episodes) == 1 and episodes[0]["reason"] == "numeric_reset" and not episodes[0]["goal"]
        env.step(action)
        stats = env.fault_stats()
        assert stats["numeric_reset"] == stats["epa_reset"] == stats["lab_epa_hits"] == 1
        assert not env.legs.info["numeric_reset"].any()
        with pytest.raises(RuntimeError, match="Unusable MJWarp"):
            env.step(action)
        records = [json.loads(x) for x in (tmp_path / "numeric_faults.jsonl").read_text().splitlines()]
        assert [r["fatal"] for r in records] == [False, True]
        assert records[0]["details"][0]["env"] == 1
    finally:
        env.close()
