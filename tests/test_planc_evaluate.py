from types import SimpleNamespace
import json
import pytest
import torch

from planc_ppo.evaluate import paired, summarize, EPISODE, EVENT


class Pair:
    bridge = SimpleNamespace(body_names=["FL", "FR"])

    def reset(self):
        self.t = 0
        return {"student_a": torch.ones(2, 131)}, {}

    def step(self, action):
        assert action.shape == (2, 12) and action.max() == 1.
        self.t += 1
        s = {k: torch.zeros(2) for k in EPISODE}
        s.update({k: torch.zeros(2, 4, dtype=torch.bool) for k in EVENT})
        for k in ["pressure_w", "center_w", "goal_w"]:
            s[k] = torch.full((2, 4, 3), float("nan"))
        for k in ["time_error_s", "center_error_m", "error_m"]:
            s[k] = torch.full((2, 4), float("nan"))
        s.update(first_body=torch.tensor([-1, -1]), blocked=torch.tensor([self.t == 1, False]),
                 goal=torch.tensor([self.t > 1, self.t == 3]))
        s["touchdown"][:, 0] = s["safe"][:, 0] = True
        s["time_error_s"][:, 0] = -.01
        s["center_error_m"][:, 0] = .002
        if self.t == 2:
            s["missed"][1, 3] = True
        return ({"student_a": torch.ones(2, 131)}, torch.ones(2), s["blocked"] | s["goal"],
                torch.zeros(2, dtype=torch.bool), {"planc": s})


def test_rollout_keeps_first_episode_with_missing_pressure_and_blocked():
    rows = paired(Pair(), lambda obs: obs[:, :12]*2, "student_a", 10)
    assert [r["reason"] for r in rows] == ["target_blocked", "goal"]
    assert [r["steps"] for r in rows] == [1, 3]
    assert rows[0]["landings"][0]["error_m"] is None
    stats = summarize(rows)
    assert stats["clean_goal_rate"] == .5
    assert stats["foot"]["FL"]["touchdown"] == 4
    assert stats["foot"]["front"]["absolute_pressure_xy_m"]["median"] is None
    assert stats["foot"]["rear"]["missed_rate"] == 1
    json.dumps([rows, stats], allow_nan=False)
    rows[0]["protocol"] = "continue"
    with pytest.raises(ValueError):
        summarize(rows)


def test_unique_counts_missing_unsafe_and_first_only():
    from planc_ppo.evaluate import unique_result
    good = dict(leg="FL", touchdown=True, safe=True, center_w=[.011,0.,0.], pressure_w=[None]*3)
    for events in [[], [dict(good, safe=False), good], [dict(good, center_w=[.013,0.,0.])]]:
        assert not unique_result(dict(landings=events), [0.,0.,0.])["hit"]
    assert unique_result(dict(landings=[good]), [0.,0.,0.])["hit"]
