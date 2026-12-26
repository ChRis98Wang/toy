"""Regression checks for the 300-iteration screen and cached evaluations."""
import pytest

from tools import mix_i_batch as batch


def _report(events, peak, toys=80):
    metrics = dict(events_per_episode=events, mean_peak_n=peak, first_forward_mps=.5,
                   goals=110, gentle_goals=40, clean_goals=10, falls=2, faults=0)
    layouts = [dict(metrics, seed=seed, episodes=128) for seed in range(890001, 890004)]
    summary = dict(metrics, episodes=384, goals=330, gentle_goals=120, clean_goals=30, falls=6)
    return dict(toys=toys, num_envs=128, start_mode="standard", mode="student", dr="deploy",
                vision_dr="v25", eval_full_dr=True, mix_i_dr=True, physics_full_probability=1.,
                vision_heavy_probability=1., results=[dict(layouts=layouts, summary=summary)])


@pytest.mark.parametrize("before,after,ok", [
    ((2., 100.), (2., 100.), True),
    ((2., 100.), (4., 100.), False),
    ((2., 100.), (2., 200.), False),
    ((2., 100.), (2.2, 110.), True),
    ((0., 0.), (.09, 4.), True),
    ((0., 0.), (.11, 0.), False),
    ((0., 0.), (0., 6.), False),
    ((.01, 1.), (.08, 5.), True),
])
def test_collision_screen(before, after, ok):
    base = _report(*before)
    delta = {n: batch.compare(base, base) for n in batch.LEVELS}
    delta[80] = batch.compare(base, _report(*after))
    assert (batch.verdict(delta, 300) == "pass") is ok


@pytest.mark.parametrize("bad", [
    {"toys": 99}, {"num_envs": 64}, {"start_mode": "mixed"}, {"seed": 890101},
    {"depth_probe": "zero"}, {"memory_probe": "empty"}, {"ablate_candidate": True},
])
def test_reject_wrong_default_protocol(tmp_path, bad):
    ck = tmp_path / "student.pt"
    ck.write_bytes(b"checkpoint")
    for n in batch.LEVELS:
        folder = tmp_path / f"eval-300-{n}"
        folder.mkdir()
        data = _report(2., 100., toys=n)
        data["results"][0]["sha256"] = batch.digest(ck)
        if n == 80:
            if "seed" in bad:
                data["results"][0]["layouts"][0].update(bad)
            else:
                data.update(bad)
        batch.write(folder / "evaluation.json", data)
    with pytest.raises(ValueError, match="protocol"):
        batch.assess(tmp_path, "GPU-test", ck, 300, [])
