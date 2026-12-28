"""One curriculum, independent of restarts and the total requested horizon."""
import pytest

from . import rl_gait_course as gait, rl_finetune as rl


def _advance(c, end, ticks=100, agreement=.86, **change):
    row = dict(episodes=20, goals=16, falls=1, outside=2, gentle_goals=0, faults=0)
    row.update(change)
    for i in range(c.iteration + 1, end + 1):
        info = c.advance(i, row, ticks, agreement)
    return info


def _ck(c):
    return dict(iteration=c.iteration, gait_course=c.dump(),
                config={"rl_finetune": dict(gait_schedule=gait.VERSION, seed=c.seed)})


def test_densities_and_schedule():
    c = gait.Course(31517)
    assert c.weight == 1 and c.std(.18) == .18
    for target, new in zip(gait.EARLIEST, range(1, 5)):
        _advance(c, target - 1)
        assert c.stage == new - 1
        assert _advance(c, target)["gait_decision"] == "promote"
        assert c.weight == gait.TARGET[new - 1]
        assert c.stage == new
        assert c.previous().toys in gait.DENSITIES[new - 1]
        observed = []
        for slot in range(4):
            scene = c.layout()
            assert scene.layout_steps == 0 and scene.full == scene.heavy == 1 and scene.beta == 0
            observed.append(scene.toys)
            _advance(c, c.iteration + 25)
        assert sorted(observed) == list(gait.DENSITIES[new])
        assert c.weight == gait.TARGET[new - 1]
        assert _advance(c, target + 200)["gait_decision"] == "fade"
        assert gait.TARGET[new] < c.weight < gait.TARGET[new - 1]
        _advance(c, target + 1600)
        assert c.weight == pytest.approx(gait.TARGET[new])
    _advance(c, 50000)
    assert c.std(.18) == pytest.approx(.035)
    assert c.stage == 4


@pytest.mark.parametrize("change", [dict(goals=10), dict(falls=3), dict(outside=5, goals=14),
                                    dict(agreement=.60), dict(faults=1), dict(ticks=0),
                                    dict(episodes=10, goals=8, falls=0)])
def test_bad_windows_pause_only(change):
    c = gait.Course(17, iteration=3200, stage=1, last_stage=1, passed=2, fade=1)
    before = c.weight
    assert _advance(c, 3300, **change)["gait_decision"] in ("hold", "invalid")
    assert c.passed == 0 and c.stage == 1 and c.weight == before
    assert _advance(c, 3400)["gait_decision"] == "pass"
    assert c.weight == before
    assert _advance(c, 3500)["gait_decision"] == "fade"
    assert c.weight < before


def test_partial_window_and_promotion_roundtrip():
    c = gait.Course(503, iteration=2900, passed=1)
    for end in (2901, 2925, 2926, 2999, 3000, 3001, 3220):
        _advance(c, end)
        restored = gait.Course.restore(_ck(c))
        assert restored == c and restored.previous() == c.previous()
        assert _advance(restored, end+31) == _advance(gait.Course.restore(_ck(c)), end+31)
    ck = _ck(c)
    ck["gait_course"]["pending"].clear()
    with pytest.raises(ValueError):
        gait.Course.restore(ck)
    with pytest.raises(ValueError):
        _advance(c, 3221, agreement=float("nan"))


def test_no_pooled_shortcut():
    c = gait.Course(1, iteration=2900, passed=1)
    _advance(c, 2950, episodes=200, goals=195)
    info = _advance(c, 3000, goals=4)
    assert info["gait_decision"] == "hold"
    assert info["gait_window_goal_rate"] == pytest.approx((.975+.2)/2)
    assert c.stage == 0


@pytest.mark.parametrize("args", [["some.pt", "--direct-gait"], ["--direct-gait", "--std", ".01"],
                                  ["--direct-gait", "--resume"], [], ["a.pt", "--gpus", "1,1"]])
def test_gait_entry_rejects_mixed_modes(args):
    with pytest.raises(SystemExit):
        rl.options(["--toy-root", ".", "--plan", *args])
