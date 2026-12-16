import pytest
from planc_ppo.course import advance


def report(n, a, b):
    return dict(protocol="strict", episodes=40, toys=n, clean_goal_rate=(a+b)/2,
                phases={"0.0": dict(episodes=20, clean_goal_rate=a), "0.5": dict(episodes=20, clean_goal_rate=b)})


def test_promotion_uses_strict_paired_validation():
    assert advance(0, 1, report(0, .95, 1.)) == (0, 0)
    assert advance(0, 1, report(0, 1., 1.)) == (4, 0)
    assert advance(16, 0, report(16, .65, .65)) == (16, 1)
    assert advance(16, 1, report(16, .60, .65)) == (16, 0)
    assert advance(16, 1, report(16, .65, .65)) == (32, 0)
    assert advance(96, 1, report(96, .8, .8)) == (None, 0)
    with pytest.raises(ValueError):
        advance(16, 1, dict(report(16, 1., 1.), protocol="continue"))
    with pytest.raises(ValueError):
        advance(16, 1, dict(report(16, 1., 1.), episodes=2))
