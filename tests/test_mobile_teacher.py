"""Actual CPU MuJoCo dynamics with a minimal robot stand-in, no T1 assets."""

from types import SimpleNamespace
import mujoco
import numpy as np
import pytest
import torch

from qyro_t1.contacts import toy_geometry_indices
from t1.course import FAN_HALF_WIDTH, Toy, layout, scene_xml
from tools.mobile_teacher import _mobile_xml, _peaks, _state


_ROBOT = """<mujoco>
    <worldbody><body name="probe" pos="0 0 .025">
    <freejoint/><geom type="sphere" size=".025" mass=".25"/>
    </body></worldbody>
    <keyframe><key name="home" qpos="0 0 .025 1 0 0 0"/></keyframe>
    </mujoco>"""


@pytest.mark.parametrize("suite", ["rich", "varied", "unseen"])
def test_free_toys_match_initial_world_geometry_and_are_reproducible(suite):
    toys = layout(120, 24, "off", FAN_HALF_WIDTH, suite)
    xml = scene_xml(_ROBOT, toys)
    moved = _mobile_xml(xml, toys, 42)
    assert moved == _mobile_xml(xml, toys, 42)
    assert moved != _mobile_xml(xml, toys, 43)
    fixed, mobile = (mujoco.MjModel.from_xml_string(s) for s in (xml, moved))
    assert mobile.nq == fixed.nq + 7*len(toys)
    assert mobile.nv == fixed.nv + 6*len(toys)
    assert mobile.ngeom == fixed.ngeom
    assert np.all((mobile.body_mass[2:] >= .020) & (mobile.body_mass[2:] <= .120))
    assert np.ptp(mobile.body_mass[2:]) > .02
    f, m = mujoco.MjData(fixed), mujoco.MjData(mobile)
    mujoco.mj_forward(fixed, f)
    mujoco.mj_forward(mobile, m)
    ids = toy_geometry_indices(mobile, toys)
    for i in np.flatnonzero(ids >= 0):
        name = mobile.geom(i).name
        j = fixed.geom(name).id
        assert mobile.geom_bodyid[i] == mobile.body(f"toy_{ids[i]:03d}").id
        np.testing.assert_allclose(m.geom_xpos[i], f.geom_xpos[j], atol=1e-8)
        np.testing.assert_allclose(m.geom_xmat[i], f.geom_xmat[j], atol=1e-8)
        np.testing.assert_allclose(mobile.geom_size[i], fixed.geom_size[j], atol=1e-8)


def test_push_moves_free_toy_but_floor_and_toy_pairs_do_not_count():
    # The second and third objects touch each other from the start.
    toys = [Toy("box", x, 0., .02, .02, .05, "1 0 0 1") for x in (.12, .55, .588)]
    xml = scene_xml(_ROBOT, toys)
    model = mujoco.MjModel.from_xml_string(_mobile_xml(xml, toys, 0))
    data = mujoco.MjData(model)
    ids = toy_geometry_indices(model, toys)
    for _ in range(50):
        mujoco.mj_step(model, data)
        assert not _peaks(data, model, ids, len(toys)).any()
    assert data.ncon > 0
    data.qvel[0] = 2.
    peak = torch.zeros(1, len(toys))
    for _ in range(100):
        mujoco.mj_step(model, data)
        peak = torch.maximum(peak, _peaks(data, model, ids, len(toys)))
    assert peak[0, 0] > .5 and not peak[0, 1:].any()
    assert data.qpos[7] > .13


def test_teacher_state_ignores_free_joint_dofs():
    data = SimpleNamespace(qpos=np.zeros(21+7*8), qvel=np.zeros(20+6*8))
    data.qpos[3] = 1.
    before = _state(data)
    data.qpos[21:] = 100.
    data.qvel[20:] = -100.
    after = _state(data)
    assert before[4].shape == before[5].shape == (1, 14)
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b)
