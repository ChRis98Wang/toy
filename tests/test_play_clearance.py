"""CPU checks of the Play clearance readout and high-friction support."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from tools.play_clearance import ground_clearance_mm


def test_unnamed_scene_has_no_t1_readout():
    model = mj.MjModel.from_xml_string("<mujoco/>")
    assert ground_clearance_mm(model, mj.MjData(model)) is None


@pytest.mark.parametrize("orientation", ["1 0 0 0", "1 0.2 -0.3 0.1"])
def test_tilted_wheel_rim_and_offset_floor(orientation):
    # Wheel RL has axial projection 3/5 and radial projection 4/5.
    # Wheel RR lies on its side. A hub-height-minus-radius estimate fails both.
    xml = f"""<mujoco><worldbody><body pos="0 0 .3" quat="{orientation}">
        <geom name="floor" type="plane" pos="0 0 .04" size="1 1 .1"/>
        <geom name="foot_RR" type="cylinder" pos="0 0 .056" size=".07 .015"/>
        <geom name="foot_FL" type="sphere" pos="0 0 .059" size=".022"/>
        <geom name="foot_FR" type="sphere" pos="0 0 .072" size=".022"/>
        <geom name="foot_RL" type="cylinder" pos="0 0 .103" size=".07 .015" zaxis="0 4 -3"/>
    </body></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert data.ncon == 0  # Static geoms. No solver contacts to read.
    for _ in range(2):
        np.testing.assert_allclose(ground_clearance_mm(model, data), [-3., 10., -2., 1.], atol=1e-8)


def test_t1_standing_high_friction_contact_cone():
    import t1

    if not (Path(t1.__file__).resolve().parents[1] / "assets/t1.xml").is_file():
        pytest.skip("Requires the local T1 MJCF")
    from t1.course import scene_xml
    from t1.robot import robot_xml

    def maximum_sink_mm(mu, cone):
        model = mj.MjModel.from_xml_string(scene_xml(robot_xml(), [], dr_profile="deploy"))
        model.opt.timestep = .004
        model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        model.opt.iterations, model.opt.ls_iterations, model.opt.ccd_iterations = 12, 8, 32
        model.opt.impratio, model.opt.tolerance, model.opt.ls_tolerance = 1., 1e-8, .01
        model.opt.cone = cone
        model.geom("floor").friction[0] = mu
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key("home").id)
        mj.mj_forward(model, data)
        np.testing.assert_allclose(ground_clearance_mm(model, data), 0., atol=.1)
        worst = np.zeros(4)
        for _ in range(500):
            mj.mj_step(model, data)
            # Geom transforms here correspond to the beginning of this substep.
            worst = np.maximum(worst, -ground_clearance_mm(model, data))
        return worst

    # Same MJCF, PD targets and solref for both cones. No policy or random draws.
    pyramid = mj.mjtCone.mjCONE_PYRAMIDAL
    ellipse = mj.mjtCone.mjCONE_ELLIPTIC
    assert maximum_sink_mm(.5, pyramid).max() < 5.
    assert maximum_sink_mm(4.5, pyramid)[:2].min() > 20.
    for mu in (1., 4.5):
        assert maximum_sink_mm(mu, ellipse).max() < 5.
    # Native MuJoCo 3.8 at low friction has a larger wheel transient
    # (6.72 mm in the reference pose). Keep a separate regression bound.
    low = maximum_sink_mm(.5, ellipse)
    assert low[:2].max() < 5.
    assert low[2:].max() < (8. if mj.__version__.startswith("3.8.") else 5.)


def test_view_toggle_only_changes_foot_visibility():
    from tools.sim_play import foot_view

    xml = '<mujoco><asset><mesh name="m" vertex="0 0 0  .01 0 0  0 .01 0  0 0 .01"/></asset><worldbody>'
    for leg in ("FL", "FR", "RL", "RR"):
        xml += f'''<body><geom name="foot_{leg}" type="sphere" size=".02" rgba="0 0 0 0"/>
          <geom name="stl_{leg}" type="mesh" mesh="m" contype="0" conaffinity="0"/></body>'''
    m = mj.MjModel.from_xml_string(xml + '</worldbody></mujoco>')
    before = [x.copy() for x in (m.geom_pos, m.geom_quat, m.geom_size, m.geom_contype)]
    for mode in ("collision", "mesh"):
        assert foot_view(m, mode) == mode
        for leg in ("FL", "FR", "RL", "RR"):
            assert m.geom("foot_" + leg).rgba[-1] == (mode == "collision")
            assert m.geom("stl_" + leg).rgba[-1] == (mode == "mesh")
        for found, expected in zip((m.geom_pos, m.geom_quat, m.geom_size, m.geom_contype), before):
            np.testing.assert_array_equal(found, expected)


def test_replay_contacts_and_randomization_are_separate():
    from tools.sim_play import options
    assert options([]).contact_cone == "elliptic"
    assert options(["--contact-cone", "checkpoint"]).contact_cone == "checkpoint"
    with pytest.raises(SystemExit):
        options(["--firm-floor", "--dr-profile", "deploy"])
