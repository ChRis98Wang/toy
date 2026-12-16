import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from planc_ppo.asset import build, ACTIVE, WHEELS, principal


@pytest.mark.skipif(not os.getenv("T1_ROM_DIR"), reason="requires private T1-V2 URDF")
def test_exported_asset(tmp_path):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics as P
    urdf = Path(os.environ["T1_ROM_DIR"]) / "T1-V2.urdf"
    dest = tmp_path / "T1.usda"
    report = build(urdf, dest)
    assert report["mass_kg"] == pytest.approx(16.190977)
    assert report["collision_shapes"] == 20
    with pytest.raises(FileExistsError):
        build(urdf, dest)
    s = Usd.Stage.Open(str(dest))
    assert s.GetDefaultPrim().HasAPI(P.ArticulationRootAPI)
    assert not any(p.IsA(UsdGeom.Plane) or p.HasAPI(P.DriveAPI, "angular") for p in s.Traverse())
    assert sum(p.IsA(P.FixedJoint) for p in s.Traverse()) == 2
    for link in ET.parse(urdf).getroot().findall("link"):
        m, c, d, q = principal(link)
        api = P.MassAPI(s.GetPrimAtPath("/T1/" + link.get("name")))
        assert api.GetMassAttr().Get() == pytest.approx(m)
        np.testing.assert_allclose(api.GetCenterOfMassAttr().Get(), c, atol=1e-7)
        np.testing.assert_allclose(api.GetDiagonalInertiaAttr().Get(), d, rtol=1e-6)
        quat = api.GetPrincipalAxesAttr().Get()
        actual = [*quat.GetImaginary(), quat.GetReal()]
        assert abs(np.dot(actual, q.as_quat())) == pytest.approx(1.)
    for joint in (*ACTIVE, *WHEELS):
        j = P.RevoluteJoint.Get(s, "/T1/joints/" + joint)
        assert j.GetAxisAttr().Get() == ("X" if "ROLL" in joint else "Y")
        assert j.GetLowerLimitAttr().HasAuthoredValue() == (joint in ACTIVE)
        assert j.GetUpperLimitAttr().HasAuthoredValue() == (joint in ACTIVE)
