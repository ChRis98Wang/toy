"""Optional, licensed T1 integration tests plus fail-closed loader checks."""

import json
import os
import sys

import numpy as np
import pytest

from planc_ppo.model import LEGS, reference_kit, write_report


def test_missing_or_different_kit_fails_before_import(monkeypatch, tmp_path):
    monkeypatch.delenv("T1_ROM_DIR", raising=False)
    with pytest.raises(ValueError, match="T1_ROM_DIR"):
        reference_kit()
    monkeypatch.setenv("T1_ROM_DIR", str(tmp_path))
    (tmp_path / "SHA256SUMS").write_text("fake manifest")
    (tmp_path / "rom.py").write_text("raise AssertionError()")
    with pytest.raises(ValueError, match="Unexpected"):
        reference_kit()


def test_report_never_reuses_existing_file(tmp_path):
    path = tmp_path / "check.json"
    write_report(dict(run=1), path)
    with pytest.raises(FileExistsError):
        write_report(dict(run=2), path)
    assert json.loads(path.read_text()) == {"run": 1}


@pytest.fixture(scope="module")
def matched_kit():
    if not os.environ.get("T1_ROM_DIR"):
        pytest.skip("Private T1_RoM kit missing. Set T1_ROM_DIR to run the simulator checks.")
    from planc_ppo.validate_rom import validate
    import torch

    original = sys.modules.get("rom")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = validate()
    finally:
        torch.set_num_threads(threads)
    assert sys.modules.get("rom") is original
    json.dumps(report, allow_nan=False)
    return report


def test_compiled_t1_and_static_support(matched_kit):
    report = matched_kit
    assert report["model"]["substeps"] == 10
    assert max(report["reference_step_max_abs_error"]) < 1e-10
    checks = report["static_planner"]
    assert checks["feasible"] == [True, False, False]
    assert sum(checks["normal_loads_N"]) == pytest.approx(16.190977*9.81, abs=.01)


def test_one_snapshot_three_plans(matched_kit):
    result = matched_kit["comparison"]
    trials = result["trials"]
    assert [trial["offset_mm"] for trial in trials] == [0, -30, 30]
    assert result["selected_offset_mm"] == min(trials, key=lambda t: t["cost"])["offset_mm"]
    assert result["planner_failure_rate"] == 0.
    nominal = trials[0]
    for trial in trials:
        plan = trial["plan"]
        np.testing.assert_array_equal(plan["state"][0], nominal["plan"]["state"][0])
        np.testing.assert_array_equal(trial["measured"]["state"][0], nominal["measured"]["state"][0])
        node = trial["planned_fl_ms"] // 20
        np.testing.assert_allclose(plan["points_m"][node][0][:2], trial["target_xy_m"])
        np.testing.assert_allclose(plan["forces_N"][node-1][0], 0.)
        assert trial["fl_normal_N_at_planned_contact"] > 0.
        assert trial["post_touchdown_covered"]
        assert {"20", "100", "240"} <= trial["errors_at_ms"].keys()
        for entry in trial["errors_at_ms"].values():
            assert entry.keys() == {"planner", "phase_table", "constant"}
            assert len(entry["planner"]["wheel_radps"]) == 2
    left, right = (t["plan"] for t in trials[1:])
    assert not np.allclose(left["moment_residual_Nm"][node:], right["moment_residual_Nm"][node:])
    assert not np.allclose(left["forces_N"][node:], right["forces_N"][node:])
    assert not np.allclose(left["state"][node+1:], right["state"][node+1:])


def test_paired_foot_response_and_every_substep(matched_kit):
    result = matched_kit["comparison"]
    assert result["paired_reference_checked"]
    summary = matched_kit["summary"]
    assert summary["fl_relative_mm"]["cop_error_mm"]["n"] == 2
    assert summary["accepted_com_mm"]["240"]["planner"]["n"] == 3
    assert summary["missing_touchdowns"] == dict.fromkeys(LEGS, 0)
    for trial in result["trials"]:
        measured = trial["measured"]
        loads = np.array(measured["normal_loads_N"])
        assert loads.shape == (350, 4)
        for i, leg in enumerate(LEGS):
            contact = measured["first_contact"][leg]
            index = contact["time_ms"] // 2
            assert contact["unloaded_ms"] >= 20
            assert np.all(loads[index-10:index,i] < 1.) and loads[index,i] >= 1.
            assert loads[index,i] == pytest.approx(contact["normal_N"])
            assert np.isfinite(contact["cop_xy_m"]).all()
        fl = measured["first_contact"]["FL"]
        assert max(map(int, trial["errors_at_ms"])) >= fl["time_ms"] + 100
        assert fl["inside_square"] == (fl["square_margin_mm"] > 0.)
        if trial["offset_mm"]:
            assert trial["relative"]["cop_error_mm"] != fl["cop_error_mm"]
