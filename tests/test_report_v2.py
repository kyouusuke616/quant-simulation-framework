"""E9.2: schema v2 reports, v1 compatibility and the published JSON Schema (offline)."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from simulation.report import (SamplingConfig, SimulationConfig, json_safe_ratio,
                               read_replay, read_replay_settings, read_report,
                               run_simulation, write_report)
from tests.json_schema_subset import validate

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_V1 = ROOT / "tests" / "fixtures" / "report_v1_synthetic.json"
SCHEMA = json.loads((ROOT / "docs" / "report-schema-v2.json").read_text(encoding="utf-8"))
# SHA-256 of the fixture as written by the schema-v1 code at commit a312089.
FIXTURE_V1_SHA256 = "ca330600264287eec97e3101082302c66273e46cae56214d2b3638f39b1c18f7"
NUMERIC_V1_SECTIONS = ("last_price", "parameters", "results", "convergence",
                       "out_of_sample", "calibration_sensitivity")


@pytest.fixture(scope="module")
def saved_v1():
    return json.loads(FIXTURE_V1.read_text(encoding="utf-8"))


def _v2(saved, mode, **config_changes):
    config = SimulationConfig(**{**saved["simulation"], **config_changes})
    return run_simulation(saved["historical_data"], config, schema_version=2,
                          sampling=SamplingConfig(mode, 16))


def test_fixture_is_the_frozen_v1_file():
    import hashlib
    assert hashlib.sha256(FIXTURE_V1.read_bytes()).hexdigest() == FIXTURE_V1_SHA256


def test_v1_fixture_replays_with_identical_numbers(saved_v1, tmp_path):
    assert read_report(FIXTURE_V1) == saved_v1
    snapshot, config = read_replay(FIXTURE_V1)
    historical = {"calibration_observations": 40, "horizon_days": 1, "alpha": 0.95}
    sensitivity = {"mu_delta": 0.02, "sigma_relative_delta": 0.2}
    replay, _ = run_simulation(snapshot, config, historical, sensitivity)
    for key in NUMERIC_V1_SECTIONS:
        assert replay[key] == saved_v1[key], key
    destination = tmp_path / "replay" / "report.json"
    write_report(replay, destination)
    assert {k: v for k, v in json.loads(destination.read_text()).items() if k != "environment"} == \
        {k: v for k, v in saved_v1.items() if k != "environment"}


def test_v1_default_output_is_unchanged(saved_v1):
    replay, _ = run_simulation(saved_v1["historical_data"],
                               SimulationConfig(**saved_v1["simulation"]))
    assert replay["schema_version"] == 1
    assert "sampling" not in replay and "measure" not in replay


@pytest.mark.parametrize("mode", ["none", "antithetic", "qmc"])
def test_v2_validates_against_published_schema_and_replays(saved_v1, tmp_path, mode):
    report, paths = _v2(saved_v1, mode)
    assert validate(report, SCHEMA) == []
    json.dumps(report, allow_nan=False)
    assert report["measure"] == "physical"
    assert report["sampling"]["variance_reduction"] == mode
    assert report["sampling"]["exact_on_grid"] is True
    assert ("risk_intervals" in report["results"]) == (mode == "none")
    assert ("convergence" in report) == (mode == "none")
    assert paths.shape == (saved_v1["simulation"]["steps"] + 1, saved_v1["simulation"]["n_sims"])
    path = tmp_path / f"{mode}.json"
    write_report(report, path)
    assert read_report(path) == report
    settings = read_replay_settings(path)
    assert settings["sampling"] == SamplingConfig(mode, 16)


def test_v2_plain_numbers_equal_v1(saved_v1):
    report, _ = _v2(saved_v1, "none")
    for key in ("last_price", "parameters", "convergence"):
        assert report[key] == saved_v1[key]
    assert report["results"]["risk"] == saved_v1["results"]["risk"]
    block = report["results"]["risk_intervals"]
    assert block["units"] == {"prob_loss": "probability", "var": "asset_price_currency",
                              "cvar": "asset_price_currency"}
    assert block["parameter_scope"] == "fixed_calibrated_gbm_parameters"
    old = saved_v1["results"]["risk_intervals"]
    assert {k: block[k] for k in old} == old


def test_infinite_vrf_is_null_with_note():
    assert json_safe_ratio(float("inf"))[0] is None
    assert isinstance(json_safe_ratio(float("inf"))[1], str)
    assert json_safe_ratio(2.5) == (2.5, None)
    with pytest.raises(ValueError):
        json_safe_ratio(float("nan"))


def test_tampered_v2_rejected(saved_v1, tmp_path):
    report, _ = _v2(saved_v1, "antithetic")
    bad = deepcopy(report)
    bad["results"]["terminal_mean_estimator"]["standard_error"] *= 2
    path = tmp_path / "bad.json"
    write_report(bad, path)
    with pytest.raises(ValueError, match="Replay result mismatch"):
        read_report(path)


def test_schema_v2_rejects_v1_and_unknown_models(saved_v1):
    assert validate(saved_v1, SCHEMA) != []
    report, _ = _v2(saved_v1, "none")
    report["model"] = "unknown"
    assert validate(report, SCHEMA) != []


def test_invalid_sampling_and_version():
    with pytest.raises(ValueError):
        SamplingConfig("control")
    with pytest.raises(ValueError):
        SamplingConfig("qmc", True)
    with pytest.raises(ValueError):
        run_simulation({}, SimulationConfig(), schema_version=3)


def test_subset_validator_agrees_with_jsonschema_when_available(saved_v1):
    jsonschema = pytest.importorskip("jsonschema")
    report, _ = _v2(saved_v1, "qmc")
    jsonschema.Draft202012Validator(SCHEMA).validate(report)
    assert not jsonschema.Draft202012Validator(SCHEMA).is_valid(saved_v1)
