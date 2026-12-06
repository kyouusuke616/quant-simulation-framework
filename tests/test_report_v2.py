"""E9.2: schema v2 reports, v1 compatibility and the published JSON Schema (offline)."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulation.report import (REPORT_V2_SCHEMA_BRANCHES, REPORT_V2_TOP_LEVEL_KEYS,
                               SamplingConfig, SimulationConfig,
                               historical_snapshot,
                               json_safe_ratio, read_replay, read_replay_settings,
                               read_report, run_simulation, write_report)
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


# ---------------------------------------------------------------------------
# Extended coverage (testador_quant, target 789a650). Offline, fixed seeds.

HISTORICAL_FROM_FIXTURE_KEYS = ("calibration_observations", "horizon_days", "alpha")


@pytest.fixture()
def constant_snapshot():
    # Zero log-returns -> sigma = 0 and mu = 0: every simulated price is s0.
    return historical_snapshot(
        pd.Series([100.0] * 4, index=pd.date_range("2026-01-01", periods=4)),
        ticker="CONSTANT", period="fixture", retrieved_at="2026-01-09T00:00:00Z",
        source="deterministic_test_fixture")


def _roundtrip(report, path):
    write_report(report, path)
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    return read_report(path)


def _diagnostic_configs(saved):
    """Derive the OOS / sensitivity inputs from the frozen v1 fixture."""
    protocol = saved["out_of_sample"]["protocol"]
    historical = {key: protocol[key] for key in HISTORICAL_FROM_FIXTURE_KEYS}
    configuration = saved["calibration_sensitivity"]["configuration"]
    sensitivity = {key: configuration[key] for key in ("mu_delta", "sigma_relative_delta")}
    return historical, sensitivity


def test_antithetic_zero_volatility_vrf_is_null_and_replays(constant_snapshot, tmp_path):
    config = SimulationConfig(horizon=0.5, steps=1, n_sims=4, seed=7)
    report, paths = run_simulation(constant_snapshot, config, schema_version=2,
                                   sampling=SamplingConfig("antithetic"))
    assert report["model_parameters"]["single_asset_gbm"]["sigma"] == 0.0
    np.testing.assert_array_equal(paths, 100.0)
    estimator = report["results"]["terminal_mean_estimator"]
    assert estimator["theoretical_vrf"] is None
    assert isinstance(estimator["theoretical_vrf_note"], str) and estimator["theoretical_vrf_note"]
    assert estimator["estimate"] == 100.0
    assert estimator["standard_error"] == 0.0
    json.dumps(report, allow_nan=False)
    assert validate(report, SCHEMA) == []
    assert _roundtrip(report, tmp_path / "anti-const.json") == report
    assert read_replay_settings(tmp_path / "anti-const.json")["sampling"] == \
        SamplingConfig("antithetic", 16)


def test_positive_volatility_vrf_is_finite_with_null_note(saved_v1):
    report, _ = _v2(saved_v1, "antithetic")
    estimator = report["results"]["terminal_mean_estimator"]
    sigma = report["parameters"]["sigma"]
    horizon = saved_v1["simulation"]["horizon"]
    # Independent reference: VRF = 1 / (1 - exp(-sigma^2 T)).
    assert estimator["theoretical_vrf"] == pytest.approx(
        1.0 / (1.0 - math.exp(-sigma * sigma * horizon)), rel=1e-12)
    assert estimator["theoretical_vrf_note"] is None


def test_v2_single_path_single_step(saved_v1, tmp_path):
    report, paths = _v2(saved_v1, "none", n_sims=1, steps=1)
    assert paths.shape == (2, 1)
    assert paths[0, 0] == report["last_price"]
    results = report["results"]
    assert results["terminal_mean_estimator"]["standard_error"] is None
    assert results["terminal_mean_estimator"]["n_sims"] == 1
    ci = results["terminal_mean_confidence_interval"]
    assert ci["lower"] is None and ci["upper"] is None
    cvar = results["risk_intervals"]["cvar"]
    assert cvar["lower"] is None and cvar["upper"] is None and cvar["note"]
    checkpoints = report["convergence_estimator"]["checkpoints"]
    assert [row["n_units"] for row in checkpoints] == [1]
    assert checkpoints[0]["standard_error"] is None
    assert validate(report, SCHEMA) == []
    assert _roundtrip(report, tmp_path / "n1.json") == report


@pytest.mark.parametrize("n_sims", [1, 3, 255])
def test_antithetic_odd_n_sims_rejected(saved_v1, n_sims):
    with pytest.raises(ValueError, match="even n_sims"):
        _v2(saved_v1, "antithetic", n_sims=n_sims, steps=1)


@pytest.mark.parametrize("n_sims, message", [
    (8, "divisible by qmc_scrambles"),     # fewer points than scrambles
    (24, "divisible by qmc_scrambles"),    # not a multiple of R = 16
    (48, "power of two"),                  # 48 / 16 = 3 points per scramble
    (16 * 6, "power of two"),
])
def test_qmc_n_sims_not_r_times_power_of_two_rejected(saved_v1, n_sims, message):
    with pytest.raises(ValueError, match=message):
        _v2(saved_v1, "qmc", n_sims=n_sims, steps=1)


def test_qmc_minimal_layouts_serialize(saved_v1, tmp_path):
    # n_sims = R * 2^0: one point per scramble is a valid layout.
    report, _ = _v2(saved_v1, "qmc", n_sims=16, steps=1)
    assert report["sampling"]["qmc_points_per_scramble"] == 1
    assert report["results"]["terminal_mean_estimator"]["standard_error"] > 0
    assert validate(report, SCHEMA) == []
    assert _roundtrip(report, tmp_path / "qmc16.json") == report


def test_v2_with_out_of_sample_and_sensitivity_replays(saved_v1, tmp_path):
    historical, sensitivity = _diagnostic_configs(saved_v1)
    config = SimulationConfig(**saved_v1["simulation"])
    for mode in ("none", "antithetic"):
        report, _ = run_simulation(saved_v1["historical_data"], config, historical,
                                   sensitivity, schema_version=2,
                                   sampling=SamplingConfig(mode, 16))
        assert validate(report, SCHEMA) == []
        # The diagnostics do not depend on the sampling mode: same as the v1 fixture.
        assert report["out_of_sample"] == saved_v1["out_of_sample"]
        assert report["calibration_sensitivity"] == saved_v1["calibration_sensitivity"]
        path = tmp_path / f"diag-{mode}.json"
        assert _roundtrip(report, path) == report
        for section, mutate in (
                ("out_of_sample", lambda r: r["out_of_sample"]["evaluation"].update(
                    {"violation_rate": 0.5})),
                ("calibration_sensitivity", lambda r: r["calibration_sensitivity"][
                    "configuration"].update({"mu_delta": 0.03}))):
            bad = deepcopy(report)
            mutate(bad)
            bad_path = tmp_path / f"diag-{mode}-{section}.json"
            write_report(bad, bad_path)
            with pytest.raises(ValueError, match=f"Replay result mismatch in {section}"):
                read_report(bad_path)


def _tamper_cases():
    return [
        ("sampling-mode", lambda r: r["sampling"].update({"variance_reduction": "none"})),
        ("sampling-rng", lambda r: r["sampling"].update({"rng": "MT19937"})),
        ("sampling-exact", lambda r: r["sampling"].update({"exact_on_grid": False})),
        ("sampling-scrambles", lambda r: r["sampling"].update({"qmc_scrambles": 16})),
        ("measure", lambda r: r.update({"measure": "risk_neutral"})),
        ("model-params-mu", lambda r: r["model_parameters"]["single_asset_gbm"].update(
            {"mu": r["model_parameters"]["single_asset_gbm"]["mu"] + 1e-9})),
        ("model-params-units", lambda r: r["model_parameters"]["single_asset_gbm"][
            "units"].update({"sigma": "year^-1"})),
        ("model-params-extra", lambda r: r["model_parameters"].update({"heston": {}})),
        ("conv-estimate", lambda r: r["convergence_estimator"]["checkpoints"][-1].update(
            {"estimate": r["convergence_estimator"]["checkpoints"][-1]["estimate"] + 1e-9})),
        ("conv-name", lambda r: r["convergence_estimator"].update(
            {"estimator": "mean_estimator"})),
        ("conv-dropped", lambda r: r.pop("convergence_estimator")),
    ]


@pytest.mark.parametrize("label, mutate", _tamper_cases(), ids=[c[0] for c in _tamper_cases()])
def test_tampered_v2_sections_rejected(saved_v1, tmp_path, label, mutate):
    report, _ = _v2(saved_v1, "antithetic")
    bad = deepcopy(report)
    mutate(bad)
    assert bad != report
    path = tmp_path / f"{label}.json"
    write_report(bad, path)
    with pytest.raises(ValueError, match="Replay result mismatch"):
        read_report(path)


def test_tampered_iid_only_sections_rejected(saved_v1, tmp_path):
    report, _ = _v2(saved_v1, "none")
    for label, mutate in (
            ("risk-units", lambda r: r["results"]["risk_intervals"]["units"].update(
                {"var": "probability"})),
            ("risk-scope", lambda r: r["results"]["risk_intervals"].update(
                {"parameter_scope": "calibration_uncertainty"})),
            ("risk-dropped", lambda r: r["results"].pop("risk_intervals")),
            ("legacy-convergence", lambda r: r.pop("convergence"))):
        bad = deepcopy(report)
        mutate(bad)
        path = tmp_path / f"{label}.json"
        write_report(bad, path)
        with pytest.raises(ValueError, match="Replay result mismatch"):
            read_report(path)


def test_known_but_not_replayable_model_rejected(saved_v1, tmp_path):
    report, _ = _v2(saved_v1, "none")
    report["model"] = "heston"
    path = tmp_path / "heston.json"
    write_report(report, path)
    with pytest.raises(ValueError, match="not supported yet"):
        read_report(path)
    with pytest.raises(ValueError, match="not supported yet"):
        read_replay_settings(path)
    report["model"] = "unknown_model"
    write_report(report, path)
    with pytest.raises(ValueError, match="Unsupported report schema/model"):
        read_report(path)


@pytest.mark.parametrize("version", [0, 3, 99, "2"])
def test_unknown_schema_version_rejected_on_read(saved_v1, tmp_path, version):
    report, _ = _v2(saved_v1, "none")
    report["schema_version"] = version
    path = tmp_path / "version.json"
    write_report(report, path)
    with pytest.raises(ValueError):
        read_report(path)


@pytest.mark.parametrize("version", [0, 3, "2", None])
def test_unknown_schema_version_rejected_on_run(saved_v1, version):
    with pytest.raises(ValueError):
        run_simulation(saved_v1["historical_data"], SimulationConfig(**saved_v1["simulation"]),
                       schema_version=version)


def test_sampling_requires_schema_v2(saved_v1):
    with pytest.raises(ValueError, match="schema_version=2"):
        run_simulation(saved_v1["historical_data"], SimulationConfig(**saved_v1["simulation"]),
                       sampling=SamplingConfig("antithetic"))
    with pytest.raises(ValueError, match="SamplingConfig"):
        run_simulation(saved_v1["historical_data"], SimulationConfig(**saved_v1["simulation"]),
                       schema_version=2, sampling={"variance_reduction": "none"})


def _independent_gbm_parameters(snapshot):
    """Recompute (s0, mu, sigma) from the raw closes, not via the production code."""
    closes = np.array([row["close"] for row in snapshot["observations"]])
    log_returns = np.diff(np.log(closes))
    sigma = math.sqrt(252.0) * float(np.std(log_returns, ddof=1))
    mu = 252.0 * float(np.mean(log_returns)) + 0.5 * sigma * sigma
    return float(closes[-1]), mu, sigma


@pytest.mark.parametrize("mode", ["none", "antithetic", "qmc"])
def test_terminal_mean_estimator_matches_lognormal_law(saved_v1, mode):
    """E[S_T] = s0*exp(mu*T) within 4 SE of the reported estimator.

    N = 4096, steps = 1 (exact lognormal increments: the grid adds no bias),
    fixed seed. For "none"/"antithetic" the estimator is asymptotically
    normal, P(|Z| > 4) ~ 6e-5; for QMC the SE comes from R = 16 independent
    scrambles, so the studentized error is ~t_15 and P(|t_15| > 4) ~ 1e-3.
    With a fixed seed the test is deterministic; the 4 SE bound only makes a
    spurious failure under a future RNG change unlikely. The SE itself is
    checked against the analytic standard deviation of the estimator.
    """
    n_sims, horizon = 4096, 0.5
    report, _ = _v2(saved_v1, mode, n_sims=n_sims, steps=1, horizon=horizon)
    s0, mu, sigma = _independent_gbm_parameters(saved_v1["historical_data"])
    params = report["model_parameters"]["single_asset_gbm"]
    assert params["s0"] == pytest.approx(s0, rel=1e-12)
    assert params["mu"] == pytest.approx(mu, rel=1e-9)
    assert params["sigma"] == pytest.approx(sigma, rel=1e-9)
    expected = s0 * math.exp(mu * horizon)
    variance = s0 ** 2 * math.exp(2 * mu * horizon) * math.expm1(sigma ** 2 * horizon)
    estimator = report["results"]["terminal_mean_estimator"]
    assert estimator["n_sims"] == n_sims
    se = estimator["standard_error"]
    assert se is not None and se > 0
    assert abs(estimator["estimate"] - expected) <= 4 * se
    plain_se = math.sqrt(variance / n_sims)
    if mode == "none":
        # Sample SD vs analytic SD: relative error ~ 1/sqrt(2N) ~ 1.1% here.
        assert se == pytest.approx(plain_se, rel=0.1)
    elif mode == "antithetic":
        vrf = estimator["theoretical_vrf"]
        assert vrf == pytest.approx(1.0 / -math.expm1(-sigma ** 2 * horizon), rel=1e-9)
        # SE over 2048 pairs: ~1.6% relative error of the SD estimate; allow 20%.
        assert se == pytest.approx(plain_se / math.sqrt(vrf), rel=0.2)
    else:
        # RQMC at N = 4096 should beat plain MC clearly (smooth 1-D integrand).
        assert se < plain_se / 5
    assert report["results"]["terminal"]["mean"]["theoretical"] == pytest.approx(expected, rel=1e-9)
    assert report["convergence_estimator"]["theoretical"] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# Regressions (corretor, E9 review findings 1-5). Offline, fixed seeds.

@pytest.mark.parametrize("mode", ["antithetic", "qmc"])
def test_read_replay_refuses_v2_variance_reduction(saved_v1, tmp_path, mode):
    """(snapshot, config) alone would silently re-run plain i.i.d. sampling."""
    report, _ = _v2(saved_v1, mode)
    path = tmp_path / f"{mode}.json"
    write_report(report, path)
    with pytest.raises(ValueError, match="read_replay_settings"):
        read_replay(path)
    assert read_replay_settings(path)["sampling"] == SamplingConfig(mode, 16)


def test_read_replay_keeps_v1_and_v2_plain(saved_v1, tmp_path):
    report, _ = _v2(saved_v1, "none")
    path = tmp_path / "none.json"
    write_report(report, path)
    snapshot, config = read_replay(path)
    assert snapshot == report["historical_data"]
    assert config == SimulationConfig(**report["simulation"])
    assert read_replay(FIXTURE_V1)[1] == SimulationConfig(**saved_v1["simulation"])


@pytest.mark.parametrize("schema_version", [1, 2])
def test_missing_schema_version_is_value_error(saved_v1, tmp_path, schema_version):
    report = deepcopy(saved_v1) if schema_version == 1 else _v2(saved_v1, "none")[0]
    del report["schema_version"]
    path = tmp_path / "no-version.json"
    write_report(report, path)
    with pytest.raises(ValueError, match="schema_version"):
        read_report(path)


@pytest.mark.parametrize("section", ["sampling", "historical_data", "simulation"])
def test_v2_missing_section_is_value_error(saved_v1, tmp_path, section):
    report, _ = _v2(saved_v1, "antithetic")
    del report[section]
    path = tmp_path / "missing.json"
    write_report(report, path)
    with pytest.raises(ValueError, match=section):
        read_report(path)


def test_v2_sampling_without_mode_is_value_error(saved_v1, tmp_path):
    report, _ = _v2(saved_v1, "qmc")
    del report["sampling"]["variance_reduction"]
    path = tmp_path / "no-mode.json"
    write_report(report, path)
    with pytest.raises(ValueError, match="variance_reduction"):
        read_report(path)


@pytest.mark.parametrize("schema_version", [1, 2])
@pytest.mark.parametrize("version", [True, False, 1.0, 2.0])
def test_schema_version_must_be_an_int(saved_v1, tmp_path, schema_version, version):
    report = deepcopy(saved_v1) if schema_version == 1 else _v2(saved_v1, "none")[0]
    report["schema_version"] = version
    path = tmp_path / "typed-version.json"
    write_report(report, path)
    with pytest.raises(ValueError, match="schema_version"):
        read_report(path)


def test_v2_extra_top_level_key_rejected(saved_v1, tmp_path):
    report, _ = _v2(saved_v1, "none")
    report["unexpected"] = 1
    assert validate(report, SCHEMA) != []
    path = tmp_path / "extra.json"
    write_report(report, path)
    with pytest.raises(ValueError, match="unexpected"):
        read_report(path)


def test_top_level_key_constant_matches_schema():
    """One anyOf branch per (report_kind, model); its properties mirror the code constant."""
    assert set(REPORT_V2_TOP_LEVEL_KEYS) == set(REPORT_V2_SCHEMA_BRANCHES)
    assert [branch["$ref"] for branch in SCHEMA["anyOf"]] == \
        [f"#/$defs/{name}" for name in REPORT_V2_SCHEMA_BRANCHES.values()]
    for pair, keys in REPORT_V2_TOP_LEVEL_KEYS.items():
        branch = SCHEMA["$defs"][REPORT_V2_SCHEMA_BRANCHES[pair]]
        assert keys == frozenset(branch["properties"]), pair
        assert branch["additionalProperties"] is False
        assert branch["properties"]["report_kind"] == {"const": pair[0]}
        assert branch["properties"]["model"] == {"const": pair[1]}


def test_schema_variance_reduction_enum_matches_code(saved_v1):
    """'control' is an estimator, not a sampling mode: neither code nor schema accept it."""
    expected = ["none", "antithetic", "qmc"]
    assert SCHEMA["$defs"]["sampling"]["properties"]["variance_reduction"]["enum"] == expected
    assert SCHEMA["$defs"]["convergence_estimator"]["properties"][
        "variance_reduction"]["enum"] == expected
    report, _ = _v2(saved_v1, "none")
    report["sampling"]["variance_reduction"] = "control"
    assert validate(report, SCHEMA) != []
    report, _ = _v2(saved_v1, "none")
    report["convergence_estimator"]["variance_reduction"] = "control"
    assert validate(report, SCHEMA) != []


def test_schema_confidence_levels_exclude_one(saved_v1):
    """SimulationConfig and the interval helpers require 0 < level < 1."""
    with pytest.raises(ValueError):
        SimulationConfig(confidence=1.0)
    report, _ = _v2(saved_v1, "none")
    report["simulation"]["confidence"] = 1.0
    assert validate(report, SCHEMA) != []
    report, _ = _v2(saved_v1, "none")
    report["results"]["risk_intervals"]["level"] = 1.0
    assert validate(report, SCHEMA) != []


# --- Residual P3 of the E9 re-review: malformed saved settings -> ValueError ---

def _write(tmp_path, report, name="malformed.json"):
    path = tmp_path / name
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.mark.parametrize("version", [1, 2])
def test_unknown_simulation_key_is_value_error(saved_v1, tmp_path, version):
    report = deepcopy(saved_v1) if version == 1 else _v2(saved_v1, "none")[0]
    report["simulation"]["foo"] = 1
    with pytest.raises(ValueError, match="simulation has unknown keys"):
        read_report(_write(tmp_path, report))


@pytest.mark.parametrize("version", [1, 2])
def test_wrongly_typed_simulation_value_is_value_error(saved_v1, tmp_path, version):
    report = deepcopy(saved_v1) if version == 1 else _v2(saved_v1, "none")[0]
    report["simulation"]["horizon"] = "half"
    with pytest.raises(ValueError):
        read_report(_write(tmp_path, report))


@pytest.mark.parametrize("damage", ["no_protocol", "protocol_not_object", "protocol_missing_alpha",
                                    "no_configuration", "configuration_missing_mu_delta"])
def test_malformed_diagnostic_blocks_are_value_errors(saved_v1, tmp_path, damage):
    report = deepcopy(saved_v1)
    if damage == "no_protocol":
        report["out_of_sample"] = {}
    elif damage == "protocol_not_object":
        report["out_of_sample"]["protocol"] = [1]
    elif damage == "protocol_missing_alpha":
        del report["out_of_sample"]["protocol"]["alpha"]
    elif damage == "no_configuration":
        del report["calibration_sensitivity"]["configuration"]
    else:
        del report["calibration_sensitivity"]["configuration"]["mu_delta"]
    with pytest.raises(ValueError, match="Malformed report"):
        read_report(_write(tmp_path, report))


def test_v1_missing_model_or_snapshot_is_value_error(saved_v1, tmp_path):
    for key in ("model", "historical_data", "simulation"):
        report = deepcopy(saved_v1)
        del report[key]
        with pytest.raises(ValueError):
            read_report(_write(tmp_path, report, f"no_{key}.json"))
