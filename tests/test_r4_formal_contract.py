import json
import sys
from pathlib import Path

import numpy as np
import pytest

from deltatilt.physical.calibration import CalibrationData, Candidate
from deltatilt.physical.paired_delta import choose_precision_count, plan_delta

_POSITIVE_PANEL = (
    Path(__file__).resolve().parents[3]
    / "outputs"
    / "mock-staging-20261210"
    / "positive_panel"
)
if _POSITIVE_PANEL.is_dir() and str(_POSITIVE_PANEL) not in sys.path:
    sys.path.insert(0, str(_POSITIVE_PANEL))

import acceptance  # noqa: E402


def _make_calibration_data(n_per_region=128):
    n = 2 * n_per_region
    region = np.concatenate([np.zeros(n_per_region, dtype=int), np.ones(n_per_region, dtype=int)])
    return CalibrationData(
        y=np.zeros((n, 2)),
        region=region,
        log_f=np.zeros(n),
        log_pre=np.zeros(n),
        log_jac=np.zeros(n),
        source_u=np.zeros((n, 4)),
        sample_ids=np.arange(n),
    )


def _make_receipt(seed, freeze_id="r4-freeze-contract", track=None, **overrides):
    if track is None:
        track = "unsimplified_continuous" if seed == 1024 else "precomputed_continuous_pool"
    record = {
        "seed": seed,
        "freeze_id": freeze_id,
        "track": track,
        "groups": 20,
        "production_batches": 160,
        "completed_normally": True,
        "upper_bounds": {
            "risk": 0.65,
            "mse512": 0.85,
            "labels": 0.78,
        },
        "c4_signed_upper": {
            "matched_quota": -0.02,
            "own_energy_grid": -0.015,
        },
        "precision": {
            "ss": {
                "mse": 0.00025,
                "bias": 0.035,
                "halfwidths": [0.12, 0.13, 0.11, 0.14],
            },
            "mv": {
                "mse": 0.00020,
                "bias": 0.030,
                "halfwidths": [0.10, 0.11, 0.12, 0.13],
            },
        },
        "fits": {
            "attempted": 100,
            "converged": 100,
        },
        "references": {
            mol: {
                "pass": True,
                "n_hf": 512,
                "p_halfwidth": 0.002,
                "free_energy_halfwidth": 0.008,
            }
            for mol in ("F1", "F2", "F3", "F4")
        },
        "reference_stability": True,
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(record.get(key), dict):
            record[key] = {**record[key], **value}
        else:
            record[key] = value
    return record


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_valid_formal_dir(root, freeze_id="r4-freeze-contract"):
    _write_json(root / "frozen.json", {"freeze_id": freeze_id, "RT": 0.59616})
    _write_json(root / "A.json", {"pass": True, "freeze_id": freeze_id, "seed": 883201})
    all_seeds = (1024, *acceptance.COHORTS[0], *acceptance.COHORTS[1])
    for seed in all_seeds:
        _write_json(
            root / "streams" / str(seed) / "receipt.json",
            _make_receipt(seed, freeze_id=freeze_id),
        )
    return root


def test_choose_precision_count_keeps_015_005_defaults():
    # At n=128 with p=0.04, chi=[0.36, 0.36], q=0.5, rt=0.59616:
    # interval_critical * sd ≈ 0.1239, so 0.118 < halfwidth <= 0.135 <= 0.15.
    default_hw = choose_precision_count(0.04, [0.36, 0.36], 0.5, 0.0, [128, 192], 0.59616)
    assert default_hw["status"] == "ok"
    assert default_hw["n_star"] == 128

    cushioned_hw = choose_precision_count(
        0.04,
        [0.36, 0.36],
        0.5,
        0.0,
        [128, 192],
        0.59616,
        halfwidth_limit=0.118,
        bias_limit=0.05,
    )
    assert cushioned_hw["status"] == "ok"
    assert cushioned_hw["n_star"] == 192

    # At n=384 with bias_assurance=True, p=0.04, chi=[0.09, 0.09]:
    # halfwidth ≈ 0.0358 <= 0.118, while bias allowance ≈ 0.0483 (0.048 < allowance <= 0.05).
    default_bias = choose_precision_count(
        0.04,
        [0.09, 0.09],
        0.5,
        0.0,
        [384, 512],
        0.59616,
        bias_assurance=True,
    )
    assert default_bias["status"] == "ok"
    assert default_bias["n_star"] == 384

    cushioned_bias = choose_precision_count(
        0.04,
        [0.09, 0.09],
        0.5,
        0.0,
        [384, 512],
        0.59616,
        bias_assurance=True,
        halfwidth_limit=0.118,
        bias_limit=0.048,
    )
    assert cushioned_bias["status"] == "ok"
    assert cushioned_bias["n_star"] == 512


@pytest.mark.parametrize("bad_limit", [float("nan"), float("inf"), float("-inf"), 0.0, -0.05])
def test_choose_precision_count_and_plan_delta_reject_invalid_limits(bad_limit):
    with pytest.raises(ValueError):
        choose_precision_count(
            0.5, [0.42, 0.42], 0.5, 0.0, [256, 384], 0.59616, halfwidth_limit=bad_limit
        )
    with pytest.raises(ValueError):
        choose_precision_count(
            0.5, [0.42, 0.42], 0.5, 0.0, [256, 384], 0.59616, bias_limit=bad_limit
        )

    data = _make_calibration_data()
    candidate = Candidate(name="base", alpha=np.zeros(0), k=4, status="ok")
    with pytest.raises(ValueError):
        plan_delta(
            candidate,
            data,
            None,
            [0.04 * 1.48, 0.96 * 1.48],
            [0.04, 0.96],
            0.0,
            [128, 192],
            0.59616,
            halfwidth_limit=bad_limit,
        )
    with pytest.raises(ValueError):
        plan_delta(
            candidate,
            data,
            None,
            [0.04 * 1.48, 0.96 * 1.48],
            [0.04, 0.96],
            0.0,
            [128, 192],
            0.59616,
            bias_limit=bad_limit,
        )


def test_plan_delta_uses_0118_005_cushion_while_choose_precision_count_keeps_015_005():
    data = _make_calibration_data()
    candidate = Candidate(name="base", alpha=np.zeros(0), k=4, status="ok")

    # Halfwidth cushion boundary: 0.118 < 0.1239 <= 0.135 <= 0.15 at n=128
    base_masses = [0.04, 0.96]
    masses_hw = [0.04 * 1.36, 0.96 * 1.36]
    planned_hw = plan_delta(candidate, data, None, masses_hw, base_masses, 0.0, [128, 192], 0.59616)
    direct_hw = choose_precision_count(0.04, [0.36, 0.36], 0.5, 0.0, [128, 192], 0.59616)
    explicit_hw_0135 = plan_delta(
        candidate,
        data,
        None,
        masses_hw,
        base_masses,
        0.0,
        [128, 192],
        0.59616,
        halfwidth_limit=0.135,
        bias_limit=0.05,
    )
    explicit_hw = plan_delta(
        candidate,
        data,
        None,
        masses_hw,
        base_masses,
        0.0,
        [128, 192],
        0.59616,
        halfwidth_limit=0.15,
        bias_limit=0.05,
    )
    assert planned_hw["n_star"] == 192
    assert direct_hw["n_star"] == 128
    assert explicit_hw_0135["n_star"] == 128
    assert explicit_hw["n_star"] == 128

    # Bias boundary:
    # - chi=[0.09, 0.09] -> bias allowance ≈ 0.0483 in (0.048, 0.05] at n=384:
    #   plan_delta default (bias_limit=0.05) keeps 384 (matching choose_precision_count),
    #   while explicit bias_limit=0.048 tightens selection to 512.
    masses_bias = [0.04 * 1.09, 0.96 * 1.09]
    planned_bias_default = plan_delta(
        candidate,
        data,
        None,
        masses_bias,
        base_masses,
        0.0,
        [384, 512],
        0.59616,
        bias_assurance=True,
    )
    direct_bias = choose_precision_count(
        0.04, [0.09, 0.09], 0.5, 0.0, [384, 512], 0.59616, bias_assurance=True
    )
    tighter_bias_048 = plan_delta(
        candidate,
        data,
        None,
        masses_bias,
        base_masses,
        0.0,
        [384, 512],
        0.59616,
        bias_assurance=True,
        halfwidth_limit=0.118,
        bias_limit=0.048,
    )
    assert planned_bias_default["n_star"] == 384
    assert direct_bias["n_star"] == 384
    assert tighter_bias_048["n_star"] == 512


def test_acceptance_numeric_pass_retains_015_005_limits():
    # Values inside external 0.15 / 0.05 gates (but outside 0.118 halfwidth cushion) MUST pass.
    passing_cushioned = _make_receipt(
        1024,
        precision={
            "ss": {"mse": 0.00039, "bias": 0.049, "halfwidths": [0.148, 0.148, 0.148, 0.148]},
            "mv": {"mse": 0.00040, "bias": 0.049, "halfwidths": [0.148, 0.148, 0.148, 0.148]},
        },
    )
    assert acceptance.numeric_pass(passing_cushioned) == []

    exact_boundary = _make_receipt(
        1024,
        precision={
            "ss": {"mse": 0.0004, "bias": 0.05, "halfwidths": [0.15, 0.15, 0.15, 0.15]},
            "mv": {"mse": 0.0004, "bias": 0.05, "halfwidths": [0.15, 0.15, 0.15, 0.15]},
        },
    )
    assert acceptance.numeric_pass(exact_boundary) == []

    bad_hw = _make_receipt(
        1024,
        precision={
            "ss": {"mse": 0.0002, "bias": 0.03, "halfwidths": [0.14, 0.14, 0.14, 0.14]},
            "mv": {"mse": 0.0002, "bias": 0.03, "halfwidths": [0.148, 0.151, 0.148, 0.148]},
        },
    )
    assert acceptance.numeric_pass(bad_hw) == ["mv/halfwidths"]

    bad_bias = _make_receipt(
        1024,
        precision={
            "ss": {"mse": 0.0002, "bias": 0.051, "halfwidths": [0.14, 0.14, 0.14, 0.14]},
            "mv": {"mse": 0.0002, "bias": 0.049, "halfwidths": [0.14, 0.14, 0.14, 0.14]},
        },
    )
    assert acceptance.numeric_pass(bad_bias) == ["ss/bias"]


def test_review_round_passes_valid_synthetic_directory(tmp_path):
    _build_valid_formal_dir(tmp_path)
    result = acceptance.review_round(tmp_path)
    assert result["status"] == "stream_assertions_passed"
    assert result["main"] == {"complete": True, "pass": True, "reasons": []}
    assert len(result["cohorts"]) == 2
    for cohort in result["cohorts"]:
        assert cohort["complete"] == 64
        assert cohort["joint_pass"] == 64
        assert cohort["qualifies"] is True
        assert cohort["lower95"] > 0.9


@pytest.mark.parametrize("target_seed", [1024, 11024, 21087])
def test_review_round_freeze_id_mismatch_raises_value_error(tmp_path, target_seed):
    _build_valid_formal_dir(tmp_path, freeze_id="r4-freeze-contract")
    _write_json(
        tmp_path / "streams" / str(target_seed) / "receipt.json",
        _make_receipt(target_seed, freeze_id="r4-freeze-stale"),
    )
    with pytest.raises(ValueError, match="different frozen world"):
        acceptance.review_round(tmp_path)


def test_review_round_A_freeze_mismatch_and_unregistered_stream(tmp_path):
    _build_valid_formal_dir(tmp_path, freeze_id="r4-freeze-contract")
    _write_json(tmp_path / "A.json", {"pass": True, "freeze_id": "other-freeze"})
    assert acceptance.review_round(tmp_path) == {"status": "A_not_qualified"}

    _write_json(tmp_path / "A.json", {"pass": True, "freeze_id": "r4-freeze-contract"})
    _write_json(
        tmp_path / "streams" / "99999" / "receipt.json",
        _make_receipt(99999, freeze_id="r4-freeze-contract"),
    )
    with pytest.raises(ValueError, match="Duplicate or unregistered"):
        acceptance.review_round(tmp_path)


@pytest.mark.parametrize("cohort_idx,cohort_seeds", [(0, acceptance.COHORTS[0]), (1, acceptance.COHORTS[1])])
def test_review_round_cohort_threshold_56_fails_57_passes(tmp_path, cohort_idx, cohort_seeds):
    _build_valid_formal_dir(tmp_path)

    # 7 failing out of 64 -> 57/64 passes
    for seed in cohort_seeds[:7]:
        _write_json(
            tmp_path / "streams" / str(seed) / "receipt.json",
            _make_receipt(seed, upper_bounds={"risk": 0.85, "mse512": 0.85, "labels": 0.78}),
        )
    pass_res = acceptance.review_round(tmp_path)
    assert pass_res["cohorts"][cohort_idx]["complete"] == 64
    assert pass_res["cohorts"][cohort_idx]["joint_pass"] == 57
    assert pass_res["cohorts"][cohort_idx]["qualifies"] is True
    assert pass_res["status"] == "stream_assertions_passed"

    # 8th failing out of 64 -> 56/64 fails
    seed_8 = cohort_seeds[7]
    _write_json(
        tmp_path / "streams" / str(seed_8) / "receipt.json",
        _make_receipt(seed_8, upper_bounds={"risk": 0.85, "mse512": 0.85, "labels": 0.78}),
    )
    fail_res = acceptance.review_round(tmp_path)
    assert fail_res["cohorts"][cohort_idx]["complete"] == 64
    assert fail_res["cohorts"][cohort_idx]["joint_pass"] == 56
    assert fail_res["cohorts"][cohort_idx]["qualifies"] is False
    assert fail_res["status"] == "not_qualified"


@pytest.mark.parametrize(
    "incomplete_override",
    [
        {"groups": 19},
        {"groups": 21},
        {"production_batches": 159},
        {"production_batches": 161},
        {"completed_normally": False},
        {"completed_normally": None},
    ],
)
def test_review_round_incomplete_stream_marks_incomplete(tmp_path, incomplete_override):
    _build_valid_formal_dir(tmp_path)
    _write_json(
        tmp_path / "streams" / "1024" / "receipt.json",
        _make_receipt(1024, **incomplete_override),
    )
    res_main = acceptance.review_round(tmp_path)
    assert res_main["main"] == {"complete": False, "pass": False, "reasons": ["incomplete"]}
    assert res_main["status"] == "not_qualified"

    # Restore 1024 and break one cohort stream instead
    _write_json(tmp_path / "streams" / "1024" / "receipt.json", _make_receipt(1024))
    _write_json(
        tmp_path / "streams" / "11024" / "receipt.json",
        _make_receipt(11024, **incomplete_override),
    )
    res_cohort = acceptance.review_round(tmp_path)
    assert res_cohort["streams"][11024] == {"complete": False, "pass": False, "reasons": ["incomplete"]}
    assert res_cohort["cohorts"][0]["complete"] == 63
    assert res_cohort["cohorts"][0]["lower95"] is None
    assert res_cohort["cohorts"][0]["qualifies"] is False
    assert res_cohort["status"] == "not_qualified"


@pytest.mark.parametrize(
    "fits_override,should_pass",
    [
        ({"attempted": 100, "converged": 99}, True),
        ({"attempted": 100, "converged": 98}, False),
        ({"attempted": 0, "converged": 0}, False),
    ],
)
def test_review_round_solver_convergence_contract(tmp_path, fits_override, should_pass):
    _build_valid_formal_dir(tmp_path)
    _write_json(
        tmp_path / "streams" / "1024" / "receipt.json",
        _make_receipt(1024, fits=fits_override),
    )
    res = acceptance.review_round(tmp_path)
    assert res["main"]["complete"] is True
    assert res["main"]["pass"] is should_pass
    if should_pass:
        assert res["status"] == "stream_assertions_passed"
        assert res["main"]["reasons"] == []
    else:
        assert res["status"] == "not_qualified"
        assert "solver_convergence" in res["main"]["reasons"]


@pytest.mark.parametrize("field", ["matched_quota", "own_energy_grid"])
@pytest.mark.parametrize("bad_val", [0.0, 0.001, None])
def test_review_round_c4_signed_upper_non_negative_fails(tmp_path, field, bad_val):
    _build_valid_formal_dir(tmp_path)
    _write_json(
        tmp_path / "streams" / "1024" / "receipt.json",
        _make_receipt(1024, c4_signed_upper={field: bad_val}),
    )
    res = acceptance.review_round(tmp_path)
    assert res["main"]["complete"] is True
    assert res["main"]["pass"] is False
    assert f"C4/{field}" in res["main"]["reasons"]
    assert res["status"] == "not_qualified"


@pytest.mark.parametrize(
    "field,bad_val",
    [
        ("risk", 0.8),
        ("risk", 0.85),
        ("risk", None),
        ("mse512", 1.0),
        ("mse512", 1.05),
        ("mse512", None),
        ("labels", 1.0),
        ("labels", 1.05),
        ("labels", None),
    ],
)
def test_review_round_upper_bounds_failures(tmp_path, field, bad_val):
    _build_valid_formal_dir(tmp_path)
    _write_json(
        tmp_path / "streams" / "1024" / "receipt.json",
        _make_receipt(1024, upper_bounds={field: bad_val}),
    )
    res = acceptance.review_round(tmp_path)
    assert res["main"]["complete"] is True
    assert res["main"]["pass"] is False
    assert field in res["main"]["reasons"]
    assert res["status"] == "not_qualified"
