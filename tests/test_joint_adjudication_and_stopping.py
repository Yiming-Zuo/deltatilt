from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from deltatilt.examples import AnalyticSystem
from deltatilt.joint_adjudication import (
    CLAIM_ATTRIBUTION_SCALES,
    FROZEN_ERROR_ALLOCATION,
    FROZEN_THRESHOLDS,
    REFERENCE_CLAIMS,
    U_DIRECTION_UNDECIDED,
    U_REFERENCE_OR_PANEL_UNDECIDED,
    U_TAXONOMY,
    U_TOTAL_DFT_FRACTION_UNIDENTIFIABLE,
    U_VALIDATION_FALLBACK,
    nstar_precision_bounds,
    paired_mse512_contrast_bounds,
    paired_risk_contrast_bounds,
    per_group_reference_envelopes,
    project_joint_reference_claims,
    run_adaptive_reference_stopping,
    select_next_reference_extension,
    validate_u_category,
)
from deltatilt.physical_adapter import (
    FORMAL_BANK_PREFIXES,
    ContinuousMixtureSystem,
    LazyMoleculeReferenceSession,
    CalibratedTimingProfile,
    _estimate_candidate_constants,
    _kernel_outward_fast,
    _resolve_bank_prefixes,
    _draw_dft_durations,
    _draw_dft_durations_by_query_ids,
    branch_universal_min_regional_n,
    build_constant_bank_ledger,
    build_molecule_reference_looks,
    certify_prior_cost_certificate_from_stream,
    conditional_graham_cost_bounds,
    evaluate_cost_gate_with_prior_certificate,
    export_constant_effect_run_artifacts,
    freeze_prior_cost_certificate,
    prior_halfwidth_structural_upper,
    run_panel_group,
    timing_query_moments,
    verify_primary_formal_acceptance,
)
from deltatilt.panel import halfwidth_gate
from deltatilt.panel_workflow import _collect, _constant_effect_result, _risk_interval, evaluate_panel
from deltatilt.physical.calibration import Candidate, SearchGrid, _logsumexp1d
from deltatilt.physical.statistics import Interval, _iv_float, bounded_mean_interval, empirical_bernstein_interval
from deltatilt.queries import QueryRunner
from deltatilt.reference_workflow import (
    _control_interval,
    _paired_residual_range,
    _range_identity_issues,
    _read_ranges,
    _states,
    run_reference,
)
from deltatilt.runtime import CostLedger, RunError
from deltatilt.sampling import BoxSplineFlow, FlowConfig, FrozenBase


@pytest.fixture(autouse=True)
def _single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)



def test_ideal_perfect_control_balanced_two_region_bm_regression():
    n = 2048
    M = 2**18
    allocation = (1.0 / 360.0) / (4 * 3 * 61888)
    g_n = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    h_M = np.r_[g_n, np.zeros((M - n) // 2), np.ones((M - n) // 2)]

    raw_ci = _control_interval(g_n, g_n, h_M, h_M, 1.0, (0.0, 1.0), (0.0, 1.0), allocation)
    assert raw_ci.status == "ok"
    p_lo = raw_ci.low / (raw_ci.low + raw_ci.high)
    p_hi = raw_ci.high / (raw_ci.high + raw_ci.low)
    hw_raw = 0.5 * (p_hi - p_lo)
    assert abs(hw_raw - 0.02856139) < 1e-4

    c = 1.0 - n / M
    paired_ci = _control_interval(
        g_n, g_n, h_M, h_M, 1.0, (0.0, 1.0), (0.0, 1.0), allocation,
        residual_range=(0.0, 1.0 - c),
    )
    assert paired_ci.status == "ok"
    pp_lo = paired_ci.low / (paired_ci.low + paired_ci.high)
    pp_hi = paired_ci.high / (paired_ci.high + paired_ci.low)
    hw_paired = 0.5 * (pp_hi - pp_lo)
    assert hw_paired < 0.008
    assert paired_ci.low <= 0.5 <= paired_ci.high


def test_old_32state_stress_bm_regression_matches_documented_values():
    reg_path = Path("/Users/yiming/projects/paper/paper_8/outputs/formal-staging-20261208/adjudication/reachability_regression.json")
    assert reg_path.exists()
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    reg_a = data["regression_a_old_32state_stress_bm"]
    assert reg_a["max_abs_diff_vs_frozen_table_5dp"] == 0.0
    assert reg_a["max_abs_diff_vs_stress_point_estimates"] < 1e-11
    for mol, (exp_512, exp_2048) in {
        "F1": (0.22795, 0.08267),
        "F2": (0.22634, 0.09086),
        "F3": (0.21766, 0.08331),
        "F4": (0.21925, 0.08247),
    }.items():
        hw512 = reg_a["molecules"][mol]["looks"]["512"]["raw_independent_bm_p_halfwidth"]
        hw2048 = reg_a["molecules"][mol]["looks"]["2048"]["raw_independent_bm_p_halfwidth"]
        assert abs(hw512 - exp_512) < 1e-5
        assert abs(hw2048 - exp_2048) < 1e-5
        assert reg_a["molecules"][mol]["looks"]["2048"]["paired_reduction_factor"] > 3.0

    reg_b = data["regression_b_ideal_perfect_control_benchmark"]
    assert abs(reg_b["raw_independent_outer_bounding"]["population_halfwidth"] - 0.02856139) < 1e-6
    assert reg_b["not_an_impossibility_proof_counterexamples"]["perfect_control_paired_residual_range_M_4194304"]["below_005"] is True


def test_certified_large_n_bm_contains_truth_and_is_outward():
    rng = np.random.default_rng(2026)
    x = rng.uniform(0.0, 1.0, size=16384)
    ci = bounded_mean_interval(x, 0.0, 1.0, 1e-6)
    assert ci.status == "ok"
    assert ci.low < float(x.mean()) < ci.high
    assert ci.low < 0.5 < ci.high



def _ref_fixture(tmp_path):
    system = AnalyticSystem()
    d = system.domain
    flow = BoxSplineFlow(d.lower, d.upper, d.periodic, FlowConfig(layers=2, hidden=8, bins=4))
    base = FrozenBase(flow, d)
    ledger = CostLedger(tmp_path / "events.sqlite")
    queries = QueryRunner(d, system.source_adapters, system.dft, system.source_adapters[3],
                          tmp_path / "queries", ledger, rt=system.rt)
    queries.target_identity = {"purpose": "controlled_engineering_fixture", "rt_kcal_mol": system.rt,
                               "target_coefficients": system.target_coefficients.tolist()}
    queries.dft_values(d.reference_y[None], role="calibration", establish_anchor=True)
    queries.control_values(d.reference_y[None], role="control_anchor_test")
    candidate = Candidate("base", np.empty(0), k=4)
    state = {"id": "g0/ss", "candidate": candidate, "features_fn": lambda y: np.empty((len(y), 0)),
             "constant": {"estimates": [0.5, 0.5], "intervals": [{"low": 0.5, "high": 0.5}, {"low": 0.5, "high": 0.5}]}}
    settings = {"reference_dft": 16, "reference_cheap": 64, "reference_pilot": 8,
                "reference_constant_points": 64, "reference_chunk_size": 16,
                "reference_laplace_node_count": 4, "reference_laplace_min": 1e-3,
                "reference_laplace_max": 30, "production": 16, "reference_ranges": None}
    return system, base, ledger, queries, state, settings


def test_paired_residual_certificate_tightens_bounds_and_enforces_provenance(tmp_path):
    system, base, ledger, queries, state, settings = _ref_fixture(tmp_path)
    cert = system.certificates()
    diff_coeff = np.abs(system.target_coefficients - system.source_coefficients[3]).sum()
    anchor_shift = (queries.anchor["dft_kcal_mol"] - queries.anchor["control_kcal_mol"]) / queries.rt
    eta_lo = float(np.nextafter(-diff_coeff + anchor_shift, -math.inf))
    eta_hi = float(np.nextafter(diff_coeff + anchor_shift, math.inf))

    fmax = np.exp(cert["log_f_bounds"]["global"][1] + queries.anchor["dft_kcal_mol"] / queries.rt)
    hmax = np.exp(cert["log_jacobian_bounds"][1] + np.abs(system.source_coefficients[3]).sum()
                  + queries.anchor["control_kcal_mol"] / queries.rt)
    scale = np.nextafter(200.0 / 3.0, np.inf)
    gu = scale * np.exp(base.log_volume) * fmax
    hu = scale * np.exp(base.log_volume) * hmax
    labels = ["I/0", "I/1", "K/g0/ss/0", "K/g0/ss/1"]

    base_ranges = {
        "certificate_id": "analytic-base",
        "provenance": "analytic bounds on AnalyticSystem",
        "domain": system.domain.record,
        "flow_artifact": base.flow.artifact_identity(),
        "target_identity": queries.target_identity,
        "reference_mixture": {"base": 0.75, "adopted": 0.25},
        "coverage_error": 0.0,
        "energy_anchor_kcal_mol": queries.anchor["dft_kcal_mol"],
        "control_energy_anchor_kcal_mol": queries.anchor["control_kcal_mol"],
        "labels": labels,
        "g": [[0, gu], [0, gu], [0, (4 / 3) * gu * gu], [0, (4 / 3) * gu * gu]],
        "h": [[0, hu], [0, hu], [0, (4 / 3) * hu * hu], [0, (4 / 3) * hu * hu]],
    }
    paired_ranges = dict(base_ranges, certificate_id="analytic-paired",
                         paired_log_ratio_bounds=[[eta_lo, eta_hi], [eta_lo, eta_hi]])

    bad_mix = dict(paired_ranges, reference_mixture={"base": 0.5, "adopted": 0.5})
    assert "reference_range_identity_mismatch:reference_mixture" in _range_identity_issues(bad_mix, base, queries, labels)
    bad_cov = dict(paired_ranges, coverage_error=1e-4)
    assert "unallocated_reference_range_coverage_error" in _range_identity_issues(bad_cov, base, queries, labels)
    bad_prb = dict(base_ranges, paired_residual_bounds=[[-1, 1]] * 4, labels=["I/0", "I/1"])
    assert "reference_range_identity_mismatch:labels" in _range_identity_issues(bad_prb, base, queries, labels)

    abs_ranges = {
        "certificate_id": "abs-paired",
        "provenance": "analytic absolute bounds",
        "absolute_energy_zero": True,
        "log_v_bounds": [[-4.0, 2.0], [-4.0, 2.0]],
        "control_log_v_bounds": [[-4.0, 2.0], [-4.0, 2.0]],
        "paired_log_ratio_bounds": [[-diff_coeff, diff_coeff], [-diff_coeff, diff_coeff]],
        "reference_mixture": {"base": 0.75, "adopted": 0.25},
    }
    translated = _read_ranges({"reference_ranges": abs_ranges}, _states([state]), queries, use_control=True)
    for row in translated["paired_log_ratio_bounds"]:
        assert row[0] <= -diff_coeff + anchor_shift <= diff_coeff + anchor_shift <= row[1]

    s_raw = dict(settings, reference_ranges=base_ranges)
    s_paired = dict(settings, reference_ranges=paired_ranges)
    res_raw = run_reference(base, [state], queries, tmp_path / "raw", s_raw, 815, base_mass=state["constant"])
    res_paired = run_reference(base, [state], queries, tmp_path / "paired", s_paired, 815, base_mass=state["constant"])

    assert res_raw["paired_residual_certificate_active"] is False
    assert res_paired["paired_residual_certificate_active"] is True
    truth = system.reference()
    factor = math.exp(queries.anchor["dft_kcal_mol"] / queries.rt)
    for j, key in enumerate(("I_C", "I_O")):
        raw_iv = res_raw["integral_intervals"][j]
        pair_iv = res_paired["integral_intervals"][j]
        assert pair_iv["low"] < truth[key] * factor < pair_iv["high"]
        assert (pair_iv["high"] - pair_iv["low"]) <= (raw_iv["high"] - raw_iv["low"]) + 1e-12

    with pytest.raises(RunError, match="不相交"):
        _control_interval(
            np.array([0.5, 0.5]), np.array([0.5, 0.5]),
            np.array([0.5, 0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5, 0.5]),
            1.0, (0.0, 1.0), (0.0, 1.0), 0.01,
            residual_range=(5.0, 6.0),
        )
    ledger.close()



def test_paired_mse512_exact_affine_p_squared_cancellation():
    rng = np.random.default_rng(77)
    ss = 0.50 + rng.normal(0.0, 0.020, size=20)
    delta_arm = 0.50 + rng.normal(0.0, 0.010, size=20)
    ss = ss - ss.mean() + 0.50
    delta_arm = delta_arm - delta_arm.mean() + 0.50
    expected_diff = float(np.mean((delta_arm - 0.50) ** 2) - np.mean((ss - 0.50) ** 2))
    assert expected_diff < 0.0

    res = paired_mse512_contrast_bounds(ss, delta_arm, (0.20, 0.80), ratio=1.0)
    assert res["affine_p_squared_cancelled"] is True
    assert res["contrast_interval"][1] < 0.0
    assert abs(res["contrast_interval"][1] - res["contrast_interval"][0]) < 1e-12
    assert abs(res["contrast_interval"][0] - expected_diff) < 1e-12
    assert res["denominator_interval"][0] > 0.0

    from fractions import Fraction
    delta_shifted = delta_arm + 0.004
    res2 = paired_mse512_contrast_bounds(ss, delta_shifted, (0.45, 0.55), ratio=1.0)
    def _exact_diff(p_val):
        pf = Fraction.from_float(p_val)
        return (sum((Fraction.from_float(float(x)) - pf) ** 2 for x in delta_shifted)
                - sum((Fraction.from_float(float(x)) - pf) ** 2 for x in ss)) / len(ss)
    v_lo_f, v_hi_f = _exact_diff(0.45), _exact_diff(0.55)
    assert Fraction.from_float(res2["contrast_interval"][0]) <= min(v_lo_f, v_hi_f)
    assert max(v_lo_f, v_hi_f) <= Fraction.from_float(res2["contrast_interval"][1])
    assert abs((res2["contrast_interval"][1] - res2["contrast_interval"][0]) - 2.0 * 0.004 * 0.10) < 1e-12


def test_paired_risk_contrast_exploits_shared_I_and_fallback_identity():
    labels = ["I/0", "I/1", "K/g0/ss/0", "K/g0/ss/1", "K/g0/delta/0", "K/g0/delta/1",
              "K/g1/ss/0", "K/g1/ss/1", "K/g1/delta/0", "K/g1/delta/1"]
    estimates = [1.0, 1.0, 2.0, 2.0, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0]
    intervals = [
        {"low": 0.88, "high": 1.12, "status": "ok"},
        {"low": 0.88, "high": 1.12, "status": "ok"},
        {"low": 1.98, "high": 2.02, "status": "ok"},
        {"low": 1.98, "high": 2.02, "status": "ok"},
        {"low": 1.48, "high": 1.52, "status": "ok"},
        {"low": 1.48, "high": 1.52, "status": "ok"},
        {"low": 1.98, "high": 2.02, "status": "ok"},
        {"low": 1.98, "high": 2.02, "status": "ok"},
        {"low": 1.98, "high": 2.02, "status": "ok"},
        {"low": 1.98, "high": 2.02, "status": "ok"},
    ]
    ref = {"labels": labels, "integral_estimates": estimates, "integral_intervals": intervals}

    naive_ss = _risk_interval(ref, "g0/ss", 4)
    naive_delta = _risk_interval(ref, "g0/delta", 4)
    assert naive_delta[1] - 0.8 * naive_ss[0] > 0.0

    joint_g0 = paired_risk_contrast_bounds(
        ref, [{"group": 0, "k_ss": 4, "k_delta": 4, "same_state": False}], ratio_threshold=0.8
    )
    assert joint_g0["status"] == "ok"
    assert joint_g0["contrast_interval"][1] < 0.0
    assert joint_g0["ss_interval"][0] > 0.0

    joint_g1_same = paired_risk_contrast_bounds(
        ref, [{"group": 1, "k_ss": 4, "k_delta": 4, "same_state": True}], ratio_threshold=0.8
    )
    joint_g1_diff = paired_risk_contrast_bounds(
        ref, [{"group": 1, "k_ss": 4, "k_delta": 4, "same_state": False}], ratio_threshold=0.8
    )
    assert joint_g1_same["contrast_interval"][0] > 0.0
    assert (joint_g1_same["contrast_interval"][1] - joint_g1_same["contrast_interval"][0]) < (
        joint_g1_diff["contrast_interval"][1] - joint_g1_diff["contrast_interval"][0]
    )

    ic_grid = np.linspace(0.88, 1.12, 15)
    io_grid = np.linspace(0.88, 1.12, 15)
    for ic in ic_grid:
        for io in io_grid:
            v_ss_lo = (io**2 * (1.98 - ic**2) / 0.5 + ic**2 * (1.98 - io**2) / 0.5) / (ic + io) ** 4
            v_delta_hi = (io**2 * (1.52 - ic**2) / 0.5 + ic**2 * (1.52 - io**2) / 0.5) / (ic + io) ** 4
            assert v_delta_hi - 0.8 * v_ss_lo <= joint_g0["contrast_interval"][1] + 1e-12

    bad_ref = deepcopy(ref)
    bad_ref["integral_intervals"][2] = {"low": 0.2, "high": 0.5, "status": "ok"}
    bad_out = paired_risk_contrast_bounds(bad_ref, [{"group": 0, "k_ss": 4, "k_delta": 4, "same_state": False}])
    assert bad_out["status"] == "incompatible"


def test_nstar_precision_bounds_and_u_taxonomy():
    p_arr = np.full(20, 0.502)
    f_arr = np.full(20, -0.59616 * math.log(0.502 / 0.498))
    nb = nstar_precision_bounds(p_arr, f_arr, (0.495, 0.505), (-0.012, 0.012))
    assert nb["population_mse_interval"][0] == 0.0
    assert nb["population_mse_interval"][1] >= (0.502 - 0.495) ** 2
    assert nb["abs_free_energy_bias_interval"][0] == 0.0
    assert nb["abs_free_energy_bias_interval"][1] >= abs(f_arr[0] - 0.012)

    assert set(U_TAXONOMY) == {
        U_DIRECTION_UNDECIDED,
        U_TOTAL_DFT_FRACTION_UNIDENTIFIABLE,
        U_VALIDATION_FALLBACK,
        U_REFERENCE_OR_PANEL_UNDECIDED,
    }
    for cat in U_TAXONOMY:
        assert validate_u_category(cat) == cat
    assert validate_u_category(None) is None
    with pytest.raises(ValueError):
        validate_u_category("unknown_u_category")



def _synthetic_panel(
    *,
    p_true: dict[str, float] | None = None,
    ss_p512_sd: float = 0.018,
    delta_p512_sd: float = 0.014,
    ss_pstar_sd: float = 0.008,
    delta_pstar_sd: float = 0.007,
    ss_bias_p: float = 0.001,
    delta_bias_p: float = 0.001,
    ss_mismatch: float = 0.30,
    delta_mismatch: float = 0.16,
    fallback_groups: tuple[tuple[str, int], ...] = (("F1", 4), ("F3", 4)),
    halfwidth_val: float = 0.045,
):
    rt = 0.59616
    molecules = ("F1", "F2", "F3", "F4")
    p_true = p_true or {"F1": 0.40, "F2": 0.47, "F3": 0.55, "F4": 0.60}
    config = {
        "mode": "paper",
        "rt_kcal_mol": rt,
        "molecules": [{"id": m} for m in molecules],
        "physical": {
            "groups": 5,
            "production_batches": 4,
            "production": 512,
            "n_star_menu": [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096],
            "bank_prefixes": [2**i for i in range(18, 23)],
            "reference_dft": 512,
            "reference_dft_prefixes": [512, 1024, 1536, 2048],
        },
    }
    base_results = {}
    for m_idx, m in enumerate(molecules):
        p0 = p_true[m]
        groups_list = []
        costs = []
        for g in range(5):
            is_fb = (m, g) in fallback_groups
            cands = {
                "base": {"name": "base", "k": 4, "n_star": 2048, "status": "ok"},
                "ss": {"name": "ss", "k": 4, "n_star": 1536 if g % 2 == 0 else 2048, "status": "ok"},
                "delta": {"name": "delta", "k": 4, "n_star": 1024 if g % 2 == 0 else 1536, "status": "ok"},
            }
            decision = {
                "baseline": "ss",
                "delta": "ss" if is_fb else "delta",
                "constant_point_gate": True,
                "fallback": is_fb,
                "u_category": U_VALIDATION_FALLBACK if is_fb else None,
            }
            prod = []
            for b in range(4):
                sign = 1.0 if (g + b) % 2 == 0 else -1.0
                methods_dict = {}
                for method in ("ss", "delta"):
                    chosen = decision["baseline" if method == "ss" else "delta"]
                    sd512 = ss_p512_sd if chosen == "ss" else delta_p512_sd
                    sdstar = ss_pstar_sd if chosen == "ss" else delta_pstar_sd
                    bp = ss_bias_p if chosen == "ss" else delta_bias_p
                    p512 = float(np.clip(p0 + bp + sign * sd512, 0.01, 0.99))
                    pstar = float(np.clip(p0 + bp + sign * sdstar, 0.01, 0.99))
                    f512 = -rt * math.log(p512 / (1.0 - p512))
                    fstar = -rt * math.log(pstar / (1.0 - pstar))
                    n_s = cands[chosen]["n_star"]
                    methods_dict[method] = {
                        "candidate": chosen,
                        "quota_k": 4,
                        "n_star": n_s,
                        "endpoints": {
                            "equal_budget": {
                                "status": "complete", "n": 512,
                                "estimate": {"population": p512, "free_energy": f512},
                                "interval": {"status": "ok", "half_width": halfwidth_val},
                            },
                            "equal_precision": {
                                "status": "complete", "n": n_s,
                                "estimate": {"population": pstar, "free_energy": fstar},
                                "interval": {"status": "ok", "half_width": halfwidth_val},
                            },
                        },
                    }
                    h_ep = 90.0 if chosen == "ss" else 82.0
                    costs.append({
                        "molecule": m, "group": g, "batch": b, "method": method,
                        "endpoint": "equal_budget", "status": "reconstructed", "cold_start_seconds": 85.0 * 3600.0,
                    })
                    costs.append({
                        "molecule": m, "group": g, "batch": b, "method": method,
                        "endpoint": "equal_precision", "status": "reconstructed", "cold_start_seconds": h_ep * 3600.0,
                    })
                prod.append({"status": "complete", "group": g, "batch": b, "methods": methods_dict})
            groups_list.append({
                "group": g, "candidates": cands, "decision": decision, "production": prod,
                "calibration_constants": {"point_gate": True}, "production_constants": {"point_gate": True},
            })
        base_results[m] = {
            "molecule": m, "groups": groups_list, "deployment_costs": {"deployments": costs},
            "reference": {},
        }
    return base_results, config, p_true, ss_mismatch, delta_mismatch


def _make_ref(
    mol: str,
    n_dft: int,
    p0: float,
    i_rel_hw: float,
    k_rel_hw: float,
    ss_mismatch: float,
    delta_mismatch: float,
    fallback_groups: set[int],
    *,
    rt: float = 0.59616,
    issues: list[str] | None = None,
    main_control_failure: dict | None = None,
) -> dict:
    ic, io = p0, 1.0 - p0
    labels = ["I/0", "I/1"]
    est = [ic, io]
    ivs = [
        {"low": ic * (1.0 - i_rel_hw), "high": ic * (1.0 + i_rel_hw), "status": "ok"},
        {"low": io * (1.0 - i_rel_hw), "high": io * (1.0 + i_rel_hw), "status": "ok"},
    ]
    for g in range(5):
        for method in ("ss", "delta"):
            mm = ss_mismatch if (method == "ss" or g in fallback_groups) else delta_mismatch
            kc = ic * ic * (1.0 + mm)
            ko = io * io * (1.0 + mm)
            labels.extend([f"K/g{g}/{method}/0", f"K/g{g}/{method}/1"])
            est.extend([kc, ko])
            ivs.extend([
                {"low": max(1e-9, kc * (1.0 - k_rel_hw)), "high": kc * (1.0 + k_rel_hw), "status": "ok"},
                {"low": max(1e-9, ko * (1.0 - k_rel_hw)), "high": ko * (1.0 + k_rel_hw), "status": "ok"},
            ])
    return {
        "status": "ok" if not issues and main_control_failure is None else "unresolved",
        "issues": list(issues or []),
        "main_control_failure": main_control_failure,
        "n_dft": int(n_dft),
        "population": p0,
        "free_energy": -rt * math.log(ic / io),
        "labels": labels,
        "integral_estimates": est,
        "integral_intervals": ivs,
        "precision": {"status": "ok"},
        "input_identity": {
            "domain": {"mol": mol}, "flow_artifact": {"sha": "sim"}, "target_identity": {"rt": rt},
        },
    }


def test_stopping_controller_pass_gradient_and_exact_molecule_id_acceptance():
    base_results, config, p_true, ss_mm, delta_mm = _synthetic_panel(
        ss_pstar_sd=0.011, delta_pstar_sd=0.010, ss_bias_p=0.002, delta_bias_p=0.002,
    )
    rel_hw_table = {
        "F1": {512: 0.015, 1024: 0.0110, 1536: 0.0090, 2048: 0.0075},
        "F2": {512: 0.017, 1024: 0.0120, 1536: 0.0100, 2048: 0.0085},
        "F3": {512: 0.092, 1024: 0.0720, 1536: 0.0250, 2048: 0.0180},
        "F4": {512: 0.115, 1024: 0.0880, 1536: 0.0680, 2048: 0.0160},
    }
    fb_map = {"F1": {4}, "F2": set(), "F3": {4}, "F4": set()}

    def loader(m, n_dft):
        hw = rel_hw_table[m][int(n_dft)]
        return _make_ref(m, n_dft, p_true[m], i_rel_hw=hw, k_rel_hw=hw * 0.4,
                         ss_mismatch=ss_mm, delta_mismatch=delta_mm, fallback_groups=fb_map[m])

    for m in ("F1", "F2", "F3", "F4"):
        base_results[m]["reference"] = loader(m, 512)
    _, records, group_index, _, _, failures = _collect(base_results, config)
    assert not failures

    hw_gates = {m: {a: {"status": "pass", "upper_kcal_mol": 0.06} for a in ("ss", "delta")} for m in ("F1", "F2", "F3", "F4")}
    cost_gate = {"status": "pass", "upper_ratio": 0.96, "precision_confirmed": True}

    out = run_adaptive_reference_stopping(
        base_results, records, group_index, config, loader,
        halfwidth_gates=hw_gates, cost_gate=cost_gate,
    )
    assert out["decision_status"] == "pass"
    assert out["stop_reason"] == "all_reference_claims_decided_pass"
    assert out["final_n_dft"] == {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048}

    step0_results = {m: dict(base_results[m], reference=loader(m, 512)) for m in ("F1", "F2", "F3", "F4")}
    proj0 = project_joint_reference_claims(
        step0_results, records, group_index, config,
        halfwidth_gates=hw_gates, cost_gate=cost_gate, compute_ratio_intervals=False,
    )
    for m in ("F1", "F2", "F3", "F4"):
        collapsed = deepcopy(step0_results)
        collapsed[m]["reference"] = _make_ref(
            m, 512, p_true[m], i_rel_hw=0.0, k_rel_hw=0.0,
            ss_mismatch=ss_mm, delta_mismatch=delta_mm, fallback_groups=fb_map[m],
        )
        proj_c = project_joint_reference_claims(
            collapsed, records, group_index, config,
            halfwidth_gates=hw_gates, cost_gate=cost_gate, compute_ratio_intervals=False,
        )
        for c in REFERENCE_CLAIMS:
            exact_reduction = proj0["claims"][c]["width"] - proj_c["claims"][c]["width"]
            reported_dw = proj0["claims"][c]["per_molecule_width_attribution"][m]
            assert abs(exact_reduction - reported_dw) < 1e-10

    formal_pass_record = {
        "status": "pass",
        "precision_confirmed": True,
        "gates": {"equal_precision_cost": {"status": "pass", "upper_ratio": 0.96}},
        "realized_panel_formal_gates": {
            "status": "pass",
            "precision_confirmed": True,
            "equal_precision_cost": {"status": "pass", "upper_ratio": 0.96},
        },
        "point_summary": {"ratios": {"equal_precision_cost": 0.91}},
    }
    nstar_fixture = {
        m: {
            "ss": [1536, 2048, 1536, 2048, 1536],
            "delta": [1024, 1536, 1024, 1536, 1024],
        }
        for m in ("F1", "F2", "F3", "F4")
    }
    lazy_audit_ok = {
        "F1": {"main_dft_queries_evaluated": 512},
        "F2": {"main_dft_queries_evaluated": 512},
        "F3": {"main_dft_queries_evaluated": 1536},
        "F4": {"main_dft_queries_evaluated": 2048},
    }
    acc_exact = verify_primary_formal_acceptance(
        out,
        panel_evaluation=formal_pass_record,
        groups_fallback_count=2,
        n_star_by_molecule_method=nstar_fixture,
        lazy_dft_usage_audit=lazy_audit_ok,
    )
    assert acc_exact["primary_passed"] is True
    assert acc_exact["promotion_allowed"] is True
    assert acc_exact["missing_required_fields"] == []
    assert acc_exact["classification"] == "primary_pass"
    assert acc_exact["checks"]["exact_molecule_id_budget_gradient"] is True
    assert acc_exact["checks"]["deg_1536_undecided_to_2048_decided"] is True
    assert acc_exact["checks"]["lazy_main_dft_matches_stopped_n"] is True

    permuted = deepcopy(out)
    permuted["final_n_dft"] = {"F1": 512, "F2": 1536, "F3": 512, "F4": 2048}
    acc_perm = verify_primary_formal_acceptance(
        permuted,
        panel_evaluation=formal_pass_record,
        groups_fallback_count=2,
        n_star_by_molecule_method=nstar_fixture,
        lazy_dft_usage_audit={
            "F1": {"main_dft_queries_evaluated": 512},
            "F2": {"main_dft_queries_evaluated": 1536},
            "F3": {"main_dft_queries_evaluated": 512},
            "F4": {"main_dft_queries_evaluated": 2048},
        },
    )
    assert acc_perm["primary_passed"] is False
    assert acc_perm["promotion_allowed"] is False
    assert acc_perm["sensitivity_permuted_only"] is True
    assert acc_perm["classification"] == "sensitivity_permuted_only"
    assert acc_perm["checks"]["exact_molecule_id_budget_gradient"] is False


def test_stopping_controller_refuted_negative_stopping():
    base_results, config, p_true, ss_mm, delta_mm = _synthetic_panel(
        ss_p512_sd=0.010, delta_p512_sd=0.022,
        ss_pstar_sd=0.008, delta_pstar_sd=0.008,
        ss_mismatch=0.15, delta_mismatch=0.40,
        fallback_groups=(),
    )

    def loader(m, n_dft):
        return _make_ref(m, n_dft, p_true[m], i_rel_hw=0.008, k_rel_hw=0.004,
                         ss_mismatch=ss_mm, delta_mismatch=delta_mm, fallback_groups=set())

    for m in ("F1", "F2", "F3", "F4"):
        base_results[m]["reference"] = loader(m, 512)
    _, records, group_index, _, _, _ = _collect(base_results, config)

    out = run_adaptive_reference_stopping(base_results, records, group_index, config, loader)
    assert out["decision_status"] == "refuted"
    assert out["stop_reason"] == "all_reference_claims_decided_with_refutation"
    assert out["final_n_dft"] == {"F1": 512, "F2": 512, "F3": 512, "F4": 512}
    assert out["steps"] == 1
    assert out["final_projection"]["claims"]["risk_ratio"]["status"] == "refuted"
    assert out["final_projection"]["claims"]["mse512_ratio"]["status"] == "refuted"
    assert out["final_projection"]["thresholds"] == FROZEN_THRESHOLDS
    assert out["final_projection"]["error_allocation"] == FROZEN_ERROR_ALLOCATION


def test_stopping_controller_undecided_cap_and_fatal_error_guards():
    base_results, config, p_true, ss_mm, delta_mm = _synthetic_panel(ss_pstar_sd=0.015, delta_pstar_sd=0.015)

    def wide_loader(m, n_dft):
        return _make_ref(m, n_dft, p_true[m], i_rel_hw=0.12, k_rel_hw=0.05,
                         ss_mismatch=ss_mm, delta_mismatch=delta_mm, fallback_groups=set())

    for m in ("F1", "F2", "F3", "F4"):
        base_results[m]["reference"] = wide_loader(m, 512)
    _, records, group_index, _, _, _ = _collect(base_results, config)

    out_cap = run_adaptive_reference_stopping(base_results, records, group_index, config, wide_loader)
    assert out_cap["decision_status"] == "undecided"
    assert out_cap["stop_reason"] == "max_planned_looks_exhausted"
    assert out_cap["u_category"] == U_REFERENCE_OR_PANEL_UNDECIDED
    assert out_cap["final_n_dft"] == {"F1": 2048, "F2": 2048, "F3": 2048, "F4": 2048}

    def fatal_loader(m, n_dft):
        if m == "F4":
            return _make_ref(m, n_dft, p_true[m], 0.12, 0.05, ss_mm, delta_mm, set(),
                             main_control_failure={"reason": "xtb_crash"})
        if m == "F3":
            return _make_ref(m, n_dft, p_true[m], 0.12, 0.05, ss_mm, delta_mm, set(),
                             issues=["missing_reference_range_certificate"])
        return _make_ref(m, n_dft, p_true[m], 0.005, 0.002, ss_mm, delta_mm, set())

    out_fatal = run_adaptive_reference_stopping(base_results, records, group_index, config, fatal_loader)
    assert out_fatal["decision_status"] == "undecided"
    assert out_fatal["u_category"] == U_REFERENCE_OR_PANEL_UNDECIDED
    assert out_fatal["final_n_dft"]["F3"] == 512
    assert out_fatal["final_n_dft"]["F4"] == 512


def test_stopping_controller_deterministic_tie_breaking_F1_to_F4():
    config = {
        "molecules": [{"id": "F1"}, {"id": "F2"}, {"id": "F3"}, {"id": "F4"}],
        "physical": {"reference_dft": 512, "reference_dft_prefixes": [512, 1024, 1536, 2048]},
    }
    tied_proj = {
        "molecules": ["F1", "F2", "F3", "F4"],
        "molecule_reference_status": {m: "ok" for m in ("F1", "F2", "F3", "F4")},
        "claims": {
            "risk_ratio": {"status": "pass", "standardized_attribution": {m: 0.0 for m in ("F1", "F2", "F3", "F4")}},
            "mse512_ratio": {"status": "pass", "standardized_attribution": {m: 0.0 for m in ("F1", "F2", "F3", "F4")}},
            "population_mse_star_ss": {
                "status": "undecided",
                "standardized_attribution": {"F1": 0.25, "F2": 0.25, "F3": 0.25, "F4": 0.25},
            },
            "population_mse_star_delta": {"status": "pass", "standardized_attribution": {m: 0.0 for m in ("F1", "F2", "F3", "F4")}},
            "free_energy_bias_star_ss": {"status": "pass", "standardized_attribution": {m: 0.0 for m in ("F1", "F2", "F3", "F4")}},
            "free_energy_bias_star_delta": {"status": "pass", "standardized_attribution": {m: 0.0 for m in ("F1", "F2", "F3", "F4")}},
        },
    }

    def _res_with_n(n_map):
        return {m: {"reference": {"n_dft": n_map[m], "issues": [], "main_control_failure": None, "precision": {"status": "ok"}}}
                for m in ("F1", "F2", "F3", "F4")}

    d1 = select_next_reference_extension(_res_with_n({"F1": 512, "F2": 512, "F3": 512, "F4": 512}), tied_proj, config)
    assert d1["action"] == "extend" and d1["selected_molecule"] == "F1" and d1["next_n"] == 1024

    d2 = select_next_reference_extension(_res_with_n({"F1": 2048, "F2": 512, "F3": 512, "F4": 512}), tied_proj, config)
    assert d2["action"] == "extend" and d2["selected_molecule"] == "F2" and d2["next_n"] == 1024

    d3 = select_next_reference_extension(_res_with_n({"F1": 2048, "F2": 2048, "F3": 1024, "F4": 512}), tied_proj, config)
    assert d3["action"] == "extend" and d3["selected_molecule"] == "F3" and d3["next_n"] == 1536

    d4 = select_next_reference_extension(_res_with_n({"F1": 2048, "F2": 2048, "F3": 2048, "F4": 1536}), tied_proj, config)
    assert d4["action"] == "extend" and d4["selected_molecule"] == "F4" and d4["next_n"] == 2048

    d5 = select_next_reference_extension(_res_with_n({"F1": 2048, "F2": 2048, "F3": 2048, "F4": 2048}), tied_proj, config)
    assert d5["action"] == "stop" and d5["decision_status"] == "undecided"
    assert d5["stop_reason"] == "max_planned_looks_exhausted"


def test_evaluate_panel_exposes_joint_reference_projection_and_u_taxonomy():
    base_results, config, p_true, ss_mm, delta_mm = _synthetic_panel()
    for m in ("F1", "F2", "F3", "F4"):
        base_results[m]["reference"] = _make_ref(m, 512, p_true[m], 0.008, 0.004, ss_mm, delta_mm, set())
    evaluated = evaluate_panel(base_results, config)
    assert "joint_reference_projection" in evaluated
    assert evaluated["u_taxonomy"] == list(U_TAXONOMY)
    proj = evaluated["joint_reference_projection"]
    assert proj["claims"]["risk_ratio"]["status"] == "pass"
    assert proj["claims"]["mse512_ratio"]["status"] == "pass"
    assert proj["claims"]["mse512_ratio"]["affine_p_squared_cancelled"] is True
    assert proj["error_allocation"] == FROZEN_ERROR_ALLOCATION



def test_physical_adapter_runs_real_128rbf_c_v_production_and_4look_reference():
    system = ContinuousMixtureSystem("F1", dimension=6, region_c_energy_shift=-0.15, control_discrepancy_scale=0.05)
    fast_grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(1.0,), quota_numerators=(4,))

    grp_a = run_panel_group(
        system, 0,
        master_seed=1024,
        production_batches=2,
        calibration_n=64,
        validation_n=64,
        production_n=64,
        dictionary_points=256,
        opt_bank_points=256,
        constant_bank_size=1024,
        search_grid=fast_grid,
        n_star_menu=(64, 128, 256, 512),
    )
    grp_b = run_panel_group(
        system, 0,
        master_seed=1024,
        production_batches=2,
        calibration_n=64,
        validation_n=64,
        production_n=64,
        dictionary_points=256,
        opt_bank_points=256,
        constant_bank_size=1024,
        search_grid=fast_grid,
        n_star_menu=(64, 128, 256, 512),
    )
    assert grp_a["decision"]["baseline"] == grp_b["decision"]["baseline"]
    assert grp_a["decision"]["delta"] == grp_b["decision"]["delta"]
    assert len(grp_a["dictionary"]["center_y"]) == 128
    assert len(grp_a["candidates"]["ss"]["alpha"]) == 130
    assert len(grp_a["candidates"]["delta"]["alpha"]) == 132
    assert len(grp_a["production"]) == 2
    assert len(grp_a["per_batch_point_records"]) == 4
    assert all(r["provenance"] == "physical" for r in grp_a["per_batch_point_records"])
    assert all(c["status"] == "reconstructed" and c["cold_start_seconds"] > 70 * 3600 for c in grp_a["deployment_costs"])

    looks = build_molecule_reference_looks(
        system, [grp_a],
        master_seed=1024,
        prefixes=(64, 128, 192, 256),
        pilot_n=32,
        cheap_n=1024,
        use_paired_residual_cert=True,
        total_components=100,
    )
    assert list(looks.keys()) == [64, 128, 192, 256]
    assert looks[256]["paired_residual_certificate_active"] is True
    assert looks[256]["pilot_reused"] is False
    assert looks[256]["diagnostic_only"] is True
    assert looks[256]["provenance"] == "counterfactual_diagnostic"
    assert looks[256]["counts_as_primary_stopping_usage"] is False
    assert looks[256]["precision"]["population_interval"] is not None
    p64 = looks[64]["precision"]["population_interval"]
    p256 = looks[256]["precision"]["population_interval"]
    assert (p256["high"] - p256["low"]) < (p64["high"] - p64["low"])



def test_p8_004_reference_projection_cannot_override_formal_independent_group_gate(monkeypatch):
    monkeypatch.setattr(
        "deltatilt.panel_workflow._constant_effect_result",
        lambda record, result, config, molecule, method, endpoint: {
            "status": "pass", "endpoint": endpoint, "scope": "test_counterexample_only",
        },
    )
    base_results, config, p_true, ss_mm, delta_mm = _synthetic_panel(
        ss_p512_sd=0.018, delta_p512_sd=0.014,
        ss_pstar_sd=0.009, delta_pstar_sd=0.008,
        ss_bias_p=0.001, delta_bias_p=0.001,
        ss_mismatch=0.30, delta_mismatch=0.16,
        fallback_groups=(("F1", 4), ("F3", 4)),
        halfwidth_val=0.045,
    )
    molecules = ("F1", "F2", "F3", "F4")
    fb_map = {"F1": {4}, "F2": set(), "F3": {4}, "F4": set()}
    for m in molecules:
        ref = _make_ref(
            m, 512, p_true[m], i_rel_hw=1e-6, k_rel_hw=1e-6,
            ss_mismatch=ss_mm, delta_mismatch=delta_mm, fallback_groups=fb_map[m],
        )
        aux = {}
        for g in range(5):
            for method in ("ss", "delta"):
                chosen = base_results[m]["groups"][g]["decision"]["baseline" if method == "ss" else "delta"]
                n_s = base_results[m]["groups"][g]["candidates"][chosen]["n_star"]
                aux[f"g{g}/{method}"] = {
                    "512": {
                        "population_mse": {"low": 0.00032 if chosen == "ss" else 0.00019,
                                           "high": 0.00032 if chosen == "ss" else 0.00019, "status": "ok"},
                        "free_energy_bias": {"low": 0.005, "high": 0.005, "status": "ok"},
                        "status": "ok",
                    },
                    str(n_s): {
                        "population_mse": {"low": 0.00009 if chosen == "ss" else 0.00007,
                                           "high": 0.00009 if chosen == "ss" else 0.00007, "status": "ok"},
                        "free_energy_bias": {"low": 0.005, "high": 0.005, "status": "ok"},
                        "status": "ok",
                    },
                }
        ref["conditional_auxiliary_intervals"] = aux
        base_results[m]["reference"] = ref

    scope = {
        "certificate_id": "counterexample-wide-all-state",
        "provenance": "deliberate_wide_all_state_bounds_counterexample",
        "covers_all_reachable_states": True,
    }
    wide_certs = {
        "input_bindings": {m: deepcopy(base_results[m]["reference"]["input_identity"]) for m in molecules},
        "risk_bounds": {**scope, "base_risk_upper": 0.60, "candidate_risk_upper": 0.80, "validation_error_probability": 0.01},
        "functional_bounds": {
            **scope,
            "mse512_difference_lower": -0.02,
            "mse512_difference_upper": 0.02,
            "mse_star_upper": {"ss": 0.01, "delta": 0.01},
            "bias_signed_upper": {a: np.full((16, 4), 0.25).tolist() for a in ("ss", "delta")},
            "halfwidth_upper": {m: {"ss": 0.10, "delta": 0.10} for m in molecules},
        },
        "runtime": {
            **scope,
            "baseline_lower_hours": 80.0,
            "baseline_upper_hours": [95.0] * 4,
            "positive_difference_second_moment_hours2": [1.0] * 4,
            "includes_shared_setup": True,
            "same_hardware": True,
            "n_star_menu": config["physical"]["n_star_menu"],
            "bank_prefixes": config["physical"]["bank_prefixes"],
        },
    }

    evaluated = evaluate_panel(base_results, config, certificates=wide_certs)
    proj = evaluated["joint_reference_projection"]
    realized_formal = evaluated["realized_panel_formal_gates"]

    assert proj["scope"] == "reference_projection_and_stopping_only"
    assert proj["substitutes_for_formal_panel_adjudication"] is False
    assert proj["formal_panel_status"] == "requires_formal_panel_gates"
    assert proj["reference_projection_status"] == "reference_resolved_favorable"
    assert proj["claims"]["risk_ratio"]["status"] == "pass"
    assert proj["claims"]["mse512_ratio"]["status"] == "pass"

    assert evaluated["status"] == "undecided"
    assert evaluated["gates"]["risk_ratio"]["status"] == "undecided"
    assert evaluated["gates"]["mse512_ratio"]["status"] == "undecided"
    assert realized_formal["status"] == "undecided"
    assert realized_formal["risk_ratio"]["status"] == "undecided"
    assert realized_formal["mse512_ratio"]["status"] == "undecided"
    assert realized_formal["population_mse_star"]["ss"]["status"] == "undecided"

    no_cert_eval = evaluate_panel(base_results, config, certificates=None)
    assert no_cert_eval["status"] == "undecided"
    assert no_cert_eval["realized_panel_formal_gates"]["status"] == "undecided"
    assert no_cert_eval["realized_panel_formal_gates"]["mse512_ratio"]["status"] == "undecided"

    fake_stopping = {
        "final_n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048},
        "final_projection": proj,
        "trace": [],
    }
    acc = verify_primary_formal_acceptance(
        fake_stopping,
        panel_evaluation=evaluated,
        groups_fallback_count=2,
        n_star_by_molecule_method={m: {"ss": [1536, 2048, 1536, 2048, 1536], "delta": [1024, 1536, 1024, 1536, 1024]} for m in molecules},
    )
    assert acc["primary_passed"] is False
    assert acc["promotion_allowed"] is False
    assert "formal_panel_evaluation_pass" in acc["promotion_blocked_reasons"]


class _CountingEvaluatorSystem(ContinuousMixtureSystem):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dft_calls: list[int] = []
        self.total_dft_points: int = 0

    def evaluate_dft(self, y: np.ndarray, region: np.ndarray) -> np.ndarray:
        n_pts = int(len(y))
        self.dft_calls.append(n_pts)
        self.total_dft_points += n_pts
        return super().evaluate_dft(y, region)


def test_lazy_dft_counting_evaluator_exact_4608_and_resume_zero_duplicates():
    molecules = ("F1", "F2", "F3", "F4")
    fast_grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(1.0,), quota_numerators=(4,))
    pilot_n = 32
    cheap_n = 8192

    evaluators: dict[str, _CountingEvaluatorSystem] = {}
    sessions: dict[str, LazyMoleculeReferenceSession] = {}
    baseline_dft_after_init: dict[str, int] = {}

    for idx, mol in enumerate(molecules):
        evaluator = _CountingEvaluatorSystem(
            mol, dimension=4, region_c_energy_shift=-0.10 + 0.05 * idx,
            control_discrepancy_scale=0.04 + 0.02 * idx,
        )
        grp = run_panel_group(
            evaluator, 0,
            master_seed=1024, production_batches=1, calibration_n=32, validation_n=32,
            production_n=32, dictionary_points=128, opt_bank_points=128,
            constant_bank_size=512, search_grid=fast_grid, n_star_menu=(32, 64),
        )
        dft_before_session = evaluator.total_dft_points
        sess = LazyMoleculeReferenceSession(
            evaluator, [grp],
            master_seed=1024,
            prefixes=(512, 1024, 1536, 2048),
            pilot_n=pilot_n,
            cheap_n=cheap_n,
            use_paired_residual_cert=True,
            total_components=100,
        )
        assert evaluator.total_dft_points - dft_before_session == pilot_n
        assert sess.main_dft_queries_evaluated == 0
        assert len(sess.main_dft_query_keys) == 0
        assert len(sess.dft_call_ledger) == 0
        evaluators[mol] = evaluator
        sessions[mol] = sess
        baseline_dft_after_init[mol] = evaluator.total_dft_points

    base_results, config, p_true, ss_mm, delta_mm = _synthetic_panel(
        ss_pstar_sd=0.011, delta_pstar_sd=0.010, ss_bias_p=0.002, delta_bias_p=0.002,
    )
    rel_hw_table = {
        "F1": {512: 0.015, 1024: 0.0110, 1536: 0.0090, 2048: 0.0075},
        "F2": {512: 0.017, 1024: 0.0120, 1536: 0.0100, 2048: 0.0085},
        "F3": {512: 0.092, 1024: 0.0720, 1536: 0.0250, 2048: 0.0180},
        "F4": {512: 0.115, 1024: 0.0880, 1536: 0.0680, 2048: 0.0160},
    }
    fb_map = {"F1": {4}, "F2": set(), "F3": {4}, "F4": set()}
    for m in molecules:
        base_results[m]["reference"] = _make_ref(m, 512, p_true[m], 0.015, 0.006, ss_mm, delta_mm, fb_map[m])
    _, records, group_index, _, _, _ = _collect(base_results, config)

    observed_step_counts: list[tuple[str, int, int]] = []

    def lazy_counting_loader(m: str, n_dft: int) -> dict:
        real_look = sessions[m].evaluate_look(int(n_dft))
        main_calls_so_far = evaluators[m].total_dft_points - baseline_dft_after_init[m]
        assert real_look["lazy_dft_evaluation"] is True
        assert real_look["main_dft_queries_evaluated"] == int(n_dft)
        assert sessions[m].main_dft_queries_evaluated == int(n_dft)
        assert main_calls_so_far == int(n_dft)
        observed_step_counts.append((m, int(n_dft), main_calls_so_far))
        hw = rel_hw_table[m][int(n_dft)]
        return _make_ref(m, n_dft, p_true[m], i_rel_hw=hw, k_rel_hw=hw * 0.4,
                         ss_mismatch=ss_mm, delta_mismatch=delta_mm, fallback_groups=fb_map[m])

    hw_gates = {m: {a: {"status": "pass", "upper_kcal_mol": 0.06} for a in ("ss", "delta")} for m in molecules}
    cost_gate = {"status": "pass", "upper_ratio": 0.96, "precision_confirmed": True}
    out = run_adaptive_reference_stopping(
        base_results, records, group_index, config, lazy_counting_loader,
        halfwidth_gates=hw_gates, cost_gate=cost_gate,
    )
    assert out["final_n_dft"] == {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048}

    main_dft_per_mol = {m: evaluators[m].total_dft_points - baseline_dft_after_init[m] for m in molecules}
    assert main_dft_per_mol == {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048}
    assert sum(main_dft_per_mol.values()) == 4608
    assert [row["new_queries"] for row in sessions["F1"].dft_call_ledger] == [512]
    assert [row["new_queries"] for row in sessions["F2"].dft_call_ledger] == [512]
    assert [row["new_queries"] for row in sessions["F3"].dft_call_ledger] == [512, 512, 512]
    assert [row["new_queries"] for row in sessions["F4"].dft_call_ledger] == [512, 512, 512, 512]
    for m in molecules:
        assert len(set(sessions[m].main_dft_query_keys)) == main_dft_per_mol[m]
        assert set(sessions[m].main_dft_query_keys).isdisjoint(set(sessions[m].pilot_query_keys))

    before_resume = {m: evaluators[m].total_dft_points for m in molecules}
    _ = sessions["F1"].evaluate_look(512)
    _ = sessions["F3"].evaluate_look(1024)
    _ = sessions["F3"].evaluate_look(1536)
    _ = sessions["F4"].evaluate_look(2048)
    for m in molecules:
        assert evaluators[m].total_dft_points == before_resume[m]

    cf_f1 = sessions["F1"].counterfactual_all_looks_diagnostic()
    assert list(cf_f1.keys()) == [512, 1024, 1536, 2048]
    assert all(
        row["diagnostic_only"] is True
        and row["provenance"] == "counterfactual_diagnostic"
        and row["counts_as_primary_stopping_usage"] is False
        for row in cf_f1.values()
    )
    assert evaluators["F1"].total_dft_points - baseline_dft_after_init["F1"] == 2048


def test_p8_006_non_self_certifying_bounds_and_fail_closed_acceptance():
    molecules = ("F1", "F2", "F3", "F4")
    declared_atoms = (-4.0, -3.5, -3.0, -2.5)
    systems = {
        m: ContinuousMixtureSystem(
            m, dimension=4,
            timing=CalibratedTimingProfile(
                flow_build_hours=70.0,
                dft_mean_seconds=25.0,
                dft_min_seconds=10.0,
                dft_max_seconds=50.0,
                max_attempts=2,
                fixed_diff_atoms_hours=declared_atoms,
            ),
        )
        for m in molecules
    }

    prior_contract = freeze_prior_cost_certificate(
        systems, molecules, calibration_n=256, validation_n=512, n_star_menu=(512, 1024, 1536, 2048), batches=4,
    )
    assert prior_contract["frozen_prior_to_test"] is True
    for m in molecules:
        assert prior_contract["fixed_diff_atoms_hours"][m] == list(declared_atoms)

    valid_results = {}
    for m in molecules:
        ss_lo, ss_hi = prior_contract["ss_bounds_hours"][m]
        delta_lo, delta_hi = prior_contract["delta_bounds_hours"][m]
        ss_anchor = ss_hi - 0.5
        assert ss_lo <= ss_anchor <= ss_hi
        deps = []
        for g in range(5):
            for b, atom in enumerate(declared_atoms):
                delta_val = ss_anchor + atom
                assert delta_lo <= delta_val <= delta_hi
                deps.append({"group": g, "batch": b, "method": "ss", "endpoint": "equal_precision",
                             "status": "reconstructed", "cold_start_seconds": ss_anchor * 3600.0})
                deps.append({"group": g, "batch": b, "method": "delta", "endpoint": "equal_precision",
                             "status": "reconstructed", "cold_start_seconds": delta_val * 3600.0})
        valid_results[m] = {"deployment_costs": {"deployments": deps}}

    ok_gate = evaluate_cost_gate_with_prior_certificate(
        valid_results, prior_contract, molecules, precision_confirmed=True,
    )
    assert ok_gate["status"] == "pass"
    assert ok_gate["upper_ratio"] < 1.0

    unconf_gate = evaluate_cost_gate_with_prior_certificate(
        valid_results, prior_contract, molecules, precision_confirmed=False,
    )
    assert unconf_gate["status"] == "undecided"

    bad_results = deepcopy(valid_results)
    f4_hi = prior_contract["ss_bounds_hours"]["F4"][1]
    bad_results["F4"]["deployment_costs"]["deployments"][0]["cold_start_seconds"] = (f4_hi + 10.0) * 3600.0
    incompat_gate = evaluate_cost_gate_with_prior_certificate(
        bad_results, prior_contract, molecules, precision_confirmed=True,
    )
    assert incompat_gate["status"] == "incompatible"
    assert incompat_gate["reason"] == "observed_timing_violates_prior_contract_bounds"
    assert any(v["kind"] == "outside_individual_prior_bounds" for v in incompat_gate["violations"])

    atom_viol_results = deepcopy(valid_results)
    ss_mid_f2 = 0.5 * (prior_contract["ss_bounds_hours"]["F2"][0] + prior_contract["ss_bounds_hours"]["F2"][1])
    delta_pos_f2 = ss_mid_f2 + 0.5
    assert prior_contract["ss_bounds_hours"]["F2"][0] <= ss_mid_f2 <= prior_contract["ss_bounds_hours"]["F2"][1]
    assert prior_contract["delta_bounds_hours"]["F2"][0] <= delta_pos_f2 <= prior_contract["delta_bounds_hours"]["F2"][1]
    for row in atom_viol_results["F2"]["deployment_costs"]["deployments"]:
        if row["group"] == 0 and row["batch"] == 0:
            row["cold_start_seconds"] = (ss_mid_f2 if row["method"] == "ss" else delta_pos_f2) * 3600.0
    atom_incompat = evaluate_cost_gate_with_prior_certificate(
        atom_viol_results, prior_contract, molecules, precision_confirmed=True,
    )
    assert atom_incompat["status"] == "incompatible"
    assert atom_incompat["reason"] == "observed_timing_violates_prior_contract_bounds"
    assert len(atom_incompat["violations"]) == 1
    assert atom_incompat["violations"][0]["kind"] == "diff_outside_declared_atoms"
    assert abs(atom_incompat["violations"][0]["observed_diff_hours"] - 0.5) < 1e-9

    from types import SimpleNamespace
    tight_system = SimpleNamespace(
        rt=0.59616,
        log_v_bounds=np.array([[-0.05, 0.05], [-0.05, 0.05]], dtype=float),
    )
    tight_struct_max = prior_halfwidth_structural_upper(
        tight_system, l1_radius=0.02, log_constant_ratio_margin=0.004,
    )
    assert tight_struct_max < 0.19
    assert halfwidth_gate(np.full(5, 0.04), tight_struct_max)["status"] == "pass"
    wide_struct_max = prior_halfwidth_structural_upper(systems["F1"])
    assert halfwidth_gate(np.full(5, 0.04), wide_struct_max)["status"] == "undecided"
    out_of_range_hw = halfwidth_gate(np.array([0.04, 0.04, 0.04, 0.04, tight_struct_max + 0.5]), tight_struct_max)
    assert out_of_range_hw["status"] == "incompatible"

    stopping_ok = {
        "final_n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048},
        "final_projection": {
            "precision_confirmed_on_C_ref": True,
            "claims": {
                "risk_ratio": {"status": "pass", "ratio_point": 0.60, "ratio_interval": [0.55, 0.68]},
                "mse512_ratio": {"status": "pass", "ratio_point": 0.65, "ratio_interval": [0.58, 0.74]},
                "population_mse_star_ss": {"status": "pass"},
                "population_mse_star_delta": {"status": "pass"},
                "free_energy_bias_star_ss": {"status": "pass"},
                "free_energy_bias_star_delta": {"status": "pass"},
            },
            "equal_precision_cost": {"status": "pass", "upper_ratio": 0.96},
        },
        "trace": [
            {"n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 1536}, "reference_claims_status": "undecided",
             "decision": {"action": "extend", "selected_molecule": "F4", "next_n": 2048}},
            {"n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048}, "reference_claims_status": "pass",
             "decision": {"action": "stop"}},
        ],
    }
    formal_pass = {
        "status": "pass",
        "precision_confirmed": True,
        "gates": {"equal_precision_cost": {"status": "pass", "upper_ratio": 0.96}},
        "realized_panel_formal_gates": {
            "status": "pass",
            "precision_confirmed": True,
            "equal_precision_cost": {"status": "pass", "upper_ratio": 0.96},
        },
        "point_summary": {"ratios": {"equal_precision_cost": 0.91}},
    }
    nstar_ok = {
        m: {"ss": [1536, 2048, 1536, 2048, 1536], "delta": [1024, 1536, 1024, 1536, 1024]}
        for m in molecules
    }
    lazy_ok = {m: {"main_dft_queries_evaluated": n} for m, n in stopping_ok["final_n_dft"].items()}

    full_ok = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=formal_pass, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
    )
    assert full_ok["primary_passed"] is True
    assert full_ok["promotion_allowed"] is True
    assert full_ok["missing_required_fields"] == []

    miss_panel = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=None, point_summary={"ratios": {"equal_precision_cost": 0.91}},
        groups_fallback_count=2, n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
    )
    assert miss_panel["primary_passed"] is False
    assert "panel_evaluation" in miss_panel["missing_required_fields"]

    miss_fb = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=formal_pass, groups_fallback_count=None,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
    )
    assert miss_fb["primary_passed"] is False
    assert "groups_fallback_count" in miss_fb["missing_required_fields"]

    miss_nstar = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=formal_pass, groups_fallback_count=2,
        n_star_by_molecule_method=None, lazy_dft_usage_audit=lazy_ok,
    )
    assert miss_nstar["primary_passed"] is False
    assert "n_star_by_molecule_method" in miss_nstar["missing_required_fields"]

    miss_lazy = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=formal_pass, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=None,
    )
    assert miss_lazy["primary_passed"] is False
    assert "lazy_dft_usage_audit" in miss_lazy["missing_required_fields"]
    assert miss_lazy["checks"]["lazy_main_dft_matches_stopped_n"] is False

    no_realized_panel = deepcopy(formal_pass)
    del no_realized_panel["realized_panel_formal_gates"]
    miss_realized = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=no_realized_panel, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
    )
    assert miss_realized["primary_passed"] is False
    assert "realized_panel_formal_gates" in miss_realized["missing_required_fields"]
    assert miss_realized["checks"]["formal_panel_evaluation_pass"] is False

    bad_formal_cost_panel = deepcopy(formal_pass)
    bad_formal_cost_panel["gates"]["equal_precision_cost"]["upper_ratio"] = 0.99
    bad_formal_cost_panel["realized_panel_formal_gates"]["equal_precision_cost"]["upper_ratio"] = 0.99
    override_blocked = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=bad_formal_cost_panel, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
    )
    assert override_blocked["primary_passed"] is False
    assert override_blocked["checks"]["cost_upper_in_0p94_0p98"] is False
    assert "cost_upper_in_0p94_0p98" in override_blocked["promotion_blocked_reasons"]

    bad_lazy = deepcopy(lazy_ok)
    bad_lazy["F1"]["main_dft_queries_evaluated"] = 2048
    non_lazy_acc = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=formal_pass, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=bad_lazy,
    )
    assert non_lazy_acc["primary_passed"] is False
    assert "lazy_main_dft_matches_stopped_n" in non_lazy_acc["promotion_blocked_reasons"]



def test_category_a_bias_gate_exact_polytope_removes_4x_ellipsoid_slack():
    from deltatilt.panel import bias_gate

    intervals = np.broadcast_to(np.array([-0.017, 0.017], dtype=float), (4, 5, 2)).copy()
    res = bias_gate(intervals, np.full((16, 4), 0.06))
    assert res["vertex_containment_verified"] is True
    assert res["status"] == "pass"
    assert res["upper_mean_absolute_bias"] <= 0.05
    assert res["ellipsoid_upper_diagnostic"] > 0.10
    assert res["ellipsoid_upper_diagnostic"] / res["upper_mean_absolute_bias"] > 3.9

    bad_intervals = np.full((4, 5, 2), 0.055)
    bad_res = bias_gate(bad_intervals, np.full((16, 4), 0.07))
    assert bad_res["status"] == "undecided"
    assert bad_res["upper_mean_absolute_bias"] >= 0.055


def test_category_a_prior_halfwidth_finite_n_theorem_adversarial_and_incompatible():
    from types import SimpleNamespace
    from deltatilt.physical.estimation import deployment_interval

    system = SimpleNamespace(
        rt=0.59616,
        log_v_bounds=np.array([[-0.4, 0.4], [-0.4, 0.4]], dtype=float),
    )
    n_r_min = 256
    log_const_margin = 0.004
    bound_n256 = prior_halfwidth_structural_upper(
        system, l1_radius=0.10, log_constant_ratio_margin=log_const_margin, min_regional_n=n_r_min,
    )
    bound_n1 = prior_halfwidth_structural_upper(
        system, l1_radius=0.10, log_constant_ratio_margin=log_const_margin, min_regional_n=None,
    )
    assert bound_n256 < 0.15
    assert bound_n1 > 1.0

    omega = 1.0
    reg = np.r_[np.zeros(n_r_min, dtype=int), np.ones(n_r_min, dtype=int)]
    a_ci = Interval(-log_const_margin, log_const_margin)
    for frac in (0.01, 0.10, 0.30, 0.50, 0.70, 0.90, 0.99):
        n1 = max(1, int(round(n_r_min * frac)))
        vals_r = np.r_[np.zeros(n_r_min - n1), np.full(n_r_min - (n_r_min - n1), omega)]
        logs = np.r_[vals_r, vals_r]
        dep = deployment_interval(logs, reg, a_ci, oscillations=[omega, omega], certificate_id="adv-prior-test")
        assert dep["status"] == "ok"
        assert dep["half_width"] <= bound_n256

    grid_sym = SearchGrid(quota_numerators=(2, 3, 4, 5, 6))
    assert branch_universal_min_regional_n(grid_sym, production_n=512, n_star_menu=(128, 256, 512), endpoint="equal_precision") == 32
    assert branch_universal_min_regional_n(grid_sym, production_n=512, n_star_menu=(128, 256, 512), endpoint="equal_budget") == 128
    grid_narrow = SearchGrid(quota_numerators=(4,))
    assert branch_universal_min_regional_n(grid_narrow, production_n=512, n_star_menu=(512, 1024), endpoint="equal_precision") == 256
    assert prior_halfwidth_structural_upper(
        system, l1_radius=0.10, log_constant_ratio_margin=log_const_margin,
        search_grid=grid_narrow, n_star_menu=(512, 1024), endpoint="equal_precision",
    ) == bound_n256

    assert halfwidth_gate(np.full(5, 0.05), bound_n256)["status"] == "pass"
    assert halfwidth_gate(np.array([0.05, 0.05, 0.05, 0.05, bound_n256 + 0.05]), bound_n256)["status"] == "incompatible"


def test_category_a_paired_validation_set_tightens_adoption_within_1_360():
    from deltatilt.physical.calibration import CalibrationData
    from deltatilt.physical.dictionary import Dictionary
    from deltatilt.physical.inference import (
        ValidationSet,
        WeightRangeCertificate,
        build_validation_set,
        nested_adoption,
    )

    rng = np.random.default_rng(2026)
    n_r = 256
    osc = 1.4
    u0 = np.where(rng.random(n_r) < 0.35, 0.0, -osc)
    u1 = np.where(rng.random(n_r) < 0.35, 0.0, -osc)
    u = np.r_[u0, u1]
    reg = np.r_[np.zeros(n_r, dtype=int), np.ones(n_r, dtype=int)]

    y = rng.uniform(-1.0, 1.0, size=(2 * n_r, 2))
    u_c = (u + 0.5 * osc) / (0.5 * osc)
    src = np.column_stack([u_c, -u_c, -u_c, u_c])
    lp = np.zeros(2 * n_r)
    lj = np.zeros(2 * n_r)
    dictionary = Dictionary.fit(y, src, lp, lj, np.array([[-1.0, 1.0], [-1.0, 1.0]]), np.array([False, False]),
                                sample_ids=np.arange(2 * n_r), centers=128)
    blocks = dictionary.blocks(y, src, lp, lj, reg)
    for src_i in range(4):
        for b_i in range(3):
            for bw_i in range(3):
                p_ss = dictionary.assemble(blocks, source=src_i, beta_index=b_i, bandwidth_index=bw_i, variant="ss")
                p_delta = dictionary.assemble(blocks, source=src_i, beta_index=b_i, bandwidth_index=bw_i, variant="delta")
                assert p_delta.shape[1] == p_ss.shape[1] + 2
                assert np.array_equal(p_delta[:, :p_ss.shape[1]], p_ss)
    phi_delta = dictionary.assemble(blocks, source=0, beta_index=1, bandwidth_index=1, variant="delta")
    n_ss = phi_delta.shape[1] - 2
    alpha_ss = np.zeros(n_ss)
    alpha_ss[0] = -0.15
    alpha_delta = np.zeros(phi_delta.shape[1])
    alpha_delta[0] = -0.15
    alpha_delta[-2] = 0.35

    t_delta = phi_delta @ alpha_delta
    log_v = np.clip(-1.6 * t_delta - 0.7, -osc, 0.0)
    data = CalibrationData(y, reg, log_v, lp, lj, src, np.arange(2 * n_r), role="validation")

    cands = {
        "base": Candidate("base", np.zeros(0), k=4),
        "ss": Candidate("ss", alpha_ss, source=0, beta_index=1, bandwidth_index=1, variant="ss", k=4),
        "delta": Candidate("delta", alpha_delta, source=0, beta_index=1, bandwidth_index=1, variant="delta", k=4),
    }
    masses = {}
    for name, c in cands.items():
        if name == "base":
            masses[name] = (Interval(0.4995, 0.5005), Interval(0.4995, 0.5005))
        else:
            phi = dictionary.assemble(blocks, c.source, c.beta_index, c.bandwidth_index, c.variant)
            t = phi @ c.alpha
            m0 = 0.5 * float(np.mean(np.exp(-t[reg == 0])))
            m1 = 0.5 * float(np.mean(np.exp(-t[reg == 1])))
            masses[name] = (Interval(m0 * 0.999, m0 * 1.001), Interval(m1 * 0.999, m1 * 1.001))

    cert = WeightRangeCertificate(np.array([[-osc, 0.0], [-osc, 0.0]]), "paired-val-test", "analytic test system")
    joint = build_validation_set(data, dictionary, cands, masses, range_certificate=cert, delta=1.0 / 360.0, scope_groups=20)
    assert joint.status == "ok"
    assert ("delta", "ss") in joint.paired_G_upper
    assert all(math.isfinite(x) for x in joint.paired_G_upper[("delta", "ss")])

    unpaired_joint = ValidationSet(
        joint.raw_I, joint.raw_K, joint.base_masses, joint.candidate_masses, joint.quotas,
        joint.log_scale, joint.certificate_id, joint.status, joint.timings,
        paired_G_upper={}, paired_factor=0.95,
    )
    diff_paired = joint.difference_interval("delta", "ss", factor=0.95)
    diff_unpaired = unpaired_joint.difference_interval("delta", "ss", factor=0.95)
    assert diff_paired.high < diff_unpaired.high

    cands_null = dict(cands, delta_arm=Candidate("delta", np.r_[alpha_ss, 0.0, 0.0], source=0, beta_index=1, bandwidth_index=1, variant="delta", k=4))
    masses_null = dict(masses, delta_arm=masses["ss"])
    joint_null = build_validation_set(data, dictionary, cands_null, masses_null, range_certificate=cert, delta=1.0 / 360.0, scope_groups=20)
    dec_null = nested_adoption(cands_null, joint_null)
    assert dec_null["delta"] != "delta" or dec_null["comparisons"].get("delta_vs_ss", {}).get("high", 1.0) >= 0.0



def test_p8_007_formal_undecided_blocks_primary_pass_even_when_side_diagnostics_pass():
    molecules = ("F1", "F2", "F3", "F4")
    base_results, config, p_true, ss_mm, delta_mm = _synthetic_panel(
        ss_p512_sd=0.014, delta_p512_sd=0.011,
        ss_pstar_sd=0.008, delta_pstar_sd=0.007,
        ss_bias_p=0.001, delta_bias_p=0.001,
        ss_mismatch=0.30, delta_mismatch=0.16,
        fallback_groups=(("F1", 4), ("F3", 4)),
        halfwidth_val=0.04,
    )
    fb_map = {"F1": {4}, "F2": set(), "F3": {4}, "F4": set()}
    for m in molecules:
        ref = _make_ref(
            m, 512, p_true[m], i_rel_hw=1e-6, k_rel_hw=1e-6,
            ss_mismatch=ss_mm, delta_mismatch=delta_mm, fallback_groups=fb_map[m],
        )
        aux = {}
        for g in range(5):
            for method in ("ss", "delta"):
                chosen = base_results[m]["groups"][g]["decision"]["baseline" if method == "ss" else "delta"]
                n_s = base_results[m]["groups"][g]["candidates"][chosen]["n_star"]
                aux[f"g{g}/{method}"] = {
                    "512": {
                        "population_mse": {"low": 0.00025 if chosen == "ss" else 0.00015,
                                           "high": 0.00025 if chosen == "ss" else 0.00015, "status": "ok"},
                        "free_energy_bias": {"low": 0.004, "high": 0.004, "status": "ok"},
                        "status": "ok",
                    },
                    str(n_s): {
                        "population_mse": {"low": 0.00008 if chosen == "ss" else 0.00006,
                                           "high": 0.00008 if chosen == "ss" else 0.00006, "status": "ok"},
                        "free_energy_bias": {"low": 0.004, "high": 0.004, "status": "ok"},
                        "status": "ok",
                    },
                }
        ref["conditional_auxiliary_intervals"] = aux
        base_results[m]["reference"] = ref

    scope = {"certificate_id": "p8-007-test", "provenance": "analytic", "covers_all_reachable_states": True}
    certs = {
        "input_bindings": {m: deepcopy(base_results[m]["reference"]["input_identity"]) for m in molecules},
        "risk_bounds": {**scope, "base_risk_upper": 0.10, "candidate_risk_upper": 0.12, "validation_error_probability": 0.0},
        "functional_bounds": {
            **scope,
            "mse512_difference_lower": -0.0003, "mse512_difference_upper": 0.00005,
            "mse_star_upper": {"ss": 0.0003, "delta": 0.0003},
            "bias_signed_upper": {a: np.full((16, 4), 0.03).tolist() for a in ("ss", "delta")},
            "halfwidth_upper": {m: {"ss": 0.12, "delta": 0.12} for m in molecules},
        },
        "runtime": {
            **scope, "baseline_lower_hours": 85.0, "baseline_upper_hours": [92.0] * 4,
            "positive_difference_second_moment_hours2": [2.0] * 4,
            "includes_shared_setup": True, "same_hardware": True,
            "n_star_menu": config["physical"]["n_star_menu"],
            "bank_prefixes": config["physical"]["bank_prefixes"],
        },
    }
    evaluated = evaluate_panel(base_results, config, certificates=certs)
    assert evaluated["gates"]["risk_ratio"]["status"] == "pass"
    assert evaluated["gates"]["mse512_ratio"]["status"] == "pass"
    assert evaluated["gates"]["population_mse_star"]["ss"]["status"] == "pass"
    assert evaluated["gates"]["free_energy_bias_star"]["ss"]["status"] == "pass"
    assert evaluated["gates"]["constant_variance"]["F1"]["ss"]["status"] == "undecided"
    assert evaluated["status"] == "undecided"
    assert evaluated["precision_confirmed"] is False

    rf = evaluated["realized_panel_formal_gates"]
    assert rf["scope"] == "panel_side_diagnostic_only"
    assert rf["substitutes_for_formal_panel_status"] is False
    assert rf["cannot_promote_primary_package"] is True

    eval_with_sim_diag_pass = deepcopy(evaluated)
    eval_with_sim_diag_pass["realized_panel_formal_gates"]["status"] = "pass"
    eval_with_sim_diag_pass["realized_panel_formal_gates"]["precision_confirmed"] = True
    eval_with_sim_diag_pass["realized_panel_formal_gates"]["equal_precision_cost"] = {"status": "pass", "upper_ratio": 0.96}

    stopping_ok = {
        "final_n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048},
        "final_projection": {
            "precision_confirmed_on_C_ref": True,
            "claims": {
                "risk_ratio": {"status": "pass", "ratio_point": 0.60, "ratio_interval": [0.55, 0.68]},
                "mse512_ratio": {"status": "pass", "ratio_point": 0.65, "ratio_interval": [0.58, 0.74]},
                "population_mse_star_ss": {"status": "pass"},
                "population_mse_star_delta": {"status": "pass"},
                "free_energy_bias_star_ss": {"status": "pass"},
                "free_energy_bias_star_delta": {"status": "pass"},
            },
            "equal_precision_cost": {"status": "pass", "upper_ratio": 0.96},
        },
        "trace": [
            {"n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 1536}, "reference_claims_status": "undecided",
             "decision": {"action": "extend", "selected_molecule": "F4", "next_n": 2048}},
            {"n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048}, "reference_claims_status": "pass",
             "decision": {"action": "stop"}},
        ],
    }
    nstar_ok = {
        m: {"ss": [1536, 2048, 1536, 2048, 1536], "delta": [1024, 1536, 1024, 1536, 1024]}
        for m in molecules
    }
    lazy_ok = {m: {"main_dft_queries_evaluated": n} for m, n in stopping_ok["final_n_dft"].items()}
    acc = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=eval_with_sim_diag_pass,
        point_summary={"ratios": {"equal_precision_cost": 0.91}},
        groups_fallback_count=2, n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
    )
    assert acc["primary_passed"] is False
    assert acc["promotion_allowed"] is False
    assert "formal_panel_evaluation_pass" in acc["promotion_blocked_reasons"]


def test_p8_007_lazy_reference_laplace_conditional_auxiliary_intervals_enter_common_gates():
    evaluator = _CountingEvaluatorSystem("F1", dimension=4, region_c_energy_shift=-0.10, control_discrepancy_scale=0.04)
    fast_grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(1.0,), quota_numerators=(4,))
    grp = run_panel_group(
        evaluator, 0,
        master_seed=1024, production_batches=1, calibration_n=32, validation_n=32,
        production_n=32, dictionary_points=128, opt_bank_points=128,
        constant_bank_size=512, search_grid=fast_grid, n_star_menu=(32, 64),
    )
    dft_before = evaluator.total_dft_points
    pilot_n = 32
    sess = LazyMoleculeReferenceSession(
        evaluator, [grp],
        master_seed=1024,
        prefixes=(64, 128),
        pilot_n=pilot_n,
        cheap_n=512,
        use_paired_residual_cert=True,
        total_components=None,
        compute_conditional_auxiliary=True,
        laplace_node_count=4,
        laplace_min=1e-3,
        laplace_max=30.0,
        production_n=64,
        groups_count=1,
    )
    assert evaluator.total_dft_points - dft_before == pilot_n
    assert sess.main_dft_queries_evaluated == 0
    assert sess.total_components >= 4 * (2 + 2 * 2 + 2 * 2 * 2 * (4 * 4 + 2 * 4))

    look64 = sess.evaluate_look(64)
    assert evaluator.total_dft_points - dft_before == pilot_n + 64
    assert look64["conditional_auxiliary_computed"] is True
    aux = look64["conditional_auxiliary_intervals"]
    assert "g0/ss" in aux and "g0/delta" in aux
    for sid in ("g0/ss", "g0/delta"):
        entry = aux[sid]["64"]
        mse_iv = entry["population_mse"]
        assert 0.0 <= mse_iv["low"] <= mse_iv["high"] <= 1.0
        assert "free_energy_bias" in entry

    from deltatilt.reference_workflow import _kernel
    big_n = 5000
    tile_k = (big_n + 511) // 512
    big_data = {
        "region": np.tile(sess._main_batch["region"], tile_k)[:big_n],
        "log_pre": np.tile(sess._main_batch["log_pre"], tile_k)[:big_n],
        "tilt": np.tile(sess._cheap_eval["tilt"], (tile_k, 1))[:big_n],
        "control_log_f": np.tile(sess._main_ctrl_log_f, tile_k)[:big_n],
    }
    lr_pt = np.tile(sess._cheap_eval["log_r_pt"], tile_k)[:big_n]
    lq_pt = np.tile(sess._cheap_eval["log_q_pt"], (tile_k, 1))[:big_n]
    lr_lo = np.tile(sess._cheap_eval["log_r_lo"], tile_k)[:big_n]
    lq_lo = np.tile(sess._cheap_eval["log_q_lo"], (tile_k, 1))[:big_n]
    lr_hi = np.tile(sess._cheap_eval["log_r_hi"], tile_k)[:big_n]
    lq_hi = np.tile(sess._cheap_eval["log_q_hi"], (tile_k, 1))[:big_n]
    check_n = 256
    small_data = {k: v[:check_n] for k, v in big_data.items()}
    for spec_i in sess._laplace_specs:
        st_i = sess._state_lookup[spec_i["state"]]
        idx_i = sess._state_index[spec_i["state"]]
        _, f_lo, f_hi = _kernel_outward_fast(
            big_data, lr_pt, lq_pt, idx_i, st_i, spec_i, "control_log_f", (lr_lo, lq_lo), (lr_hi, lq_hi),
        )
        _, e_lo, e_hi = _kernel(
            small_data, lr_pt[:check_n], lq_pt[:check_n], idx_i, st_i, spec_i, "control_log_f",
            density_lower=(lr_lo[:check_n], lq_lo[:check_n]), density_upper=(lr_hi[:check_n], lq_hi[:check_n]),
        )
        assert not np.any(np.isnan(f_lo[:check_n])) and not np.any(np.isnan(f_hi[:check_n]))
        assert np.all(f_lo[:check_n] <= e_lo), f"Strict lo violation at spec={spec_i}"
        assert np.all(f_hi[:check_n] >= e_hi), f"Strict hi violation at spec={spec_i}"
    stress_spec = dict(sess._laplace_specs[-1], t=1000.0, order=3)
    st_s = sess._state_lookup[stress_spec["state"]]
    idx_s = sess._state_index[stress_spec["state"]]
    _, fs_lo, fs_hi = _kernel_outward_fast(
        big_data, lr_pt, lq_pt, idx_s, st_s, stress_spec, "control_log_f", (lr_lo, lq_lo), (lr_hi, lq_hi),
    )
    _, es_lo, es_hi = _kernel(
        small_data, lr_pt[:check_n], lq_pt[:check_n], idx_s, st_s, stress_spec, "control_log_f",
        density_lower=(lr_lo[:check_n], lq_lo[:check_n]), density_upper=(lr_hi[:check_n], lq_hi[:check_n]),
    )
    assert np.all(fs_lo[:check_n] <= es_lo)
    assert np.all(fs_hi[:check_n] >= es_hi)


def test_p8_007_option_5b_statistical_cost_certificate_1_720_and_query_id_determinism():
    molecules = ("F1", "F2", "F3", "F4")
    systems = {m: ContinuousMixtureSystem(m, dimension=4) for m in molecules}

    tp = systems["F1"].timing
    mom = timing_query_moments(tp)
    emp = _draw_dft_durations(100_000, tp, np.random.default_rng(777))["durations"] / 3600.0
    mu_lo, mu_hi = mom["mean_hours_interval"]
    assert mu_lo <= mu_hi
    assert abs(float(emp.mean()) - 0.5 * (mu_lo + mu_hi)) < 4.0 * math.sqrt(mom["variance_hours2_upper"] / 100_000)
    var_se = float(np.std((emp - emp.mean()) ** 2) / math.sqrt(len(emp)))
    assert abs(float(emp.var()) - mom["variance_hours2_upper"]) < 4.0 * var_se

    qids = ["F1/g0/b0/R0/p0", "F1/g0/b0/R0/p1", "F1/g0/b0/R0/p0"]
    t1 = _draw_dft_durations_by_query_ids(qids, tp, master_seed=1024, mol_code=1, group_id=0)
    t2 = _draw_dft_durations_by_query_ids(list(reversed(qids)), tp, master_seed=1024, mol_code=1, group_id=0)
    assert t1["durations"][0] == t1["durations"][2] == t2["durations"][0] == t2["durations"][2]
    assert t1["attempts"][0] == t1["attempts"][2] == t2["attempts"][0]

    rng = np.random.default_rng(9001)
    prior_draws = {}
    for m in molecules:
        draws = []
        for _ in range(3000):
            u = rng.random()
            if u < 0.12:
                n_s = int(rng.choice([1536, 2048]))
                draws.append((n_s, n_s, True))
            elif u < 0.125:
                draws.append((1536, 2048, False))
            else:
                n_s = int(rng.choice([1536, 2048]))
                n_m = 1024 if n_s == 1536 else 1536
                draws.append((n_s, n_m, False))
        prior_draws[m] = draws

    with pytest.raises(ValueError, match="重叠"):
        certify_prior_cost_certificate_from_stream(
            systems, prior_draws, prior_cost_seed=1024, forbidden_seeds=(1024,),
        )

    bad_draws = deepcopy(prior_draws)
    bad_draws["F1"][0] = (999, 512, False)
    with pytest.raises(ValueError, match="菜单"):
        certify_prior_cost_certificate_from_stream(
            systems, bad_draws, prior_cost_seed=9001, forbidden_seeds=(1024,),
        )

    opt5b = certify_prior_cost_certificate_from_stream(
        systems, prior_draws, prior_cost_seed=9001, forbidden_seeds=(1024, 2001, 2002),
    )
    cert = opt5b["certificate"]
    assert cert.coverage_error == 1.0 / 720.0
    assert opt5b["full_unconstrained_menu_covered"] is True
    assert opt5b["frozen_prior_to_test"] is True
    assert all(w < 20.0 for w in cert.positive_difference_second_moment_hours2)

    cpu_results = {}
    for m in molecules:
        base_h = systems[m].timing.flow_build_hours + 28.0
        deps = []
        for g in range(5):
            for b in range(4):
                deps.append({"group": g, "batch": b, "method": "ss", "endpoint": "equal_precision",
                             "status": "reconstructed", "cold_start_seconds": base_h * 3600.0})
                deps.append({"group": g, "batch": b, "method": "delta", "endpoint": "equal_precision",
                             "status": "reconstructed", "cold_start_seconds": (base_h - 8.5) * 3600.0})
        cpu_results[m] = {"deployment_costs": {"deployments": deps}}

    gate_5b = evaluate_cost_gate_with_prior_certificate(
        cpu_results, opt5b, molecules, precision_confirmed=True,
    )
    assert gate_5b["status"] == "pass"
    assert gate_5b["threshold"] == 720
    assert 0.94 <= gate_5b["upper_ratio"] <= 0.98

    bad_cpu = deepcopy(cpu_results)
    bad_cpu["F4"]["deployment_costs"]["deployments"][0]["cold_start_seconds"] = (opt5b["ss_bounds_hours"]["F4"][1] + 5.0) * 3600.0
    incompat_5b = evaluate_cost_gate_with_prior_certificate(
        bad_cpu, opt5b, molecules, precision_confirmed=True,
    )
    assert incompat_5b["status"] == "incompatible"

    nonmono_tp = CalibratedTimingProfile(
        dft_mean_seconds=50.0,
        dft_lognormal_sigma=1.5,
        dft_min_seconds=1.0,
        dft_max_seconds=2000.0,
        max_attempts=2,
        retry_prob=0.1,
        dft_workers=12,
        source_seconds_per_point_single=200.0,
        source_seconds_per_point_delta=0.1,
    )
    w_corner = conditional_graham_cost_bounds(nonmono_tp, n_ss=128, n_delta=4096, is_fallback=False)["positive_diff_second_moment_upper_hours2"]
    w_diag_max = conditional_graham_cost_bounds(nonmono_tp, n_ss=4096, n_delta=4096, is_fallback=False)["positive_diff_second_moment_upper_hours2"]
    assert w_diag_max > w_corner
    nonmono_systems = {m: ContinuousMixtureSystem(m, dimension=4, timing=nonmono_tp) for m in molecules}
    det_nm = freeze_prior_cost_certificate(nonmono_systems, molecules)
    assert all(w >= w_diag_max for w in det_nm["certificate"].positive_difference_second_moment_hours2)
    nm_draws = {m: [(4096, 4096, False), (128, 4096, False), (1024, 1024, True), (2048, 2048, False)] * 10 for m in molecules}
    opt5b_nm = certify_prior_cost_certificate_from_stream(
        nonmono_systems, nm_draws, prior_cost_seed=9002, forbidden_seeds=(1024,),
    )
    assert opt5b_nm["certificate"].coverage_error == 1.0 / 720.0
    assert all(w > 0.0 for w in opt5b_nm["certificate"].positive_difference_second_moment_hours2)


def test_p8_009_multi_look_bank_prefixes_ledger_binding_and_counterexamples():
    assert _resolve_bank_prefixes(FORMAL_BANK_PREFIXES[0], FORMAL_BANK_PREFIXES) == FORMAL_BANK_PREFIXES
    with pytest.raises(ValueError, match="冲突"):
        _resolve_bank_prefixes(8196, FORMAL_BANK_PREFIXES)

    system = ContinuousMixtureSystem("F1", dimension=4)
    fast_grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(1.0,), quota_numerators=(4,))
    grp_unresolved = run_panel_group(
        system, 0,
        master_seed=1024, production_batches=1, calibration_n=32, validation_n=32, production_n=32,
        dictionary_points=128, opt_bank_points=128,
        bank_prefixes=(256, 512), constant_point_tolerance=0.002,
        search_grid=fast_grid, n_star_menu=(32, 64),
    )
    assert grp_unresolved["bank_prefixes"] == [256, 512]
    cal_c = grp_unresolved["calibration_constants"]
    assert cal_c["bank_prefixes"] == [256, 512]
    assert cal_c["stopping_look"] == cal_c["bank_size"] == 512
    assert cal_c["looks_evaluated"] == 2
    assert cal_c["point_gate"] is False
    assert grp_unresolved["plans"]["ss"]["status"] == "constant_precision_unresolved"
    assert grp_unresolved["candidates"]["ss"]["n_star"] is None

    grp_early = run_panel_group(
        system, 0,
        master_seed=1024, production_batches=1, calibration_n=64, validation_n=32, production_n=32,
        dictionary_points=128, opt_bank_points=128,
        bank_prefixes=(256, 512), constant_point_tolerance=5.0,
        search_grid=fast_grid, n_star_menu=(32, 64, 512, 2048, 4096, 16384, 65536),
    )
    assert grp_early["calibration_constants"]["stopping_look"] == 256
    assert grp_early["calibration_constants"]["looks_evaluated"] == 1
    assert grp_early["validation_constants"]["stopping_look"] == 256
    assert grp_early["production_constants"]["stopping_look"] == 256

    def _make_ledger_results(prefixes_declared, actual_sz, rec_prefixes, max_err=0.0014):
        cfg = {
            "molecules": [{"id": m} for m in ("F1", "F2", "F3", "F4")],
            "physical": {"bank_prefixes": list(prefixes_declared)},
        }
        base_res = {}
        for m in ("F1", "F2", "F3", "F4"):
            grps = []
            for g in range(5):
                bank_rec = {
                    "bank_size": actual_sz,
                    "stopping_look": actual_sz,
                    "stopping_look_index": 0,
                    "bank_prefixes": list(rec_prefixes),
                    "point_gate": True,
                    "point_tolerance": 0.002,
                    "certificates": {
                        "base": {"point_error": 0.0, "point_gate": True},
                        "ss": {"point_error": max_err, "point_gate": True},
                        "delta": {"point_error": max_err, "point_gate": True},
                    },
                }
                grps.append({
                    "group": g,
                    "calibration_constants": deepcopy(bank_rec),
                    "validation_constants": deepcopy(bank_rec),
                    "production_constants": deepcopy(bank_rec),
                })
            base_res[m] = {"groups": grps}
        return build_constant_bank_ledger(base_res, cfg)

    ledger_formal = _make_ledger_results(FORMAL_BANK_PREFIXES, FORMAL_BANK_PREFIXES[1], FORMAL_BANK_PREFIXES)
    assert ledger_formal["roles_checked"] == 60
    assert ledger_formal["config_matches_ledger"] is True
    assert ledger_formal["all_point_gates_passed"] is True

    ledger_reduced = _make_ledger_results([8196], 8196, [8196])
    assert ledger_reduced["config_matches_ledger"] is True
    assert ledger_reduced["min_actual_bank_size"] == 8196

    ledger_mismatch = _make_ledger_results(FORMAL_BANK_PREFIXES, 8196, [8196])
    assert ledger_mismatch["config_matches_ledger"] is False
    assert len(ledger_mismatch["config_mismatches"]) > 0

    stopping_ok = {
        "final_n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048},
        "trace": [
            {"n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 1536},
             "reference_claims_status": "undecided",
             "decision": {"action": "extend", "selected_molecule": "F4", "next_n": 2048}},
            {"n_dft": {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048},
             "reference_claims_status": "pass",
             "decision": {"action": "stop"}},
        ],
        "final_projection": {
            "precision_confirmed_on_C_ref": True,
            "claims": {
                "risk_ratio": {"status": "pass", "ratio_point": 0.60, "ratio_interval": [0.50, 0.72]},
                "mse512_ratio": {"status": "pass", "ratio_point": 0.65, "ratio_interval": [0.55, 0.85]},
                "population_mse_star_ss": {"status": "pass"},
                "population_mse_star_delta": {"status": "pass"},
                "free_energy_bias_star_ss": {"status": "pass"},
                "free_energy_bias_star_delta": {"status": "pass"},
            },
        },
    }
    panel_ok = {
        "status": "pass",
        "precision_confirmed": True,
        "point_summary": {"ratios": {"equal_precision_cost": 0.91}},
        "gates": {"equal_precision_cost": {"status": "pass", "upper_ratio": 0.96}},
        "realized_panel_formal_gates": {
            "status": "pass",
            "precision_confirmed": True,
            "equal_precision_cost": {"status": "pass", "upper_ratio": 0.96},
        },
    }
    nstar_ok = {m: {"ss": [512, 512, 1024, 1024, 1536], "delta": [384, 512, 512, 768, 768]} for m in ("F1", "F2", "F3", "F4")}
    lazy_ok = {m: {"main_dft_queries_evaluated": n} for m, n in stopping_ok["final_n_dft"].items()}
    pilot_300_ok = {"pilot_rows": 300, "is_full_300_pilot": True, "blind_check_passed": True, "smoke_grid_used": False}
    pilot_84_tmp = {"pilot_rows": 84, "is_full_300_pilot": False, "blind_check_passed": False, "smoke_grid_used": False}

    pos = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=panel_ok, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
        bank_prefixes_ledger_audit=ledger_formal, pilot_admission_audit=pilot_300_ok,
        smoke_grid_used=False, require_formal_spec_binding=True,
    )
    assert pos["selected_formal_pass"] is True
    assert pos["promotion_eligible"] is True
    assert pos["primary_passed"] is True
    assert pos["promotion_allowed"] is True

    ce_reduced_bank = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=panel_ok, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
        bank_prefixes_ledger_audit=ledger_reduced, pilot_admission_audit=pilot_300_ok,
        smoke_grid_used=False, require_formal_spec_binding=True,
    )
    assert ce_reduced_bank["selected_formal_pass"] is True
    assert ce_reduced_bank["promotion_eligible"] is False
    assert ce_reduced_bank["primary_passed"] is False
    assert ce_reduced_bank["promotion_allowed"] is False
    assert "formal_constant_bank_bound" in ce_reduced_bank["promotion_blocked_reasons"]

    ce_84_pilot = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=panel_ok, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
        bank_prefixes_ledger_audit=ledger_formal, pilot_admission_audit=pilot_84_tmp,
        smoke_grid_used=False, require_formal_spec_binding=True,
    )
    assert ce_84_pilot["selected_formal_pass"] is True
    assert ce_84_pilot["promotion_eligible"] is False
    assert ce_84_pilot["primary_passed"] is False
    assert ce_84_pilot["promotion_allowed"] is False
    assert "full_300_verified_pilot_bound" in ce_84_pilot["promotion_blocked_reasons"]

    ce_mismatch = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=panel_ok, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
        bank_prefixes_ledger_audit=ledger_mismatch, pilot_admission_audit=pilot_300_ok,
        smoke_grid_used=False, require_formal_spec_binding=True,
    )
    assert ce_mismatch["promotion_allowed"] is False
    assert "formal_constant_bank_bound" in ce_mismatch["promotion_blocked_reasons"]

    ce_smoke = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=panel_ok, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
        bank_prefixes_ledger_audit=ledger_formal, pilot_admission_audit=pilot_300_ok,
        smoke_grid_used=True, require_formal_spec_binding=True,
    )
    assert ce_smoke["promotion_allowed"] is False
    assert "no_smoke_grid_reduction" in ce_smoke["promotion_blocked_reasons"]

    ce_missing = verify_primary_formal_acceptance(
        stopping_ok, panel_evaluation=panel_ok, groups_fallback_count=2,
        n_star_by_molecule_method=nstar_ok, lazy_dft_usage_audit=lazy_ok,
        require_formal_spec_binding=True,
    )
    assert ce_missing["promotion_allowed"] is False
    assert "bank_prefixes_ledger_audit" in ce_missing["missing_required_fields"]
    assert "pilot_admission_audit" in ce_missing["missing_required_fields"]


def _build_route_b_fixture(
    tmp_path: Path,
    *,
    scope: str = "certified_continuous_partition",
    l1_radius: float = 0.0,
    quota_numerators: tuple[int, ...] = (4,),
    actual_l1_radius: float | None = None,
    actual_quota_numerators: tuple[int, ...] | None = None,
    log_v_bounds: list[list[float]] | None = None,
    bank_support_halfwidth: float = 0.02,
    failure_cert: dict | None = None,
    include_failure_cert: bool = True,
    max_base_log_ratio_error: float = 0.0,
    tamper_identity: bool = False,
):
    system = ContinuousMixtureSystem("F1", dimension=4)
    menu = (128, 256, 512, 1024, 2048, 4096)
    bank_prefixes = (262144, 524288, 1048576, 2097152, 4194304)
    cert_prefixes = [p // 2 - bank_prefixes[0] // 4 for p in bank_prefixes]
    selected_pairs = cert_prefixes[0]

    primitive_partition = {
        "probability": [[0.25, 0.25], [0.25, 0.25], [0.25, 0.25], [0.25, 0.25]],
        "region": [0, 0, 1, 1],
        "log_target_over_pre": [[-0.35, -0.35], [0.35, 0.35], [-0.35, -0.35], [0.35, 0.35]],
        "features": {},
        "certificate_id": "route-b-certified-continuous-partition-f1",
        "scope": scope,
    }
    lvb = [[-0.35, 0.35], [-0.35, 0.35]] if log_v_bounds is None else log_v_bounds

    rng = np.random.default_rng(20261208)
    group_results = []
    raw_banks = []
    lo_sup = 0.5 - bank_support_halfwidth
    hi_sup = 0.5 + bank_support_halfwidth
    for g in range(5):
        n_star_g = 512 if g < 3 else 1024
        cand_base = {
            "name": "base", "alpha": [], "source": 0, "beta_index": 0, "bandwidth_index": 0,
            "variant": "base", "k": 4, "n_star": n_star_g, "status": "ok",
        }
        t_c = np.clip(0.5 + rng.normal(0.0, bank_support_halfwidth * 0.2, size=selected_pairs), lo_sup, hi_sup)
        t_o = np.clip(0.5 + rng.normal(0.0, bank_support_halfwidth * 0.2, size=selected_pairs), lo_sup, hi_sup)
        arr = np.column_stack([t_c, t_o])
        raw_banks.append({"base": arr})
        group_results.append({
            "group": g,
            "candidates": {"base": cand_base},
            "decision": {"baseline": "base", "delta": "base", "status": "ok",
                         "baseline_adopted": False, "delta_adopted": False},
            "production_constants": {
                "stopping_look_index": 0,
                "point_gate": True,
                "certificates": {
                    "base": {
                        "estimates": [float(math.fsum(t_c.tolist()) / selected_pairs),
                                      float(math.fsum(t_o.tolist()) / selected_pairs)],
                        "intervals": [
                            {"low": lo_sup, "high": hi_sup, "status": "ok"},
                            {"low": lo_sup, "high": hi_sup, "status": "ok"},
                        ],
                        "structural_support": [[lo_sup, lo_sup], [hi_sup, hi_sup]],
                        "status": "ok",
                    },
                },
            },
            "production": [{} for _ in range(4)],
        })

    cal_contract = {
        "molecule": "F1",
        "log_v_bounds": lvb,
        "l1_radius": float(l1_radius),
        "quota_numerators": list(quota_numerators),
        "calibration_n": 256,
        "menu": list(menu),
        "bank_prefixes": list(bank_prefixes),
        "calibration_point_tolerance": 0.002,
        "max_base_log_ratio_error": float(max_base_log_ratio_error),
        "numerical_error": 0.002,
    }
    lo_sup_outer = float(np.nextafter(lo_sup, 0.0))
    hi_sup_outer = float(np.nextafter(hi_sup, math.inf))
    layered_cert = {
        "thresholds": [0.0004, 0.0008, 0.002, 0.008],
        "bank_specs": [
            {
                "region": 0,
                "support": [lo_sup_outer, hi_sup_outer],
                "prefixes": cert_prefixes,
                "absolute_roundoff": 0.0,
                "covers_all_optimization_controls": True,
                "certificate_id": "pre-fixed-uniform-prod-bank-R0",
            },
            {
                "region": 1,
                "support": [lo_sup_outer, hi_sup_outer],
                "prefixes": cert_prefixes,
                "absolute_roundoff": 0.0,
                "covers_all_optimization_controls": True,
                "certificate_id": "pre-fixed-uniform-prod-bank-R1",
            },
        ],
    }
    pfc = None
    if include_failure_cert:
        pfc = failure_cert if failure_cert is not None else {
            "certificate_id": "zero-failure-evaluator-f1",
            "maximum_dft_queries": 10000,
            "per_query_dft_failure_upper": 0.0,
            "numerical_failure_upper": 0.0,
        }

    eff_run_l1 = float(l1_radius if actual_l1_radius is None else actual_l1_radius)
    eff_run_quotas = tuple(quota_numerators if actual_quota_numerators is None else actual_quota_numerators)
    exported = export_constant_effect_run_artifacts(
        tmp_path / "route-b-run",
        system,
        group_results,
        raw_banks,
        primitive_partition,
        master_seed=1024,
        calibration_n=256,
        validation_n=512,
        production_n=512,
        n_star_menu=menu,
        bank_prefixes=bank_prefixes,
        actual_l1_radius=eff_run_l1,
        actual_quota_numerators=eff_run_quotas,
        calibration_contract=cal_contract,
        layered_raw_bank_certificate=layered_cert,
        program_failure_certificate=pfc,
    )
    if tamper_identity:
        p_path = Path(exported["primitive_path"])
        payload = json.loads(p_path.read_text(encoding="utf-8"))
        payload["input_identity"]["molecule"] = "F4"
        p_path.write_text(json.dumps(payload), encoding="utf-8")
    return exported


def test_route_b_layered_raw_bank_equal_precision_valid_certificate_accepted(tmp_path):
    from deltatilt.constant_effect import prepare_constant_effect_request, run_constant_effect_request

    exported = _build_route_b_fixture(tmp_path)
    prepared = prepare_constant_effect_request(
        exported["run_dir"], exported["primitive_path"], "delta", endpoint="equal_precision",
    )
    assert prepared["status"] == "prepared"
    result_path = tmp_path / "route-b-equal-precision-result.json"
    computed = run_constant_effect_request(prepared["request_path"], result_path)
    assert computed["status"] == "pass"
    assert computed["inference_eligible"] is True
    assert computed["panel_consumable"] is True
    assert computed["program_coverage"] == "verified_layered_total_contract"
    assert computed["B_D"] < 1e-5
    assert computed["bet_lower"] >= 360.0
    assert computed["uniform_program"]["totality_report"]["total_domain_proved"] is True
    assert computed["uniform_program"]["totality_report"]["state_invariance_proved"] is True

    panel_res = _constant_effect_result(
        result_path, exported["molecular_result"], exported["config"], "F1", "delta", "equal_precision",
    )
    assert panel_res["status"] == "pass"
    assert panel_res["inference_eligible"] is True
    assert panel_res["raw_input_binding_verified"] is True
    assert panel_res["kernel_recomputed"] is False
    assert panel_res["bet_lower"] >= 360.0

    npy_file = next((Path(exported["run_dir"]) / "g0" / "banks" / "production_bank-0" / "certificate").glob("base-*.npy"))
    arr = np.load(npy_file)
    arr[0, 0] += 1e-4
    np.save(npy_file, arr)
    tampered = _constant_effect_result(
        result_path, exported["molecular_result"], exported["config"], "F1", "delta", "equal_precision",
    )
    assert tampered["status"] == "undecided"
    assert tampered["reason"] == "constant_effect_raw_inputs_changed_or_unbound"


def test_route_b_layered_raw_bank_equal_precision_insufficient_evidence_refused(tmp_path):
    from deltatilt.constant_effect import prepare_constant_effect_request, run_constant_effect_request

    def _run_case(sub_name: str, **kwargs):
        sub = tmp_path / sub_name
        sub.mkdir(parents=True, exist_ok=True)
        exp = _build_route_b_fixture(sub, **kwargs)
        prep = prepare_constant_effect_request(exp["run_dir"], exp["primitive_path"], "delta", endpoint="equal_precision")
        if prep["status"] != "prepared":
            return prep, None, None
        out_path = sub / "result.json"
        comp = run_constant_effect_request(prep["request_path"], out_path)
        pan = _constant_effect_result(out_path, exp["molecular_result"], exp["config"], "F1", "delta", "equal_precision")
        return prep, comp, pan

    _, comp_a, pan_a = _run_case("case_a", l1_radius=2.0, quota_numerators=(1, 2, 3, 4, 5, 6, 7))
    assert comp_a["status"] == "undecided"
    assert comp_a["reason"] == "equal_precision_no_nstar_branch_reachable"
    assert pan_a["status"] == "undecided"
    assert pan_a["reason"] == "equal_precision_no_nstar_branch_reachable"

    _, comp_b, pan_b = _run_case("case_b", l1_radius=0.05, quota_numerators=(4,))
    assert comp_b["status"] == "undecided"
    assert comp_b["reason"] == "equal_precision_planning_moment_incompatible_reachable"
    assert pan_b["status"] == "undecided"

    _, comp_c, pan_c = _run_case("case_c", log_v_bounds=[[-0.20, 0.20], [-0.20, 0.20]])
    assert comp_c["status"] == "undecided"
    assert comp_c["reason"] == "calibration_contract_contradicts_partition"
    assert pan_c["status"] == "undecided"

    _, comp_d, pan_d = _run_case("case_d", include_failure_cert=False)
    assert comp_d["status"] == "undecided"
    assert comp_d["reason"] == "missing_full_program_DFT_and_numerical_failure_definition"
    assert pan_d["status"] == "undecided"

    _, comp_e, pan_e = _run_case("case_e", scope="exact_controlled_measure")
    assert comp_e["inference_eligible"] is False
    assert pan_e["status"] == "undecided"
    assert pan_e["reason"] == "constant_effect_scope_unresolved"

    _, comp_f, pan_f = _run_case("case_f", bank_support_halfwidth=0.45)
    assert comp_f["status"] == "undecided"
    assert pan_f["status"] == "undecided"

    sub_g = tmp_path / "case_g"
    sub_g.mkdir(parents=True, exist_ok=True)
    exp_g = _build_route_b_fixture(sub_g)
    for npy in (Path(exp_g["run_dir"]) / "g0" / "banks" / "production_bank-0" / "certificate").glob("*.npy"):
        npy.unlink()
    prep_g = prepare_constant_effect_request(exp_g["run_dir"], exp_g["primitive_path"], "delta", endpoint="equal_precision")
    assert prep_g["status"] == "undecided"
    assert prep_g["reason"] == "raw_T_prefix_missing"

    prep_h, _, _ = _run_case("case_h", tamper_identity=True)
    assert prep_h["status"] == "undecided"
    assert prep_h["reason"] == "primitive_partition_input_identity_missing_or_mismatched"


def test_p8_012_route_b_paired_narrow_vs_standard_run_config_binding(tmp_path):
    from deltatilt.constant_effect import prepare_constant_effect_request, run_constant_effect_request

    narrow_dir = tmp_path / "narrow_locked"
    narrow_dir.mkdir()
    exp_narrow = _build_route_b_fixture(
        narrow_dir,
        l1_radius=0.0, quota_numerators=(4,),
        actual_l1_radius=0.0, actual_quota_numerators=(4,),
    )
    run_json_narrow = json.loads((Path(exp_narrow["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json_narrow["config"]["config"]["physical"]["l1_radius"] == 0.0
    assert run_json_narrow["config"]["config"]["physical"]["quota_numerators"] == [4]

    prep_narrow = prepare_constant_effect_request(
        exp_narrow["run_dir"], exp_narrow["primitive_path"], "delta", endpoint="equal_precision",
    )
    assert prep_narrow["status"] == "prepared"
    res_narrow_path = narrow_dir / "narrow-result.json"
    comp_narrow = run_constant_effect_request(prep_narrow["request_path"], res_narrow_path)
    assert comp_narrow["status"] == "pass"
    assert comp_narrow["inference_eligible"] is True
    pan_narrow = _constant_effect_result(
        res_narrow_path, exp_narrow["molecular_result"], exp_narrow["config"], "F1", "delta", "equal_precision",
    )
    assert pan_narrow["status"] == "pass"
    assert pan_narrow["inference_eligible"] is True

    std_dir = tmp_path / "standard_restored"
    std_dir.mkdir()
    exp_std = _build_route_b_fixture(
        std_dir,
        l1_radius=0.0, quota_numerators=(4,),
        actual_l1_radius=2.0, actual_quota_numerators=(1, 2, 3, 4, 5, 6, 7),
    )
    run_json_std = json.loads((Path(exp_std["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json_std["config"]["config"]["physical"]["l1_radius"] == 2.0
    assert run_json_std["config"]["config"]["physical"]["quota_numerators"] == [1, 2, 3, 4, 5, 6, 7]

    prep_std = prepare_constant_effect_request(
        exp_std["run_dir"], exp_std["primitive_path"], "delta", endpoint="equal_precision",
    )
    assert prep_std["status"] == "undecided"
    assert prep_std["reason"] == "calibration_contract_narrower_than_run_config"

    cfg_std = deepcopy(exp_narrow["config"])
    cfg_std["physical"]["l1_radius"] = 2.0
    cfg_std["physical"]["quota_numerators"] = [1, 2, 3, 4, 5, 6, 7]
    pan_std_cfg = _constant_effect_result(
        res_narrow_path, exp_narrow["molecular_result"], cfg_std, "F1", "delta", "equal_precision",
    )
    assert pan_std_cfg["status"] == "undecided"
    assert pan_std_cfg["reason"] == "calibration_contract_narrower_than_run_config"

    run_json_path = Path(exp_narrow["run_dir"]) / "run.json"
    orig_run_text = run_json_path.read_text(encoding="utf-8")
    try:
        restored = json.loads(orig_run_text)
        restored["config"]["config"]["physical"]["l1_radius"] = 2.0
        restored["config"]["config"]["physical"]["quota_numerators"] = [1, 2, 3, 4, 5, 6, 7]
        run_json_path.write_text(json.dumps(restored), encoding="utf-8")
        comp_restored = run_constant_effect_request(prep_narrow["request_path"], narrow_dir / "restored-result.json")
        assert comp_restored["status"] == "undecided"
        assert comp_restored["reason"] == "calibration_contract_narrower_than_run_config"
        assert comp_restored["inference_eligible"] is False
    finally:
        run_json_path.write_text(orig_run_text, encoding="utf-8")

    cfg_missing = deepcopy(exp_narrow["config"])
    cfg_missing["physical"].pop("l1_radius")
    pan_missing = _constant_effect_result(
        res_narrow_path, exp_narrow["molecular_result"], cfg_missing, "F1", "delta", "equal_precision",
    )
    assert pan_missing["status"] == "undecided"
    assert pan_missing["reason"] == "run_calibration_branch_config_missing_l1_or_quotas"

    run_missing_dir = tmp_path / "missing_fields"
    run_missing_dir.mkdir()
    exp_miss = _build_route_b_fixture(
        run_missing_dir, l1_radius=0.0, quota_numerators=(4,),
        actual_l1_radius=0.0, actual_quota_numerators=(4,),
    )
    rj_miss_path = Path(exp_miss["run_dir"]) / "run.json"
    rj_miss = json.loads(rj_miss_path.read_text(encoding="utf-8"))
    rj_miss["config"]["config"]["physical"].pop("quota_numerators")
    rj_miss_path.write_text(json.dumps(rj_miss), encoding="utf-8")
    prep_miss = prepare_constant_effect_request(
        exp_miss["run_dir"], exp_miss["primitive_path"], "delta", endpoint="equal_precision",
    )
    assert prep_miss["status"] == "undecided"
    assert prep_miss["reason"] == "run_calibration_branch_config_missing_l1_or_quotas"


def test_task_2c_fast_logsumexp_and_outward_empirical_bernstein_zero_slack():
    import mpmath as mp
    from scipy.special import logsumexp

    rng = np.random.default_rng(12345)
    for arr in (
        rng.normal(0.0, 10.0, 1024),
        rng.normal(-500.0, 1.0, 128),
        rng.normal(500.0, 1.0, 128),
        np.array([-np.inf, -np.inf]),
        np.array([1.5, -np.inf]),
        np.array([0.0]),
        np.array([]),
    ):
        a = _logsumexp1d(arr)
        b = float(logsumexp(arr)) if len(arr) else -math.inf
        assert (math.isinf(a) and a == b) or abs(a - b) <= 1e-13 * max(1.0, abs(b))

    def _exact_128bit_eb(x, lo, hi, delta):
        mp.iv.prec = 128
        v = [mp.iv.mpf(float(z)) for z in x]
        m = sum(v) / len(v)
        var = sum((z - m) ** 2 for z in v) / (len(v) - 1)
        lt = mp.iv.log(4 / mp.iv.mpf(float(delta)))
        rad = mp.iv.sqrt(2 * var * lt / len(v)) + 7 * (mp.iv.mpf(float(hi)) - mp.iv.mpf(float(lo))) * lt / (3 * (len(v) - 1))
        return Interval(max(lo, _iv_float(m - rad, False)), min(hi, _iv_float(m + rad, True)))

    stress_cases = [
        ("lognormal_3000", np.clip(np.exp(rng.normal(0.0, 0.3, 3000)), math.exp(-2), math.exp(2)), math.exp(-2), math.exp(2)),
        ("constant_3000", np.full(3000, 1.234567890123456), 0.1, 10.0),
        ("tiny_var_3000", 1.0 + rng.uniform(-1e-12, 1e-12, 3000), 0.5, 1.5),
        ("zero_mean_3000", rng.uniform(-1.0, 1.0, 3000), -1.0, 1.0),
        ("bimodal_3000", np.where(rng.random(3000) < 0.01, 7.0, 0.14), 0.13, 7.4),
        ("signed_cancel_3000", np.r_[np.full(1500, 1e6), np.full(1500, -1e6)], -1e6, 1e6),
    ]
    for name, arr, lo, hi in stress_cases:
        fast = empirical_bernstein_interval(arr, lo, hi, delta=1e-6)
        exact = _exact_128bit_eb(arr, lo, hi, delta=1e-6)
        assert fast.low <= exact.low, f"Strict lo violation on {name}: {fast.low} > {exact.low}"
        assert fast.high >= exact.high, f"Strict hi violation on {name}: {fast.high} < {exact.high}"
        span = max(1.0, abs(hi - lo))
        assert (exact.low - fast.low) <= 1e-12 * span
        assert (fast.high - exact.high) <= 1e-12 * span
