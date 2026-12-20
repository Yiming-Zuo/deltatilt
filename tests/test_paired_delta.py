import numpy as np
import pytest
from scipy.stats import norm

from deltatilt.physical.mlip_control import FourSourceControl
from deltatilt.physical.paired_delta import adoption_decision, nested_reference


def test_nested_adoption_uses_selected_baseline_at_fixed_critical():
    names = ["base", "ss", "mv"]
    tail = {str(r): {k: {"pass": True} for k in ["w", *names]} for r in (0, 1)}
    covariance = np.eye(3) * 0.0025
    first = adoption_decision(names, [1.0, 0.82, 0.80], covariance, tail)
    assert first["critical"] == 1.645
    assert (first["baseline"], first["multiview"]) == ("ss", "ss")
    second = adoption_decision(names, [1.0, 1.05, 0.70], covariance, tail)
    assert (second["baseline"], second["multiview"]) == ("base", "mv")
    tail["0"]["mv"]["pass"] = False
    assert (
        adoption_decision(names, [1.0, 1.05, 0.70], covariance, tail)["multiview"]
        == "base"
    )


def test_four_source_fit_cancels_common_density_and_generalizes_to_distinct_observations():
    rng = np.random.default_rng(7)
    sources = rng.normal(size=(300, 2, 4))
    weights = [0.6, 0.25, -0.1, 0.25]
    target = sources @ weights + 12.4
    common = rng.normal(size=target.shape)
    model = FourSourceControl.fit(
        sources[:128] + common[:128, :, None], target[:128] + common[:128]
    )
    actual = model.predict(sources[128:] + common[128:, :, None])
    np.testing.assert_allclose(actual, target[128:] + common[128:], atol=1e-12)
    np.testing.assert_allclose(model.record()["coefficients"], weights, atol=1e-12)


def test_reference_four_looks_and_monotone_transform_share_one_interval():
    rng = np.random.default_rng(123)
    control = rng.uniform(0.9, 1.2, size=(2048, 2))
    target = 0.9 * control[:1024] + rng.uniform(0.02, 0.03, size=(1024, 2))
    result = nested_reference(target, control, [0.9, 0.9], rt=0.6)
    assert result["eligible"]
    assert result["critical"] == pytest.approx(norm.isf(0.05 / 8))
    assert result["risk_critical"] == pytest.approx(norm.isf(0.05 / (2 * 4 * 4 * 11)))
    lo, hi = result["p_interval"]
    expected = [-0.6 * np.log(hi / (1 - hi)), -0.6 * np.log(lo / (1 - lo))]
    np.testing.assert_allclose(result["free_energy_interval"], expected)


@pytest.mark.parametrize("missing_state", [False, True])
def test_physical_entry_uses_delta_banks_and_reference(tmp_path, monkeypatch, missing_state):
    from deltatilt.config import load_preset
    from deltatilt.examples import AnalyticSystem
    from deltatilt.physical.calibration import SearchGrid, fit_candidates
    from deltatilt.sampling import BoxSplineFlow, FlowConfig
    import deltatilt.physical_workflow as workflow

    cfg = load_preset("example")
    cfg["physical"].update(
        inference_protocol="paired_delta_v2",
        energy_measure="q0",
        reference_control="pilot_four_source",
        bank_prefixes=[1024],
        reference_normalizer_points=256,
        reference_hf_prefixes=[64, 128],
        reference_decision="joint_projected_full",
        risk_estimator="second_moment",
        extended_trajectories=True,
        ablation_variants=[],
    )
    cfg["physical"].pop("newton_steps", None)
    cfg["physical"].pop("backtracking_trials", None)
    cfg["physical"].update(solver_max_steps=1200, solver_gap_tolerance=1e-6)
    # Keep the normal entry, bank, independent validation, production and reference. Only the test grid is tiny.
    grid = SearchGrid(
        sources=(0,),
        beta_indices=(1,),
        bandwidth_indices=(1,),
        penalties=(1.0,),
        quota_numerators=(4,),
    )
    monkeypatch.setattr(
        workflow, "fit_candidates", lambda *a, **kw: fit_candidates(*a, grid=grid, **kw)
    )
    system = AnalyticSystem()
    d = system.domain
    flow = BoxSplineFlow(
        d.lower, d.upper, d.periodic, FlowConfig(layers=2, hidden=8, bins=4)
    )
    run = workflow.PhysicalWorkflow(
        cfg,
        tmp_path / "run",
        "analytic",
        d,
        flow,
        system.source_adapters,
        system.hf,
        None,
    )
    if missing_state:
        from deltatilt.delta_bank import DeltaBankManager
        evaluate = DeltaBankManager.evaluate

        def missing_ss(self, candidates, role, **kwargs):
            result = evaluate(self, candidates, role, **kwargs)
            if role == "validation_bank":
                result["certificates"]["ss"]["point_gate"] = False
            return result

        monkeypatch.setattr(DeltaBankManager, "evaluate", missing_ss)
        result = run.run()
        group = result["groups"][0]
        assert group["status"] == "unresolved"
        assert group["adoption"]["missing"] == ["ss"]
        assert group["production"] == []
        assert not (tmp_path / "run/stages/g0-production-constants.json").exists()
        return
    from deltatilt.physical.delta_reference import ReferenceMoments

    original_look = ReferenceMoments.look

    def early_pass(self, hf, **kwargs):
        stats = original_look(self, hf, **kwargs)
        stats["reference_precision_ok"] = len(hf) == 32
        return stats

    monkeypatch.setattr(ReferenceMoments, "look", early_pass)
    result = run.run()
    ref = result["reference"]
    assert [row["local_pass"] for row in ref["look_history"]] == [True, False]
    assert ref["n_hf"] == 128 and ref["status"] == "undecided"
    group = result["groups"][0]
    assert "decision" in group, group
    assert group["decision"]["critical"] == 1.645
    assert group["decision"]["estimator"] == "second_moment"
    from deltatilt.physical.reuse import PREFIXES
    for method, row in group["production"][0]["methods"].items():
        assert not row["missing_prefixes"]
        for size in PREFIXES:
            endpoint = row["endpoints"][f"prefix_{size}"]
            assert endpoint["status"] == "complete"
            estimates = row["reuse"][str(size)]
            assert set(estimates) == set("PFM")
            assert estimates["P"]["population"] == pytest.approx(endpoint["estimate"]["population"])
        assert "prefix_8192" in result["deployment_costs"]["summaries"][method]
    assert group["calibration_constants"]["method"] == "paired_delta"
    assert result["reference"]["protocol"] == "paired_delta_v2", result["reference"]
    assert result["reference"]["control"] == "pilot_four_source"


def test_missing_candidate_keeps_the_available_comparison():
    tails = {
        str(r): {n: {"pass": True} for n in ("w", "base", "mv", "ss")} for r in (0, 1)
    }
    valid_mv = adoption_decision(["base", "mv"], [1.0, 0.45], np.eye(2) * 1e-4, tails)
    assert (valid_mv["baseline"], valid_mv["multiview"]) == ("base", "mv")
    valid_ss = adoption_decision(["base", "ss"], [1.0, 0.45], np.eye(2) * 1e-4, tails)
    assert (valid_ss["baseline"], valid_ss["multiview"]) == ("ss", "ss")
    with pytest.raises(ValueError, match="Invalid adoption statistics"):
        adoption_decision(["base", "mv"], [1.0, 0.45], np.full((2, 2), np.nan), tails)


def test_panel_label_ratio_counts_one_selection_per_paired_group():
    from deltatilt.delta_molecular import delta_panel

    G = 5
    molecules = ["F1", "F2", "F3", "F4"]
    config = {
        "molecules": molecules,
        "rt_kcal_mol": 0.59616,
        "physical": {
            "groups": G,
            "production_batches": 4,
            "calibration": 256,
            "validation": 512,
        },
    }
    result = {}
    for mol in molecules:
        risks = [{"point": v} for _ in range(G) for v in (0.04, 0.025)]
        detail = {
            "p": 0.5,
            "eligible": True,
            "reference_precision_ok": True,
            "p_halfwidth": 0.0001,
            "p_interval": [0.4999, 0.5001],
            "integrals": [1.0, 1.0],
            "covariance": np.zeros((2, 2)).tolist(),
            "risk_gradients": np.zeros((2 * G, 2)).tolist(),
            "state_risks": risks,
        }
        ref = {
            "protocol": "paired_delta_v2",
            "n_hf": 512,
            "reference_result": detail,
            "state_names": [f"g{g}/{arm}" for g in range(G) for arm in ("ss", "mv")],
        }
        groups = []
        for g in range(G):
            batches = []
            for b in range(4):
                methods = {}
                for arm, err, n in (("ss", 0.012, 1024), ("mv", 0.009, 512)):
                    p = 0.5 + err * (-1) ** b
                    obs = {
                        "status": "complete",
                        "interval": {"status": "ok", "half_width": 0.08},
                        "estimate": {"population": p, "free_energy": 0.0},
                    }
                    methods[arm] = {
                        "endpoints": {
                            "equal_budget": dict(obs, n=512),
                            "equal_precision": dict(obs, n=n),
                        }
                    }
                batches.append({"methods": methods})
            groups.append({"group": g, "production": batches})
        result[mol] = {"groups": groups, "reference": ref}
    panel = delta_panel(result, config)
    assert panel["status"] == "pass"
    assert panel["ratios"]["label"]["point"] == pytest.approx(
        (768 + 512) / (768 + 1024)
    )
    assert panel["ratios"]["label"]["groups_per_molecule"] == 5
    result["F2"]["reference"]["reference_result"]["reference_precision_ok"] = False
    assert delta_panel(result, config)["status"] == "undecided"
    for item in result.values():
        item["reference"]["reference_result"].update(
            risk_tail_eligible=True, free_energy_halfwidth=0.001
        )
    config["physical"]["reference_decision"] = "joint_projected"
    certified = delta_panel(result, config)
    assert certified["status"] == "pass" and certified["reference_projection"]["pass"]
    config["physical"].update(reference_decision="joint_projected_full",
                              reference_hf_prefixes=[512, 1024, 1536, 2048])
    assert delta_panel(result, config)["status"] == "undecided"
    for item in result.values():
        item["reference"]["n_hf"] = 2048
    assert delta_panel(result, config)["status"] == "undecided"
    result["F2"]["reference"]["reference_result"]["reference_precision_ok"] = True
    assert delta_panel(result, config)["status"] == "pass"
    result["F3"]["reference"]["reference_result"]["risk_tail_eligible"] = False
    assert delta_panel(result, config)["status"] == "undecided"


def test_known_conditional_density_controls_have_unit_mean_and_propagate_masses():
    from deltatilt.physical.delta_reference import ReferenceMoments

    rng = np.random.default_rng(193)
    n = 1024
    t = np.zeros((n, 2, 3))
    z = rng.normal(size=(n, 2))
    t[:, :, 1] = 0.5 * np.tanh(z)
    t[:, :, 2] = -0.35 * np.sin(z)
    mass = 0.5 * np.exp(-t).mean(0).T
    q = np.array([0.375, 0.625])
    lp = 0.3 * np.tanh(z)
    ref = ReferenceMoments(
        lp[:128],
        lp[:128] + 0.01 * np.sin(z[:128]),
        t[:128],
        lp,
        t,
        mass,
        np.eye(6) * 1e-8,
        q,
        known_density_controls=True,
    )
    u, j = ref._unit_values(t)
    # Exact probability mass of each test atom under its conditional reference mixture.
    denom = 0.75 / mass[0].sum() + np.mean(
        0.25
        * np.exp(-t[:, :, 1:])
        * np.stack([q, 1 - q])[None, :, :]
        / mass[1:].T[None, :, :],
        axis=2,
    )
    prob = denom / denom.sum(0)
    np.testing.assert_allclose(np.sum(u * prob[:, :, None], axis=0), 1, atol=3e-14)
    key = 2
    orig = ref.masses.copy()
    dx = 1e-5
    v = []
    for sign in (-1, 1):
        ref.masses = orig.copy()
        ref.masses.flat[key] *= np.exp(sign * dx)
        v.append(ref._unit_values(t[:8])[0])
    ref.masses = orig
    np.testing.assert_allclose(
        (v[1] - v[0]) / (2 * dx), j[:8, :, :, key], atol=2e-9, rtol=1e-8
    )
    # Identical point weights need no external target labels for the unit-density identity.
    assert all(np.isfinite(x).all() for x in ref.unit_beta)


def test_planning_assurance_is_symmetric_and_does_not_relax_terminal_limits():
    from deltatilt.physical.paired_delta import choose_precision_count

    menu = [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
    args = (0.5, [0.42, 0.42], 0.5, 0.0, menu, 0.59616)
    nom = choose_precision_count(*args)
    reserved = choose_precision_count(*args, bias_assurance=True)
    assert nom["n_star"] == 384 and reserved["n_star"] >= nom["n_star"]
    assert reserved["bias_planning_allowance"] <= 0.05
    assert (
        choose_precision_count(
            0.5, [300, 300], 0.5, 0.0, menu, 0.59616, bias_assurance=True
        )["n_star"]
        is None
    )


def test_joint_reference_projection_preserves_shared_state_and_all_precision_requirements():
    from deltatilt.physical.panel_projection import projected_panel

    m, g, b = 4, 5, 4
    x = np.empty((2, m, g, b))
    y = np.zeros_like(x)
    hw = np.full_like(x, 0.08)
    for k, off in enumerate((0.012, 0.008)):
        x[k] = 0.5 + off * np.array([1.0, -1.0, 1.0, -1.0])[None, None, :]
    budgets = np.empty((2, m, g))
    budgets[0] = 1792
    budgets[1] = 1280

    def ref(var):
        return {
            "eligible": True,
            "risk_tail_eligible": True,
            "p": 0.5,
            "p_halfwidth": 0.001,
            "free_energy_halfwidth": 0.002,
            "integrals": [1.0, 1.0],
            "covariance": np.eye(2) * var,
            "state_risks": [{"point": v} for _ in range(g) for v in (0.04, 0.018)],
            "risk_gradients": np.tile([[1.0, 0.0], [0.8, 0.0]], (g, 1)),
        }

    data = [ref(1e-9) for _ in range(m)]
    out = projected_panel(data, x, x, y, hw, budgets)
    assert out["pass"] and out["signed_contrast_upper"][
        "risk_mv_minus_0.8ss"
    ] == pytest.approx(-0.014)
    assert out["reference_alpha"] + out["outer_alpha"] == pytest.approx(0.025 / 3)
    hw[1, 0] = 0.151
    assert not projected_panel(data, x, x, y, hw, budgets)["pass"]
    data[0]["risk_tail_eligible"] = False
    with pytest.raises(ValueError, match="tail"):
        projected_panel(data, x, x, y, hw, budgets)


def test_stratified_transport_preserves_mass_and_full_covariance():
    from deltatilt.physical.stratified_bank import stratified_transport_masses

    def tilt(y, r):
        return np.column_stack((np.zeros(len(y)), np.full(len(y), np.log(2))))

    masses, cov = stratified_transport_masses(
        256,
        2,
        [0.25, 0.75],
        lambda h: np.random.default_rng(211 + h),
        lambda u: u,
        lambda y: (y[:, 0] >= 0.25).astype(int),
        tilt,
        2,
    )
    np.testing.assert_allclose(masses, [[0.25, 0.75], [0.125, 0.375]], atol=1e-14)
    np.testing.assert_allclose(cov, 0.0, atol=1e-15)


def test_planning_uses_the_interval_error_rate_allocated_to_production():
    from deltatilt.physical.paired_delta import choose_precision_count

    args = (0.04, [0.48, 0.48], 0.5, 0.0, [128, 192], 0.59616)
    assert choose_precision_count(*args)["n_star"] == 128
    assert choose_precision_count(*args, interval_alpha=0.025)["n_star"] == 192


def test_validation_backup_encloses_whole_interval_keeps_raw_point_and_warning(monkeypatch):
    import deltatilt.physical.paired_delta as module
    rng=np.random.default_rng(90);r=np.repeat([0,1],64)
    original=module.weight_check
    backup=module.validation_interval_backup(rng.uniform(-.1,.1,len(r)),r,[.5,.5],0.)
    assert backup['status']=='ok'
    def warning(x):
        v=original(x);v['pass']=False;v['pareto_k']=.65;return v
    monkeypatch.setattr(module,'weight_check',warning)
    obs=rng.uniform(-.14,.14,len(r))
    result=module.deployment_delta(obs,r,[.5,.5],0.,alpha=.025,validation_backup=backup)
    est=-.59616*np.log(np.exp(obs[r==0]).mean()/np.exp(obs[r==1]).mean())
    assert result['method']=='validation_interval_enclosed' and not result['production_tail_pass']
    assert result['free_energy']['low'] <= est <= result['free_energy']['high']
    assert result['half_width']==pytest.approx((result['free_energy']['high']-result['free_energy']['low'])/2)
    assert result['free_energy']['low']<=backup['free_energy']['low']+1e-13 and result['free_energy']['high']>=backup['free_energy']['high']-1e-13
    assert module.deployment_delta(obs,r,[.5,.5],0.,alpha=.05,validation_backup=backup)['status']=='undecided'
    bad=obs.copy();bad[0]=np.nan
    assert module.deployment_delta(bad,r,[.5,.5],0.,alpha=.025,validation_backup=backup)['status']=='undecided'


def test_squared_diff_validation_se_matches_point_mass_perturbation():
    from deltatilt.physical.paired_delta import cluster_cov, validation

    rng = np.random.default_rng(20261213)
    n_val = 48
    region = np.repeat([0, 1], n_val // 2)
    log_w = rng.normal(0.0, 0.25, size=n_val)
    names = ["base", "ss", "mv"]
    tilts = np.vstack(
        [
            np.zeros(n_val),
            0.35 * rng.normal(size=n_val),
            0.45 * rng.normal(size=n_val),
        ]
    )
    quotas = np.array([0.5, 0.375, 0.625])

    # Include antithetic bank pairs and invalid proposals (-1) to test bank gradient propagation.
    n_pairs = 40
    bank_pair_ids = np.repeat(np.arange(n_pairs), 2)
    bank_region = rng.choice([-1, 0, 1], size=2 * n_pairs, p=[0.1, 0.45, 0.45])
    bank_region[:4] = [0, 0, 1, 1]
    bank_tilts = np.vstack(
        [
            np.zeros(2 * n_pairs),
            0.35 * rng.normal(size=2 * n_pairs),
            0.45 * rng.normal(size=2 * n_pairs),
        ]
    )

    def eval_estimates(val_weights, bank_weights, estimator):
        est = np.zeros(len(names))
        for r in (0, 1):
            take = region == r
            cheap = bank_region == r
            k = quotas if r == 0 else 1.0 - quotas
            pw = val_weights[take] / val_weights[take].sum()
            pb = bank_weights[cheap] / bank_weights[cheap].sum()
            raw_w = np.exp(log_w[take] - np.max(log_w[take]))
            w = raw_w / np.sum(pw * raw_w)
            t = tilts[:, take]
            z = np.exp(-bank_tilts[:, cheap]) @ pb
            v = w[None, :] ** 2 * np.exp(t)
            moment = z * (v @ pw)
            if estimator == "squared_diff":
                s = np.exp(-t) / z[:, None]
                est += (((w[None, :] - s) ** 2 / s) @ pw) / k
            else:
                est += (moment - 1.0) / k
        return est

    eps = 1e-6
    for estimator in ("squared_diff", "second_moment"):
        out = validation(
            region,
            log_w,
            tilts,
            quotas,
            bank_region,
            bank_tilts,
            names,
            bank_pair_ids=bank_pair_ids,
            estimator=estimator,
        )
        assert out["estimator"] == estimator

        cov_num = np.zeros((len(names), len(names)))
        for r in (0, 1):
            idx = np.flatnonzero(region == r)
            n_r = len(idx)
            phi_num = np.zeros((n_r, len(names)))
            base_vw = np.ones(n_val)
            base_bw = np.ones(2 * n_pairs)
            for pos, i in enumerate(idx):
                vp = base_vw.copy()
                vm = base_vw.copy()
                vp[i] += eps * n_r
                vm[i] -= eps * n_r
                phi_num[pos] = (
                    eval_estimates(vp, base_bw, estimator)
                    - eval_estimates(vm, base_bw, estimator)
                ) / (2.0 * eps)
            cov_num += cluster_cov(phi_num / n_r)

        bank_num = np.zeros((2 * n_pairs, len(names)))
        base_vw = np.ones(n_val)
        base_bw = np.ones(2 * n_pairs)
        for r in (0, 1):
            idx = np.flatnonzero(bank_region == r)
            n_b = len(idx)
            for b in idx:
                bp = base_bw.copy()
                bm = base_bw.copy()
                bp[b] += eps * n_b
                bm[b] -= eps * n_b
                bank_num[b] = (
                    eval_estimates(base_vw, bp, estimator)
                    - eval_estimates(base_vw, bm, estimator)
                ) / (2.0 * eps * n_b)
        cov_num += cluster_cov(bank_num, bank_pair_ids)

        d_ss = np.array([-0.95, 1.0, 0.0])
        expected_se_ss = float(np.sqrt(max(0.0, float(d_ss @ cov_num @ d_ss))))
        assert out["comparisons"]["ss_vs_base"]["se"] == pytest.approx(
            expected_se_ss, abs=1e-8
        )
        base_idx = names.index(out["baseline"])
        d_mv = np.zeros(len(names))
        d_mv[2] = 1.0
        d_mv[base_idx] = -0.95
        expected_se_mv = float(np.sqrt(max(0.0, float(d_mv @ cov_num @ d_mv))))
        assert out["comparisons"]["mv_vs_selected"]["se"] == pytest.approx(
            expected_se_mv, abs=1e-8
        )


def test_squared_diff_estimator_is_nonnegative_and_cancels_bank_noise_at_zero_mismatch():
    from deltatilt.physical.calibration import stratified_empirical_risk
    from deltatilt.physical.paired_delta import validation

    rng = np.random.default_rng(77)
    n_val = 64
    region = np.repeat([0, 1], n_val // 2)
    t_exact = rng.uniform(-0.3, 0.3, size=n_val)
    # Choose log_w = -t_exact so w_i == s_i identically in both strata when z matches.
    bank_region = np.repeat([0, 1], 32)
    bank_t = np.concatenate(
        [
            np.repeat(t_exact[:32], 1),
            np.repeat(t_exact[32:], 1),
        ]
    )
    # Exact match: w == s_exact, so squared-difference risk is identically 0 and bank gradient (m - s_mean) == 0.
    out_sq = validation(
        region,
        -t_exact,
        np.vstack([np.zeros(n_val), t_exact, t_exact]),
        np.array([0.5, 0.5, 0.5]),
        bank_region,
        np.vstack([np.zeros(64), bank_t, bank_t]),
        ["base", "ss", "mv"],
        estimator="squared_diff",
    )
    out_sm = validation(
        region,
        -t_exact,
        np.vstack([np.zeros(n_val), t_exact, t_exact]),
        np.array([0.5, 0.5, 0.5]),
        bank_region,
        np.vstack([np.zeros(64), bank_t, bank_t]),
        ["base", "ss", "mv"],
        estimator="second_moment",
    )
    assert out_sq["comparisons"]["mv_vs_ss"]["point"] == pytest.approx(0.0, abs=1e-14)
    assert out_sq["comparisons"]["mv_vs_ss"]["se"] == pytest.approx(0.0, abs=1e-14)
    assert out_sq["comparisons"]["ss_vs_base"]["se"] < out_sm["comparisons"]["ss_vs_base"]["se"]

    # Calibration CV risk: squared_diff stays nonnegative even when second_moment is negative.
    phi = np.array([[-0.5], [-0.5], [-0.5], [-0.5]])
    reg = np.array([0, 0, 1, 1])
    log_w = np.array([0.0, 0.0, 0.0, 0.0])
    bank_phi = np.array([[0.8], [0.8], [0.8], [0.8]])
    alpha = np.array([1.0])
    assert stratified_empirical_risk(phi, reg, log_w, bank_phi, reg, alpha, 4, estimator="second_moment") < 0.0
    assert stratified_empirical_risk(phi, reg, log_w, bank_phi, reg, alpha, 4, estimator="squared_diff") >= 0.0

    with pytest.raises(ValueError, match="Unknown validation risk estimator"):
        validation(
            region,
            -t_exact,
            np.zeros((2, n_val)),
            np.array([0.5, 0.5]),
            bank_region,
            np.zeros((2, 64)),
            ["base", "ss"],
            estimator="invalid",
        )
    with pytest.raises(ValueError, match="未知风险估计量"):
        stratified_empirical_risk(phi, reg, log_w, bank_phi, reg, alpha, 4, estimator="invalid")


def test_paper_planning_uses_bias_reserve_and_extended_menu():
    from deltatilt.config import load_preset
    from deltatilt.physical.paired_delta import bias_planning_factor, choose_precision_count

    settings = load_preset("physical")["physical"]
    assert bias_planning_factor(5, 4, 4) == pytest.approx(2.648, abs=0.0005)
    assert settings["use_validation_interval_backup"] and settings["reference_decision"] == "joint_projected_full"
    assert settings["planning_limits"] == {"halfwidth_limit": 0.078, "bias_limit": 0.0365}
    for chi, expected in [(0.001, 512), (1, 8192), (1.5, 12288), (2, None)]:
        plan = choose_precision_count(
            0.5, [chi, chi], 0.5, 0.0, settings["n_star_menu"], 0.59616,
            bias_assurance=settings["planning_bias_assurance"], interval_alpha=0.025,
            **settings["planning_limits"],
        )
        assert plan["n_star"] == expected


def test_deployment_distinguishes_missing_bounds_from_screen_failures():
    from deltatilt.physical.paired_delta import deployment_decision
    r = np.arange(32) % 2
    t = np.zeros((3,len(r)))
    names = ["base","ss","mv"]
    def decide(n=3):
        return deployment_decision(r,np.linspace(-.2,.2,len(r)),t[:n],[.5]*n,r,t[:n],names[:n])
    assert decide(2)["status"] == "unresolved"
    result = decide()
    assert result["status"] == "ok"
    assert result["baseline"] == result["multiview"] == "base"
    assert not result["comparisons"]["ss_vs_base"]["eligible"]
    t[2,0] = np.nan
    assert decide()["reason"] == "bound_unavailable"
