import numpy as np
import pytest

from deltatilt.physical.calibration import CalibrationData, Candidate, SearchGrid, fit_candidates
from deltatilt.physical.dictionary import Dictionary


def _inputs():
    rng = np.random.default_rng(55)
    U = rng.uniform(-1, 1, (160, 2))
    sources = lambda y: np.column_stack((y[:, 0], y[:, 1], y[:, 0]+y[:, 1], y[:, 0]-y[:, 1]))
    dictionary = Dictionary.fit(U, sources(U), np.zeros(len(U)), np.zeros(len(U)), [[-1, 1], [-1, 1]], [False, False])
    y = np.r_[np.tile([-.3, .2], (8, 1)), np.tile([.3, .2], (8, 1))]
    data = CalibrationData(y, (y[:, 0] > 0).astype(int), -y[:, 1]**2, np.zeros(16), np.zeros(16), sources(y), np.arange(16), "calibration")
    bank = CalibrationData(y, data.region, data.log_f, data.log_pre, data.log_jac, data.source_u, np.arange(16)+1000, "optimization_bank")
    return dictionary, data, bank


def test_auxiliary_energy_and_equal_source_fit_use_real_solver(tmp_path):
    dictionary, data, bank = _inputs()

    energy_grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(.1,), quota_numerators=(4,))
    energy, audit = fit_candidates(data, dictionary, bank, [.5, .5], variants=("energy",), grid=energy_grid,
                                   energy_measure="dft_target", checkpoint_path=tmp_path/"energy")
    assert energy["energy"].status == "ok" and audit["attempted_fits"] == 5
    equal_grid = SearchGrid(sources=(4,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(.1,), quota_numerators=(4,))
    equal, audit = fit_candidates(data, dictionary, bank, [.5, .5], variants=("equal_energy",), grid=equal_grid,
                                  checkpoint_path=tmp_path/"equal")
    assert equal["equal_energy"].source == 4 and equal["equal_energy"].required_sources() == (0, 1, 2, 3)
    full = equal["equal_energy"].features(dictionary, data)
    partial = equal["equal_energy"].features_partial(dictionary, data.y, {j: data.source_u[:, j] for j in range(4)}, data.log_pre, data.log_jac, data.region)
    np.testing.assert_allclose(full, partial)
    with pytest.raises(ValueError, match="dft_target"):
        fit_candidates(data, dictionary, bank, [.5, .5], variants=("energy",), grid=energy_grid)


def test_diagnostics_role_guard_prevents_validation_refit():
    from deltatilt.diagnostics_workflow import run_diagnostics
    dictionary, data, bank = _inputs()
    data.role = "validation"
    with pytest.raises(ValueError, match="同一 C"):
        run_diagnostics(data, dictionary, bank, [.5, .5], {}, None, None, "unused", {}, 1, 1, 1, None)


def test_failed_grid_items_remain_unresolved_without_weight_clipping(tmp_path):
    dictionary, data, bank = _inputs()
    data.log_f = data.log_f.copy()
    data.log_f[0] = -10000
    grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(.1,), quota_numerators=(4,))
    candidates, audit = fit_candidates(data, dictionary, bank, [.5, .5], variants=("ss", "delta"), grid=grid,
                                       checkpoint_path=tmp_path/"failed")
    assert candidates["ss"].status == "undecided_all_grid_items_failed"
    assert candidates["delta"].status == "undecided_all_grid_items_failed"
    assert len(audit["failures"]) == 6
    assert candidates["delta"].alpha.shape == (132,)
    replay, resumed = fit_candidates(data, dictionary, bank, [.5, .5], variants=("ss", "delta"), grid=grid,
                                      checkpoint_path=tmp_path/"failed")
    assert resumed["executed_fits"] == 0 and replay["delta"].status == candidates["delta"].status


def test_target_energy_fold_normalization_and_shared_intercept():
    from deltatilt.physical.calibration import energy_log_weights, EnergyObjective
    region = np.array([0, 0, 1, 1])
    lw = np.log([1., 3., 40., 40.])
    w = energy_log_weights(lw, region, [.2, .8], "dft_target")
    np.testing.assert_allclose(np.exp(w), [.125,.375,.25,.25])
    np.testing.assert_allclose(energy_log_weights(lw+region*300, region, [.9,.1], "dft_target"), w)
    obj = EnergyObjective(np.zeros((4,132)), np.array([1.,1.,-1.,-1.]), w, 0.)
    assert obj.evaluate(np.zeros(132), derivatives=False) == pytest.approx(1.)


def test_matched_and_full_energy_controls():
    from deltatilt.physical.ablations import objective_controls
    from deltatilt.physical.calibration import folds_by_region
    dictionary, data, bank = _inputs()
    data.log_f[:] = np.linspace(-2, 2, 16)
    grid = SearchGrid((0,1), (1,), (1,), (.1,), (4,))
    selected = Candidate("delta", np.zeros(132), source=1, k=3, variant="delta")
    fits, audits = objective_controls(data,dictionary,bank,[.2,.8],selected,grid=grid)
    assert fits["energy_at_risk_quota"].k == 3
    assert all(fits[k].k == 4 for k in audits)
    assert fits["energy"].source == fits["energy_target"].source == 1
    assert audits["energy_target_full"]["grid_size"] == 2
    target = fits["energy_target"]
    assert target.status == "ok"
    phi = target.features(dictionary,data)
    folds = folds_by_region(data.region,data.sample_ids)
    errors = []
    for f, alpha in enumerate(target.fold_alpha):
        residual = data.log_pre-data.log_f-phi@alpha
        def mean(values, subset):
            return np.mean([np.average(values[m], weights=np.exp(data.log_f[m]))
                            for m in (subset & (data.region==r) for r in (0,1))])
        intercept = mean(residual,folds!=f)
        errors.append(mean((residual-intercept)**2,folds==f))
    assert target.score == pytest.approx(np.mean(errors))
