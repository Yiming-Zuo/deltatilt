from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np

from .calibration import SearchGrid, fit_candidates


def zero_differences(candidate):
    if candidate.variant not in ("delta", "energy", "stacking") or len(candidate.alpha) != 132:
        raise ValueError("差分置零需要完整132列冻结候选")
    result = deepcopy(candidate)
    result.name = "differences_zero"
    result.alpha[-2:] = 0
    result.solver = {"operation": "zero_frozen_difference_coefficients", "refitted": False,
                     "quota_preserved": candidate.k, "production_arm": False}
    return result


def signed_stacking_tilt(phi, alpha):

    phi, alpha = np.asarray(phi), np.asarray(alpha)
    if phi.ndim != 2 or phi.shape[1] != 132 or alpha.shape != (132,):
        raise ValueError("带符号等价变换需要完整132列字典")


    views = np.column_stack((np.zeros(len(phi)), phi[:, 0], phi[:, 0]-phi[:, -2], phi[:, 0]-phi[:, -1]))
    weights = np.asarray([1-alpha[0], alpha[0]+alpha[-2]+alpha[-1], -alpha[-2], -alpha[-1]])
    return views @ weights+phi[:, 1:130] @ alpha[1:130]


DIAGNOSTIC_ENERGY = ("energy_target", "energy_target_full", "energy_at_risk_quota")
REFERENCE_ENERGY = ("energy", "energy_full", "risk_half")


def objective_controls(data, dictionary, opt_bank, base_mass, selected, *, root=None,
                       risk_estimator="second_moment", grid=None):
    """Match the risk-selected feature dictionary and reselect the energy penalty by CV."""
    if selected.status != "ok":
        raise ValueError("Risk-selected dictionary unavailable")
    full = replace(grid or SearchGrid(), quota_numerators=(4,))
    matched = replace(full, sources=(selected.source,), beta_indices=(selected.beta_index,),
                      bandwidth_indices=(selected.bandwidth_index,))
    candidates, audits = {}, {}
    for name, variant, measure, search in (
        ("energy", "energy", "q0", matched),
        ("energy_full", "energy", "q0", full),
        ("energy_target", "energy", "dft_target", matched),
        ("energy_target_full", "energy", "dft_target", full),
        ("risk_half", "delta", None, full),
    ):
        fitted, audits[name] = fit_candidates(
            data, dictionary, opt_bank, base_mass, variants=(variant,), grid=search,
            energy_measure=measure, risk_estimator=risk_estimator,
            checkpoint_path=None if root is None else root / name,
        )
        candidates[name] = replace(fitted[variant], name=name)
    candidates["energy_at_risk_quota"] = replace(
        candidates["energy"], name="energy_at_risk_quota", k=selected.k
    )
    return candidates, audits


def fit_ablations(data, dictionary, opt_bank, base_mass, main_candidates, *, energy_measure="q0",
                  checkpoint_path=None, progress=None, include_stacking_refit=True, risk_estimator="squared_diff",
                  compare_objectives=False):

    variants = ("same_family", "cross_family", "energy")+(("stacking",) if include_stacking_refit else ())
    if compare_objectives:
        variants = tuple(v for v in variants if v != "energy")
    root = None if checkpoint_path is None else Path(checkpoint_path)
    candidates, audit = fit_candidates(data, dictionary, opt_bank, base_mass, variants=variants,
                                       energy_measure=energy_measure, risk_estimator=risk_estimator,
                                       checkpoint_path=None if root is None else root/"directions",
                                       progress=progress)
    equal, equal_audit = fit_candidates(data, dictionary, opt_bank, base_mass, variants=("equal_energy",),
                                        grid=SearchGrid(sources=(4,)), risk_estimator=risk_estimator,
                                        checkpoint_path=None if root is None else root/"equal_energy",
                                        progress=progress)
    candidates.pop("base", None)
    objective_audit = {}
    if compare_objectives:
        controls, objective_audit = objective_controls(
            data, dictionary, opt_bank, base_mass, main_candidates["delta"],
            root=root, risk_estimator=risk_estimator)
        candidates.update(controls)
    elif energy_measure=="q0" and candidates["energy"].status=="ok":
        locked=deepcopy(candidates["energy"])
        locked.name="energy_at_risk_quota"
        locked.k=main_candidates["delta"].k
        candidates[locked.name]=locked
    candidates["equal_energy"] = equal["equal_energy"]
    candidates["differences_zero"] = zero_differences(main_candidates["delta"])
    return candidates, {"direction_search": audit, "objective_search": objective_audit, "equal_energy_search": equal_audit,
                        "cost_scope": "research_diagnostics_only", "production_arms": 0,
                        "energy_measure": energy_measure,
                        "energy_residual": "centered log(q_pre/f_H)",
                        "selection": "held-out energy MSE with the training-fold shared intercept"}
