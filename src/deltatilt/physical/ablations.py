from copy import deepcopy
from pathlib import Path
import numpy as np

from .calibration import SearchGrid, fit_candidates


def zero_differences(candidate):
    if candidate.variant not in ("mv", "energy", "stacking") or len(candidate.alpha) != 132:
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


def fit_ablations(data, dictionary, opt_bank, base_mass, main_candidates, *, energy_measure="q0",
                  checkpoint_path=None, progress=None, include_stacking_refit=True, risk_estimator="squared_diff"):

    variants = ("same_family", "cross_family", "energy")+(("stacking",) if include_stacking_refit else ())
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
    if energy_measure=="q0" and candidates["energy"].status=="ok":
        locked=deepcopy(candidates["energy"])
        locked.name="energy_at_risk_quota"
        locked.k=main_candidates["mv"].k
        candidates[locked.name]=locked
    candidates["equal_energy"] = equal["equal_energy"]
    candidates["differences_zero"] = zero_differences(main_candidates["mv"])
    return candidates, {"direction_search": audit, "equal_energy_search": equal_audit,
                        "cost_scope": "research_diagnostics_only", "production_arms": 0,
                        "energy_measure": energy_measure,
                        "energy_residual": "centered log(q_pre/f_H)",
                        "selection": ("energy CV under q0; half and matched risk quota" if energy_measure=="q0"
                                      else "legacy target-weighted fit with held-out risk selection")}
