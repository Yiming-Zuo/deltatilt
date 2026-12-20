from copy import deepcopy
import json
from pathlib import Path
import time
import numpy as np

from .banks import BankManager
from .physical.ablations import DIAGNOSTIC_ENERGY, fit_ablations, signed_stacking_tilt
from .runtime import atomic_json, json_value


def run_diagnostics(calibration, dictionary, opt_bank, base_mass, main_candidates, base, queries,
                    out, settings, seed, code, group, boxes, progress=None):

    if calibration.role != "calibration" or opt_bank.role != "optimization_bank":
        raise ValueError("诊断拟合须复用同一 C 与原优化 bank")
    if not {"base", "ss", "delta"}.issubset(main_candidates):
        raise ValueError("诊断必须保留三个冻结候选，包含未采用的 delta")
    measure = settings.get("energy_measure")
    if measure not in ("q0","dft_target"):
        raise ValueError("energy-fitting 需要有效的显式拟合测度")
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda message: None)
    started = time.perf_counter()
    diagnostic, audit = fit_ablations(
        calibration, dictionary, opt_bank, base_mass, main_candidates, energy_measure=measure,
        compare_objectives=settings.get("inference_protocol") == "paired_delta_v2",
        risk_estimator=settings.get("risk_estimator", "squared_diff"),
        checkpoint_path=destination/"search", include_stacking_refit=True,
        progress=lambda variant, index, total: progress(f"diagnostic {variant} {index}/{total}") if index % 50 == 0 or index == total else None)
    candidates = {name: deepcopy(value) for name, value in main_candidates.items()}
    candidates.update(diagnostic)
    metadata = {}
    for name, candidate in candidates.items():
        metadata[name] = {"role": "frozen_candidate_reference_diagnostic", "production_arm": False,
                          "adoption_filter": False, "quota_k": candidate.k,
                          "refitted": name in ("same_family", "cross_family", "energy", "energy_full", "energy_target",
                                               "energy_target_full", "risk_half", "equal_energy", "stacking"),
                          "denominator_candidate": "deployed_ss_on_reference",
                          "evaluation": "diagnostic" if name in DIAGNOSTIC_ENERGY else "reference",
                          "energy_measure": ("dft_target" if name.startswith("energy_target") else measure)
                                            if candidate.variant == "energy" else None,
                          "candidate_status": candidate.status, "reference_evaluable": candidate.status == "ok"}

    equivalence = {"status": "unresolved"}
    if candidates["delta"].status == "ok" and candidates["stacking"].status == "ok":
        delta_arm = candidates["delta"]
        phi = delta_arm.features(dictionary, calibration)
        direct, stacking = phi @ delta_arm.alpha, signed_stacking_tilt(phi, delta_arm.alpha)
        residual = float(np.max(np.abs(direct-stacking), initial=0))
        trained = candidates["stacking"]
        trained_tilt = trained.features(dictionary, calibration) @ trained.alpha
        selected_equal = (delta_arm.source, delta_arm.beta_index, delta_arm.bandwidth_index, delta_arm.rho, delta_arm.k) == (
            trained.source, trained.beta_index, trained.bandwidth_index, trained.rho, trained.k)
        trained_error = float(np.max(np.abs(direct-trained_tilt), initial=0))
        equivalence = {"status": "ok" if residual <= 1e-12 and trained_error <= 1e-10 and selected_equal else "failed",
                       "reparameterization_max_abs_error": residual, "independent_refit_max_tilt_error": trained_error,
                       "selected_grid_equal": selected_equal, "l1_domain_and_geometric_penalty_pulled_back": True}
        if equivalence["status"] != "ok":

            metadata["stacking"]["equivalence_check"] = "failed"

    bank_settings = {"looks": settings["bank_prefixes"], "dictionary_size": settings["dictionary_points"],
                     "chunk_pairs": min(8192, settings["bank_prefixes"][0]//4),
                     "delta": settings["inference"]["constant_delta"]/(4*5*9),
                     "point_tolerance": settings["constant_point_tolerance"]}

    def source_query(y, ids=None, role=None, required=(0, 1, 2, 3)):
        return queries.source_query(y, ids, "research_diagnostics_sources", required)

    if settings.get("inference_protocol")=="paired_delta_v2":
        from .delta_bank import DeltaBankManager
        manager = DeltaBankManager(base,destination/"banks",seed,code,group,bank_settings,None,source_query)
    else:
        manager = BankManager(base, destination/"banks", seed, code, group, bank_settings, boxes, source_query)
    dictionary_path = destination/"banks"/"dictionary.json"
    frozen_dictionary = json_value(dictionary.to_dict())
    if dictionary_path.exists() and json.loads(dictionary_path.read_text(encoding="utf-8")) != frozen_dictionary:
        raise ValueError("诊断不能改变已冻结的主方法字典")
    if not dictionary_path.exists():
        atomic_json(dictionary_path, frozen_dictionary)
    manager.dictionary = dictionary

    evaluable = {name: candidate for name, candidate in candidates.items() if candidate.status == "ok"}
    constants = manager.evaluate(evaluable, "production_bank", batch=7)
    audit.update(cost_scope="research_diagnostics_only", production_arms=0,
                 independent_constant_stream={"role": "production_bank", "batch": 7,
                                              "scientific_role": "diagnostic_bank", "shared_with_production": False},
                 actual_diagnostic_wall_seconds=time.perf_counter()-started)
    result = {"candidates": {name: candidate.to_dict() for name, candidate in candidates.items()},
              "constants": constants, "audit": audit, "metadata": metadata, "stacking_equivalence": equivalence,
              "status": "complete" if all(c.status == "ok" for c in candidates.values()) else "partially_unresolved",
              "query_roles": {"fitting": "original_calibration", "normalization": "independent_diagnostic_bank", "risk": "per_candidate_evaluation_in_metadata"}}
    atomic_json(destination/"diagnostics.json", result)
    return json_value(result)
