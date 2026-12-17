"""Regional estimators and paired label budgets (main text §§3.4, 4.5)."""

import numpy as np
from scipy.special import expit, logsumexp
from .calibration import folds_by_region
from .paired_delta import choose_precision_count, weight_check


def summarize(log_i, rt=0.59616):
    if np.shape(log_i) != (2,) or not np.isfinite(log_i).all():
        raise ValueError("Two finite regional log integrals required")
    gap = float(log_i[0] - log_i[1])
    return dict(log_integrals=list(map(float, log_i)), population=float(expit(gap)), free_energy=-rt * gap)


def estimates(early, production, base_mass, mass, rt=0.59616):
    """Each block contains region, log(f/q_pre), and phi @ alpha, in acquisition order."""
    blocks = []
    for region, weight, tilt in (early, production):
        r, w, t = map(np.asarray, (region, weight, tilt))
        if (
            r.ndim != 1
            or w.shape != r.shape
            or t.shape != r.shape
            or set(r) != {0, 1}
            or not np.isfinite([w, t]).all()
        ):
            raise ValueError("Incomplete stratified sample")
        blocks.append([(w[r == i], t[r == i]) for i in (0, 1)])
    if np.shape([base_mass, mass]) != (2, 2) or np.min([base_mass, mass]) <= 0:
        raise ValueError("Nonpositive regional mass")
    N = len(production[0])
    logs = {name: [] for name in "PFM"}
    for i, ((w0, t0), (w, t)) in enumerate(zip(*blocks)):
        n0, n = len(w0), len(w)
        a, b = np.log(base_mass[i]), np.log(mass[i])
        lp = logsumexp(w + t) + b - np.log(n)
        logs["P"].append(lp)
        # Fixed weight uses N/2 even when the deployed quota is asymmetric.
        logs["F"].append(np.logaddexp(logsumexp(w0) + a, lp + np.log(N / 2)) - np.log(n0 + N / 2))
        denominator = np.logaddexp(np.log(n0) - a, np.log(n) - b - np.r_[t0, t])
        logs["M"].append(logsumexp(np.r_[w0, w] - denominator))
    return {name: summarize(values, rt) for name, values in logs.items()}


def crossfit_plan(candidate, data, dictionary, cert, base_mass, settings, rt):
    """Pool out-of-fold second moments with each fold's own normalizer."""
    if candidate.name != "base" and len(candidate.fold_alpha) != 4:
        raise ValueError("Four held-out predictions required")
    folds = folds_by_region(data.region, data.sample_ids)
    phi = candidate.features(dictionary, data)
    ratios = np.asarray(cert["fold_masses"]) / np.asarray(base_mass)
    tilts = np.zeros(len(folds))
    for f, alpha in enumerate(candidate.fold_alpha):
        tilts[folds == f] = phi[folds == f] @ alpha
    chi = []
    log_i = []
    for r in (0, 1):
        take = data.region == r
        lw = (data.log_f - data.log_pre)[take]
        w = np.exp(lw - lw.max())
        m = w * w * np.exp(tilts[take]) * ratios[folds[take], r]
        if not weight_check(w)["pass"] or not weight_check(m)["pass"]:
            return {"status": "planning_tail_unresolved", "n_star": None}
        chi.append(max(0.0, m.mean() / w.mean() ** 2 - 1))
        log_i.append(np.log(base_mass[r]) + logsumexp(lw) - np.log(len(w)))
    return choose_precision_count(
        expit(log_i[0] - log_i[1]),
        chi,
        candidate.k / 8,
        cert["log_ratio_variance"],
        settings["n_star_menu"],
        rt,
        bias_assurance=settings["planning_bias_assurance"],
        interval_alpha=0.025,
        groups=settings["groups"],
        batches=settings["production_batches"],
        **settings["planning_limits"],
    )


def equal_error(labels, mse, target):
    """First downward crossing. Never extrapolate beyond the observed prefixes."""
    x, y = np.asarray(labels, float), np.asarray(mse, float)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or not len(x)
        or np.any(np.diff(x) <= 0)
        or not np.isfinite([x, y]).all()
        or np.min([x, y]) <= 0
        or not np.isfinite(target)
        or target <= 0
    ):
        raise ValueError("Need increasing budgets and positive finite MSE")
    for j, value in enumerate(y):
        if value <= target:
            if j == 0:
                return {"labels": float(x[0]), "bound": "equal" if value == target else "upper"}
            fraction = np.log(target / y[j - 1]) / np.log(value / y[j - 1])
            return {"labels": float(x[j - 1] * (x[j] / x[j - 1]) ** fraction), "bound": "equal"}
    return {"labels": float(x[-1]), "bound": "lower"}


def panel_curves(results):
    """All paired deployments, with no complete-case selection."""
    if set(results) != {"F1", "F2", "F3", "F4"}:
        raise ValueError("Four confirmation systems required")
    curves = {}
    for method in ("ss", "mv"):
        for estimator in ("P", "M"):
            rows = []
            for mol in results.values():
                target = mol["reference"]["reference_result"]["p"]
                groups = mol["groups"]
                if len(groups) != 5 or any(len(g["production"]) != 4 for g in groups):
                    raise ValueError("Expected five groups of four batches")
                for g in groups:
                    for b in g["production"]:
                        curve = b["methods"][method]["reuse"]
                        rows.append(
                            [(curve[str(n)][estimator]["population"] - target) ** 2 for n in PREFIXES]
                        )
            curves[method, estimator] = np.mean(rows, axis=0)
    budgets = np.array(PREFIXES) + 768
    output = {}
    for e in ("P", "M"):
        matches = []
        for i, target in enumerate(curves["mv", e]):
            match = equal_error(budgets, curves["ss", e], target)
            match["label_ratio"] = float(budgets[i] / match["labels"])
            ratios = []
            for mol in results.values():
                summary = mol.get("deployment_costs", {}).get("summaries", {})
                times = [
                    [
                        summary.get(m, {}).get(f"prefix_{n}", {}).get("mean_incremental_seconds")
                        for n in PREFIXES
                    ]
                    for m in ("ss", "mv")
                ]
                if match["bound"] == "equal" and all(t is not None and t > 0 for row in times for t in row):
                    ratios.append(times[1][i] / np.interp(match["labels"], budgets, times[0]))
            match["incremental_time_ratio"] = (
                float(np.exp(np.mean(np.log(ratios)))) if len(ratios) == 4 else None
            )
            matches.append(match)
        output[e] = dict(
            labels=budgets.tolist(),
            ss=curves["ss", e].tolist(),
            delta=curves["mv", e].tolist(),
            ss_at_delta=matches,
        )
    return output


PREFIXES = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192)


def crossfit_summary(results):
    """One selection per group, four independent production batches per selection."""
    if set(results) != {"F1", "F2", "F3", "F4"}:
        raise ValueError("Incomplete confirmation panel")
    report = {}
    for method in ("ss", "mv"):
        counts = []
        errors = {"P": [], "M": []}
        for molecule in results.values():
            groups = molecule["groups"]
            if len(groups) != 5:
                raise ValueError("Incomplete calibration groups")
            target = molecule["reference"]["reference_result"]["p"]
            for group in groups:
                rows = [batch["methods"][method] for batch in group["production"]]
                if len(rows) != 4 or len({row["n_star_cf"] for row in rows}) != 1:
                    raise ValueError("One frozen count required across all four batches")
                n = rows[0]["n_star_cf"]
                if n is None or any(str(n) not in row["reuse"] for row in rows):
                    return {"status": "unresolved", "method": method}
                counts.append(n)
                for e in errors:
                    errors[e].extend((row["reuse"][str(n)][e]["population"] - target) ** 2 for row in rows)
        report[method] = dict(
            mean_labels=768 + float(np.mean(counts)), mse={e: float(np.mean(v)) for e, v in errors.items()}
        )
    report["label_ratio"] = report["mv"]["mean_labels"] / report["ss"]["mean_labels"]
    return dict(status="complete", **report)
