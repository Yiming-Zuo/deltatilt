"""Separate information sets for the S3.2 partner and sign forecasts."""

import numpy as np
from scipy.special import softmax, logsumexp
from ..mechanism.bridge import masks, mismatch, replicas, pairings
from .ablations import zero_differences
from .calibration import fit_candidates


def proxies(outputs, steps, off24):
    strong = replicas(outputs, "test", 128)
    weak = replicas(outputs, "test", 96)
    yield "off24", off24
    for i, s in enumerate(strong):
        yield f"uncorrected-{i}", s
    for mode, i, s, d in pairings(strong, weak):
        if mode in ("matched", "cross"):
            for rule in ("C1", "C12"):
                yield f"{mode}-{rule}-{i}", s + steps[f"96-{mode}"][rule] * d


def directions(phi, h=0.4):
    if phi.ndim != 2 or phi.shape[1] != 2 or not np.isfinite(phi).all() or np.max(abs(phi)) > 1:
        raise ValueError("Two bounded directions required")
    return np.array([np.zeros(len(phi)), h * phi[:, 0], -h * phi[:, 0], h * phi[:, 1], -h * phi[:, 1]])


def before_labels(proxy_energy, log_jac_over_q, region, phi):
    # Candidate order is base, +same, -same, +cross, -cross.
    lw = log_jac_over_q - proxy_energy
    risks = [mismatch(lw, t, region)["J"] for t in directions(phi)]
    return dict(choice=int(np.argmin(risks)), J=risks)


def one_sided(log_w, baseline, phi, region, h=0.4):
    records = []
    for m in masks(region):
        p = softmax(log_w[m])
        z = log_w[m] + baseline[m]
        x = z[:, None] - z
        y = phi[m, None] - phi[m]
        records.append((0.5 * p[:, None] * p, x, y))
    A = sum(np.sum(w * x * y) / 2 for w, x, y in records)
    e = d = t = u = curvature = 0.0
    for w, x, y in records:
        c = 2 * np.sinh(x / 2) ** 2
        curvature += np.sum(w * (1 + c) * y * y) / 2
        v = w * (A * x * y < 0)
        e += np.sum(v * x * x) / 2
        d += np.sum(v * y * y) / 2
        t += np.sum(v * np.maximum(0, c - x * x / 2))
        u += np.sum(v * c * y * y) / 2
    c = np.sinh(2 * h) / (2 * h)
    k = (np.sinh(h) / h) ** 2
    eps = c * np.sqrt(2 * t * u / 3) + (c - 1) * np.sqrt(e * d)
    return dict(
        A=float(A), step=float(-np.sign(A) * h), lower=float(2 * h * (abs(A) - eps) - h * h * k * curvature)
    )


def after_single(ss, dictionary, cal, bank, phi, bank_phi):
    if cal.role != "calibration" or ss.variant != "ss" or ss.status != "ok":
        raise ValueError("Only the calibrated single-source fit is allowed")
    alpha = ss.alpha * min(1.0, 1.6 / max(1e-15, np.linalg.norm(ss.alpha, 1)))
    b = ss.features(dictionary, cal) @ alpha
    bn = ss.features(dictionary, bank) @ alpha
    lw = cal.log_f - cal.log_pre
    gradient = np.zeros(2)
    total = 0.0
    for m, n in zip(masks(cal.region), masks(bank.region)):
        v = 2 * lw[m] + b[m]
        z = -bn[n]
        moment = np.exp(logsumexp(v) + logsumexp(z) - 2 * logsumexp(lw[m]) + np.log(m.sum() / n.sum()))
        gradient += moment * (softmax(v) @ phi[m] - softmax(z) @ bank_phi[n])
        total += moment
    return dict(
        alpha=alpha.tolist(),
        slope=(gradient / total).tolist(),
        steps=(-0.4 * np.sign(gradient)).tolist(),
        bounds=[one_sided(lw, b, x, cal.region) for x in phi.T],
    )


def held_out(log_w, region, phi, bank_phi, bank_region, baseline=None, bank_baseline=None):
    b = 0 if baseline is None else baseline
    bn = 0 if bank_baseline is None else bank_baseline
    if (baseline is None) != (bank_baseline is None):
        raise ValueError("Missing reserved baseline")
    return [
        mismatch(log_w, b + t, region, bn + nt, bank_region)["J"]
        for t, nt in zip(directions(phi), directions(bank_phi))
    ]


def candidate_tilt(c, dictionary, data):
    return np.concatenate(
        [
            c.features(dictionary, data.subset(slice(i, i + 4096))) @ c.alpha
            for i in range(0, len(data.region), 4096)
        ]
    )


def joint_gain(candidate, dictionary, data, log_w, bank):
    off = zero_differences(candidate)

    def risk(c):
        return mismatch(
            log_w,
            candidate_tilt(c, dictionary, data),
            data.region,
            candidate_tilt(c, dictionary, bank),
            bank.region,
            c.k / 8,
        )["J"]

    return dict(joint=risk(candidate), off=risk(off))


def refit_risks(ss_deployed, dictionary, cal, optimization, base_mass, diagnostic, *, grid=None, fits=None):
    if len(diagnostic.region) != 65536 or np.intersect1d(diagnostic.sample_ids, cal.sample_ids).size:
        raise ValueError("Expected 65536 independent diagnostic samples")
    if not fits:
        fits, _ = fit_candidates(
            cal,
            dictionary,
            optimization,
            base_mass,
            grid=grid,
            risk_estimator="second_moment",
            variants=("same_family", "cross_family", "mv"),
        )

    def risk(c):
        if c.status != "ok":
            raise ValueError("Unresolved refit")
        quota = c.k / 8
        j = mismatch(
            diagnostic.log_f - diagnostic.log_pre,
            candidate_tilt(c, dictionary, diagnostic),
            diagnostic.region,
            quota=quota,
        )["J"]
        return j / (quota * (1 - quota))

    base = risk(ss_deployed)
    if base <= 0:
        raise ValueError("Undefined risk ratio")
    return {"baseline": base, **{k: risk(c) for k, c in fits.items() if k != "base"}}


def objective_risks(group, reference, dictionary, diagnostic):
    """Table 2 and S6.4 use a common deployed SS denominator on the independent reference."""
    from .ablations import DIAGNOSTIC_ENERGY, REFERENCE_ENERGY
    from .calibration import Candidate

    if len(diagnostic.region) != 65536 or np.count_nonzero(diagnostic.region == 0) != 32768:
        raise ValueError("Expected 32768 diagnostic observations per region")
    if reference["n_hf"] != 2048 or not reference["local_ok"]:
        raise ValueError("Independent reference unresolved")
    stats = reference["reference_result"]
    risks = dict(zip(reference["state_names"], stats["state_risks"], strict=True))
    prefix = f"g{group['group']}/"
    result = {"ss": risks[prefix + "ss"]["point"]}
    if result["ss"] <= 0:
        raise ValueError("Nonpositive deployed SS risk")
    details = group["diagnostics"]
    certs = details["constants"]["certificates"]
    for name in REFERENCE_ENERGY:
        result[name] = risks[prefix + "diagnostic/" + name]["point"]
    lw = diagnostic.log_f - diagnostic.log_pre
    p = stats["p"]
    for name in DIAGNOSTIC_ENERGY:
        c = Candidate.from_dict(details["candidates"][name])
        if c.status != "ok" or not all(certs[key]["point_gate"] for key in ("base", name)):
            raise ValueError(f"Unresolved diagnostic candidate {name}")
        t = candidate_tilt(c, dictionary, diagnostic)
        risk = 0.
        for r, take in enumerate(masks(diagnostic.region)):
            z = certs[name]["estimates"][r] / certs["base"]["estimates"][r]
            log_k = np.log(z * take.sum()) + logsumexp(2 * lw[take] + t[take]) - 2 * logsumexp(lw[take])
            risk += np.expm1(log_k) / (c.k / 8 if r == 0 else 1 - c.k / 8)
        result[name] = float((p * (1 - p)) ** 2 * risk)
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite objective comparison")
    return result
