"""First-order reference projection for a fixed finite molecular panel.

Confidence is split prospectively between a simultaneous region for each molecule's
reference and the sampling uncertainty of its independent groups. The caller supplies
the actual adopted states, all production groups and their common reference.
"""

from itertools import product
import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2, t


def reference_region(ref, n_groups, physical_alpha, n_molecules, looks=4):
    if not ref.get("eligible") or not ref.get("risk_tail_eligible"):
        raise ValueError("Population or primary risk tail diagnostics failed")
    if ref["p_halfwidth"] > 0.005 or ref["free_energy_halfwidth"] > 0.02:
        raise ValueError("Local reference precision failed")
    cov = np.asarray(ref["covariance"], float)
    iv = np.asarray(ref["integrals"], float)
    if min(iv[:2]) <= 0 or not np.isfinite(cov).all():
        raise ValueError("Invalid reference moments")
    # Delta ellipsoid for (log odds, V_SS, V_MV, ...); retaining all dimensions is conservative for identical states.
    radius = np.sqrt(
        chi2.isf(0.1 * physical_alpha / (n_molecules * looks), 1 + 2 * n_groups)
    )
    grad = np.zeros(len(iv))
    grad[:2] = [1 / iv[0], -1 / iv[1]]
    sd = np.sqrt(max(0.0, float(grad @ cov @ grad)))
    lo, hi = expit(logit(ref["p"]) + np.array([-1.0, 1.0]) * radius * sd)
    jac = np.asarray(ref["risk_gradients"][: 2 * n_groups], float)
    value = np.array([r["point"] for r in ref["state_risks"][: 2 * n_groups]], float)
    if (
        jac.shape != (2 * n_groups, len(iv))
        or not np.isfinite(jac).all()
        or np.any(value <= 0)
    ):
        raise ValueError("Invalid primary risk geometry")
    d = jac[1::2] - 0.8 * jac[0::2]
    dc = d @ cov @ d.T
    denom_grad = jac[0::2].mean(0)
    denom_lower = float(
        value[0::2].mean() - radius * np.sqrt(max(0.0, denom_grad @ cov @ denom_grad))
    )
    return (
        (lo, hi),
        value[1::2] - 0.8 * value[0::2],
        0.5 * (dc + dc.T),
        radius,
        denom_lower,
    )


def paired_group_se(x):
    m, g = x.shape
    return float(np.sqrt(x.var(axis=1, ddof=1).sum() / (g * m * m)))


def projected_panel(
    refs, fixed, selected, free, halfwidth, labels, *, rt=0.59616, alpha=0.025 / 3
):
    """Arrays past 'refs' have axes (arm, molecule, group, batch); labels omit the batch axis."""
    fixed, selected, free, halfwidth, labels = map(
        lambda x: np.asarray(x, float), (fixed, selected, free, halfwidth, labels)
    )
    if fixed.ndim != 4 or fixed.shape[0] != 2 or min(fixed.shape[1:]) < 1:
        raise ValueError("Invalid physical panel shape")
    _, m, g, _ = fixed.shape
    if (
        g < 2
        or len(refs) != m
        or any(x.shape != fixed.shape for x in (selected, free, halfwidth))
        or labels.shape != (2, m, g)
    ):
        raise ValueError("Complete paired independent groups are required")
    if any(
        not np.isfinite(x).all() for x in (fixed, selected, free, halfwidth, labels)
    ) or np.any(labels <= 0):
        raise ValueError("Invalid or missing production endpoint")
    outer_alpha = 0.9 * alpha
    z = t.isf(outer_alpha, g - 1)
    zs = t.isf(outer_alpha / (2 * m), g - 1)
    regions = []
    dmean = []
    se_norms = []
    denom = []
    H = np.eye(g) - np.ones((g, g)) / g
    u = np.full(g, 1 / g)
    for ref in refs:
        interval, d, C, radius, lower = reference_region(ref, g, alpha, m)
        regions.append(interval)
        denom.append(lower)
        dmean.append(float(d.mean() + radius * np.sqrt(max(0.0, u @ C @ u))))
        largest = np.linalg.eigvalsh(H @ C @ H)[-1]
        se_norms.append(
            float(np.linalg.norm(H @ d) + radius * np.sqrt(max(0.0, largest)))
        )
    risk_bound = float(
        np.mean(dmean) + z * np.linalg.norm(se_norms) / (m * np.sqrt(g * (g - 1)))
    )
    # At the threshold 1, the common p² cancels in the paired MSE difference.
    # Absolute arm MSE is convex quadratic and group-centered differences are affine in p.
    mse_bound = -np.inf
    absolute = np.zeros(2)
    bias = np.zeros(2)
    from .paired_delta import panel_ratio
    for corner in product(*regions):
        p = np.array(corner)[None, :, None, None]
        group = ((fixed - p) ** 2).mean(3)
        mse_bound = max(mse_bound, float(panel_ratio(group[1], group[0], alpha=outer_alpha)["upper"] - 1.0))
        gm = ((selected - p) ** 2).mean(3)
        f = -rt * np.log(p / (1 - p))
        bg = (free - f).mean(3)
        for k in (0, 1):
            absolute[k] = max(
                absolute[k], float(gm[k].mean() + z * paired_group_se(gm[k]))
            )
            ub = np.abs(bg[k].mean(1)) + zs * np.sqrt(bg[k].var(1, ddof=1) / g)
            bias[k] = max(bias[k], float(ub.mean()))
    hg = halfwidth.mean(3)
    hu = hg.mean(2) + zs * np.sqrt(hg.var(2, ddof=1) / g)
    ld = labels[1] - labels[0]
    label_bound = float(ld.mean() + z * paired_group_se(ld))
    # Nonzero within-batch error variation keeps the MSE denominator positive for every common reference.
    mse_den_floor = np.mean(np.var(fixed[0], axis=(1, 2)))
    signed = {
        "risk_mv_minus_0.8ss": risk_bound,
        "mse_mv_minus_ss": mse_bound,
        "labels_mv_minus_ss": label_bound,
    }
    precision = bool(
        np.all(absolute <= 0.0004) and np.all(bias <= 0.05) and np.all(hu <= 0.15)
    )
    positive = bool(np.mean(denom) > 0 and mse_den_floor > 0)
    return {
        "method": "paired_reference_ellipsoid_projection",
        "family_alpha": alpha,
        "reference_alpha": 0.1 * alpha,
        "outer_alpha": outer_alpha,
        "confidence_scope": "four looks per molecule, fixed physical panel; asymptotic",
        "reference_population_intervals": np.array(regions).tolist(),
        "ss_mean_risk_lower": float(np.mean(denom)),
        "signed_contrast_upper": signed,
        "mse_star_upper": absolute.tolist(),
        "absolute_bias_upper": bias.tolist(),
        "individual_halfwidth_upper": hu.tolist(),
        "stable_precision": precision,
        "positive_denominators": positive,
        "pass": positive and precision and all(x < 0 for x in signed.values()),
    }


def paired_diagnostic_risk(refs, indices, *, alpha=0.025 / 3, threshold=1.0, looks=4):
    """Prespecified candidate-risk contrast across paired groups, including their common references."""
    from .paired_delta import panel_ratio

    m = len(refs)
    g = len(indices[0])
    if len(indices) != m or g < 2 or any(len(row) != g for row in indices):
        raise ValueError("Incomplete paired diagnostic")
    numerator = []
    denominator = []
    gradients = []
    mean_upper = []
    se_upper = []
    base_lower = []
    radius = np.sqrt(chi2.isf(0.1 * alpha / (m * looks), 1 + 2 * g))
    H = np.eye(g) - np.ones((g, g)) / g
    for ref, arm in zip(refs, indices):
        if not ref.get("eligible") or not ref.get("risk_tail_eligible"):
            raise ValueError("Failed primary or diagnostic tails")
        values = np.array([r["point"] for r in ref["state_risks"]])
        jac = np.asarray(ref["risk_gradients"])
        cov = np.asarray(ref["covariance"])
        ix = np.array(arm, int)
        a, b = values[ix[:, 0]], values[ix[:, 1]]
        ja, jb = jac[ix[:, 0]], jac[ix[:, 1]]
        d = a - threshold * b
        D = ja - threshold * jb
        C = D @ cov @ D.T
        ma, mb = ja.mean(0), jb.mean(0)
        base_lower.append(b.mean() - radius * np.sqrt(max(0.0, mb @ cov @ mb)))
        mean_upper.append(d.mean() + radius * np.sqrt(max(0.0, C.mean())))
        se_upper.append(
            np.linalg.norm(H @ d)
            + radius * np.sqrt(max(0.0, np.linalg.eigvalsh(H @ C @ H)[-1]))
        )
        numerator.append(a)
        denominator.append(b)
        gradients.append((ma, mb, cov))
    zA, zB = np.mean(numerator), np.mean(denominator)
    if min(zA, zB) <= 0:
        return {"pass": False, "reason": "nonpositive_mean_risk"}
    extra = 0.0
    for ma, mb, cov in gradients:
        v = ma / zA - mb / zB
        extra += max(0.0, v @ cov @ v) / m**2
    ratio = panel_ratio(numerator, denominator, alpha=alpha, reference_variance=extra)
    upper = float(ratio["upper"] - threshold)
    return {
        "ratio": ratio,
        "signed_upper": upper,
        "threshold": threshold,
        "pass": bool(
            upper < 0 and np.mean(base_lower) > 0
        ),
    }
