"""Stratified paired delta inference for regional importance sampling."""

import math
from functools import lru_cache
import numpy as np
from scipy.special import expit
from scipy.stats import norm, t as student_t, chi2


def weight_check(x):
    """Pareto k is diagnostic only; estimates always use the original unsmoothed observations."""
    from arviz import psislw

    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 1
        or x.size < 20
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or x.max() <= 0
    ):
        return {"pass": False, "reason": "invalid_or_insufficient_weights"}
    x = x / x.max()
    ess = float(x.sum() ** 2 / np.dot(x, x))
    cap = min(0.5, 1 - 1 / math.log10(len(x)))
    constant = bool(np.all(x == x[0]))
    if constant:
        k = None
    else:
        with np.errstate(divide="ignore"):
            _, k_raw = psislw(np.log(x), reff=1.0)
        k = float(k_raw) if np.isfinite(k_raw) else None
    return {
        "pass": bool(
            ess >= max(20, 0.10 * len(x)) and (constant or (k is not None and k < cap))
        ),
        "ess": ess,
        "pareto_k": k,
        "k_limit": cap,
        "constant": constant,
        "n": len(x),
    }


def cluster_cov(increments, ids=None):
    """Covariance of an estimator whose row increments already include their 1/n scaling."""
    a = np.asarray(increments, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if ids is not None:
        ids = np.asarray(ids)
        if ids.shape != (len(a),):
            raise ValueError("One independent-unit ID is required for each row")
        _, group = np.unique(ids, return_inverse=True)
        sums = np.zeros((group.max() + 1, a.shape[1]))
        np.add.at(sums, group, a)
        a = sums
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("At least two finite independent units are required")
    a = a - a.mean(axis=0)
    return a.T @ a * (len(a) / (len(a) - 1))


def bank_moments(region, tilts, pair_ids=None):
    """Unconditional A_jR on the preproposal bank, keeping invalid proposals in the denominator."""
    region, tilts = np.asarray(region), np.asarray(tilts, dtype=float)
    if tilts.ndim != 2 or tilts.shape[1] != len(region):
        raise ValueError("Bank shape mismatch")
    n = len(region)
    contributions = np.zeros((n, len(tilts), 2))
    for r in (0, 1):
        take = region == r
        if not take.any():
            raise ValueError("Empty bank stratum")
        contributions[take, :, r] = np.exp(-tilts[:, take].T)
    cols = contributions.reshape(n, -1)
    mass = cols.mean(axis=0)
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("Invalid normalizer")
    covlog = cluster_cov((cols / mass - 1) / n, pair_ids)
    return mass.reshape(-1, 2), covlog


def validation(
    region,
    log_w,
    tilts,
    quotas,
    bank_region,
    bank_tilts,
    names,
    *,
    bank_pair_ids=None,
    stratified_bank=False,
    critical=1.645,
    estimator="squared_diff",
):
    region, log_w = np.asarray(region), np.asarray(log_w, dtype=float)
    tilts, quotas = np.asarray(tilts, dtype=float), np.asarray(quotas, dtype=float)
    bank_region, bank_tilts = np.asarray(bank_region), np.asarray(
        bank_tilts, dtype=float
    )
    names = list(names)
    if estimator not in ("squared_diff", "second_moment"):
        raise ValueError(f"Unknown validation risk estimator: {estimator}")
    if (
        "base" not in names
        or len(set(names)) != len(names)
        or tilts.shape != (len(names), len(region))
        or bank_tilts.shape != (len(names), len(bank_region))
        or log_w.shape != (len(region),)
        or quotas.shape != (len(names),)
        or not np.isfinite(quotas).all()
        or not np.isfinite(tilts).all()
        or not np.isfinite(bank_tilts).all()
        or np.any((quotas <= 0) | (quotas >= 1))
        or not np.isin(region, (0, 1)).all()
        or not np.isfinite(log_w).all()
        or not np.isfinite(critical)
        or critical <= 0
    ):
        raise ValueError("Invalid frozen validation inputs")
    # Each component is stratified risk divided by the common positive p²(1−p)².
    estimates = np.zeros(len(names))
    cov = np.zeros((len(names), len(names)))
    bank_influence = np.zeros((len(bank_region), len(names)))
    tail = {}
    for r in (0, 1):
        take, cheap = region == r, bank_region == r
        if min(take.sum(), cheap.sum()) < 2:
            raise ValueError("Missing independent stratum")
        k = quotas if r == 0 else 1 - quotas
        w = np.exp(log_w[take] - np.max(log_w[take]))
        w = w / w.mean()
        t = tilts[:, take]
        norm_obs = np.exp(-bank_tilts[:, cheap])
        z = norm_obs.mean(axis=1)
        v = w[None, :] ** 2 * np.exp(t)
        moment = z * v.mean(axis=1)
        if estimator == "squared_diff":
            s = np.exp(-t) / z[:, None]
            s_mean = s.mean(axis=1)
            estimates += np.mean((w[None, :] - s) ** 2 / s, axis=1) / k
            phi = (
                z[:, None] * v
                - moment[:, None]
                - 2 * moment[:, None] * (w - 1)
                + s
                - s_mean[:, None]
            ) / k[:, None]
            bank_scale = (moment - s_mean) / k
        else:
            estimates += (moment - 1) / k
            phi = (
                z[:, None] * v - moment[:, None] - 2 * moment[:, None] * (w - 1)
            ) / k[:, None]
            bank_scale = moment / k
        cov += cluster_cov(phi.T / take.sum())
        bank_influence[cheap] = (
            (norm_obs / z[:, None] - 1) * bank_scale[:, None]
        ).T / cheap.sum()
        tail[str(r)] = {
            "w": weight_check(w),
            **{name: weight_check(v[j]) for j, name in enumerate(names)},
        }
    if stratified_bank and bank_pair_ids is None:
        cov += sum(cluster_cov(bank_influence[bank_region == r]) for r in (0, 1))
    else:
        cov += cluster_cov(bank_influence, bank_pair_ids)
    decision = adoption_decision(names, estimates, cov, tail, critical=critical)
    decision["estimator"] = estimator
    return decision


def deployment_decision(region, log_w, tilts, quotas, bank_region, bank_tilts, names, **kwargs):
    """Algorithm 1 requires both comparisons, unlike a single comparator screen."""
    missing = sorted({"base", "ss", "mv"} - set(names))
    if missing:
        return {"status": "unresolved", "reason": "missing_state", "missing": missing}
    try:
        result = validation(region, log_w, tilts, quotas, bank_region, bank_tilts, names, **kwargs)
    except (ValueError, FloatingPointError, OverflowError) as exc:
        return {"status": "unresolved", "reason": "bound_unavailable", "detail": str(exc)}
    for key in ("ss_vs_base", "mv_vs_selected"):
        contrast = result["comparisons"][key]
        if not np.isfinite([contrast["point"], contrast["se"]]).all() or (
            contrast["eligible"] and not np.isfinite(contrast["upper"])
        ):
            return {"status": "unresolved", "reason": "bound_unavailable", "comparison": key}
    return dict(result, status="ok")


def adoption_decision(names, estimates, covariance, tail, *, critical=1.645):
    """Apply the two ordered comparisons to the joint sufficient statistics of one deployment."""
    names = list(names)
    estimates = np.asarray(estimates, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if (
        cov.shape != (len(names), len(names))
        or estimates.shape != (len(names),)
        or not np.isfinite(cov).all()
        or not np.isfinite(estimates).all()
        or not np.isfinite(critical)
        or critical <= 0
    ):
        raise ValueError("Invalid adoption statistics")

    def contrast(a, b, mult):
        i, j = names.index(a), names.index(b)
        d = np.zeros(len(names))
        d[i] += 1
        d[j] -= mult
        point = float(d @ estimates)
        se = float(np.sqrt(max(0.0, float(d @ cov @ d))))
        ok = (
            np.isfinite([point, se]).all()
            and estimates[j] > 0
            and all(tail[str(r)][s]["pass"] for r in (0, 1) for s in ("w", a, b))
        )
        return {
            "point": point,
            "se": se,
            "upper": float(point + critical * se) if ok else None,
            "lower": float(point - critical * se) if ok else None,
            "eligible": bool(ok),
        }

    def below(z):
        return z["eligible"] and z["upper"] < 0

    vss = (
        contrast("ss", "base", 0.95)
        if "ss" in names
        else {"eligible": False, "upper": None, "reason": "ss_unavailable"}
    )
    base = "ss" if below(vss) else "base"
    if "mv" not in names:
        return {
            "baseline": base,
            "multiview": base,
            "direction": "undecided",
            "critical": float(critical),
            "comparisons": {"ss_vs_base": vss},
            "tails": tail,
        }
    vm = contrast("mv", base, 0.95)
    if "ss" not in names:
        return {
            "baseline": base,
            "multiview": "mv" if below(vm) else base,
            "direction": "undecided",
            "critical": float(critical),
            "comparisons": {"ss_vs_base": vss, "mv_vs_selected": vm},
            "tails": tail,
        }
    benefit = contrast("mv", "ss", 0.95)
    harm = contrast("ss", "mv", 1.0)
    lowerflat = contrast("ss", "mv", 1 / 0.95)
    upperflat = contrast("mv", "ss", 1.05)
    label = (
        "beneficial"
        if below(benefit)
        else (
            "harmful"
            if below(harm)
            else (
                "equivalent_5pct"
                if below(lowerflat) and below(upperflat)
                else "undecided"
            )
        )
    )
    return {
        "baseline": base,
        "multiview": "mv" if below(vm) else base,
        "direction": label,
        "critical": float(critical),
        "risk_without_common_factor": dict(zip(names, estimates.tolist())),
        "covariance": cov.tolist(),
        "tails": tail,
        "comparisons": {
            "ss_vs_base": vss,
            "mv_vs_selected": vm,
            "mv_vs_ss": benefit,
            "ss_vs_mv_harm": harm,
            "flat_low": lowerflat,
            "flat_high": upperflat,
        },
    }


def control_pilot(target, control):
    g, h = np.asarray(target, float), np.asarray(control, float)
    if (
        g.shape != h.shape
        or g.ndim != 2
        or len(g) < 2
        or not np.isfinite(g).all()
        or not np.isfinite(h).all()
    ):
        raise ValueError("Invalid independent reference pilot")
    x, y = g - g.mean(0), h - h.mean(0)
    vg, vh = (x * x).sum(0), (y * y).sum(0)
    cross = (x * y).sum(0)
    b = np.divide(cross, vh, out=np.zeros_like(vh), where=vh > 0)
    corr = np.divide(
        cross, np.sqrt(vg * vh), out=np.full_like(vh, np.nan), where=(vg > 0) & (vh > 0)
    )
    return b, corr


def nested_reference(
    target,
    cheap,
    b,
    *,
    alpha=0.05,
    looks=4,
    molecules=4,
    endpoints=11,
    rt=0.59616,
    extra_covariance=None,
    primary_columns=None,
    population_scope="molecule",
    use_control=True,
    raw_tail_data=None,
):
    """Rows are independent C/O pairs; columns 0,1 are regional integrals, other columns may be K's."""
    g, h, b = np.asarray(target, float), np.asarray(cheap, float), np.asarray(b, float)
    n, M = len(g), len(h)
    if (
        g.ndim != 2
        or g.shape[1] < 2
        or h.shape != (M, g.shape[1])
        or b.shape != (g.shape[1],)
        or not 2 <= n < M - 1
    ):
        raise ValueError("Invalid nested reference prefix")
    if not all(np.isfinite(a).all() for a in (g, h, b)):
        raise ValueError("Non-finite reference")
    c = b * (1 - n / M)
    res = g - c * h[:n]
    est = res.mean(0) + c * h[n:].mean(0)
    covariance = cluster_cov((res - res.mean(0)) / n) + cluster_cov(
        (h[n:] - h[n:].mean(0)) * c / (M - n)
    )
    if extra_covariance is not None:
        extra = np.asarray(extra_covariance, float)
        if extra.shape != covariance.shape or not np.isfinite(extra).all():
            raise ValueError("Invalid shared bank covariance")
        covariance += extra
    use = range(g.shape[1]) if primary_columns is None else primary_columns
    raw_g, raw_h = (g, h) if raw_tail_data is None else raw_tail_data
    if raw_g.shape != g.shape or raw_h.shape != h.shape:
        raise ValueError("Raw tail diagnostics must cover the same samples")
    checks = [weight_check(raw_g[:, i]) for i in use]
    if use_control:
        checks.extend(weight_check(raw_h[:, i]) for i in use)
    for i in use:
        if np.ptp(res[:, i]) > 0:
            checks.append(weight_check(abs(res[:, i] - res[:, i].mean())))
    if not all(q["pass"] for q in checks) or np.any(est[:2] <= 0):
        return {
            "eligible": False,
            "tails": checks,
            "integrals": est.tolist(),
            "covariance": covariance.tolist(),
        }
    grad = np.zeros(len(est))
    grad[:2] = [1 / est[0], -1 / est[1]]
    sd = np.sqrt(max(0, float(grad @ covariance @ grad)))
    if population_scope not in ("molecule", "legacy_joint"):
        raise ValueError("Unknown population interval scope")
    risk_critical = norm.isf(alpha / (2 * looks * molecules * endpoints))
    z = (
        norm.isf(alpha / (2 * looks))
        if population_scope == "molecule"
        else risk_critical
    )
    logit = np.log(est[0] / est[1])
    lower, upper = logit + np.array([-1, 1]) * sd * z
    p = float(expit(logit))
    ci = expit([lower, upper])
    return {
        "eligible": True,
        "p": p,
        "p_interval": ci.tolist(),
        "p_halfwidth": float(max(p - ci[0], ci[1] - p)),
        "free_energy_interval": [float(-rt * upper), float(-rt * lower)],
        "free_energy_halfwidth": float(rt * z * sd),
        "tails": checks,
        "covariance": covariance.tolist(),
        "integrals": est.tolist(),
        "critical": float(z),
        "risk_critical": float(risk_critical),
        "logit_se": float(sd),
    }


def panel_ratio(mv, ss, *, alpha=0.025 / 3, reference_variance=0.0):
    """Ratio of equal-molecule means; each cell is a paired C/V-group mean, including all its batches."""
    mv, ss = np.asarray(mv, float), np.asarray(ss, float)
    if (
        mv.shape != ss.shape
        or mv.ndim != 2
        or mv.shape[1] < 2
        or np.any(~np.isfinite(mv + ss))
        or ss.mean() <= 0
    ):
        raise ValueError("Invalid complete paired group matrix")
    if reference_variance < 0 or not np.isfinite(reference_variance) or mv.mean() <= 0:
        raise ValueError("Invalid reference variance or numerator")
    m, g = mv.shape
    delta = mv / mv.mean() - ss / ss.mean()
    se = math.sqrt(
        float(delta.var(axis=1, ddof=1).sum() / (g * m * m)) + reference_variance
    )
    ratio = float(mv.mean() / ss.mean())
    return {
        "point": ratio,
        "upper": float(ratio * np.exp(student_t.isf(alpha, g - 1) * se)),
        "log_se": se,
        "groups_per_molecule": g,
        "molecules": m,
    }


def reference_columns(
    log_f_pre, tilts, masses, quotas, *, include_risks=True, mixture_weights=None
):
    """Integrands under C/O strata of the defensive mixture; columns 0 of tilts and masses denote q0.

    Rows in each stratum are ordered independent draws, optionally paired across strata.
    Repeated adopted states are retained as mixture slots, including fallbacks.
    """
    log_f_pre = np.asarray(log_f_pre, float)
    tilts, masses, quotas = (
        np.asarray(tilts, float),
        np.asarray(masses, float),
        np.asarray(quotas, float),
    )
    if (
        tilts.shape != (len(log_f_pre), 2, len(quotas) + 1)
        or log_f_pre.shape != (len(tilts), 2)
        or masses.shape != (len(quotas) + 1, 2)
        or np.any(masses <= 0)
        or not len(quotas)
    ):
        raise ValueError("Invalid defensive-mixture columns")
    R = list(range(2))
    loc = np.stack([quotas, 1 - quotas]).T
    pm = masses[0] / masses[0].sum()
    mixing = (
        np.full(len(quotas), 1 / len(quotas))
        if mixture_weights is None
        else np.asarray(mixture_weights, float)
    )
    if (
        mixing.shape != quotas.shape
        or np.any(mixing < 0)
        or not np.isclose(mixing.sum(), 1)
    ):
        raise ValueError("Invalid mixture weights")
    preg = 0.75 * pm + 0.25 * (mixing @ loc)
    base = 0.75 / masses[0].sum()
    pieces = (
        (0.25 * mixing)
        * np.exp(-tilts[:, :, 1:])
        * loc.T[None, :, :]
        / masses[1:].T[None, :, :]
    )
    denom = base + pieces.sum(2)
    W = np.exp(log_f_pre) * preg / denom
    n = len(W)
    ng = len(masses)
    dlog = np.zeros((n, 2, ng, 2))
    for r in R:
        dlog[:, r, 0, :] = (0.75 * pm[r] / preg[r]) * (np.eye(2)[r] - pm) + (
            base / denom[:, r, None]
        ) * pm
        dlog[:, r, 1:, r] = pieces[:, r, :] / denom[:, r, None]
    derivatives = dlog.reshape(n, 2, -1)
    vals = [W[:, r] for r in R]
    jac = [W[:, r, None] * derivatives[:, r, :] for r in R]
    if include_risks:
        for j in range(1, ng):
            for r in R:
                K = W[:, r] * np.exp(log_f_pre[:, r] + tilts[:, r, j]) * masses[j, r]
                dk = derivatives[:, r, :].copy()
                dk[:, 2 * j + r] += 1
                vals.append(K)
                jac.append(K[:, None] * dk)
    return np.stack(vals, axis=1), np.stack(jac, axis=1)


def deployment_delta(log_weights, region, masses, log_mass_ratio_var, *, rt=0.59616,
                     alpha=.05, validation_backup=None):
    """Single-deployment interval. An optional, separately budgeted V interval can cover a P-tail warning."""
    logs, region = np.asarray(log_weights,float),np.asarray(region)
    masses=np.asarray(masses,float)
    if (not len(logs) or logs.shape!=region.shape or not np.isin(region,(0,1)).all() or
            not np.isfinite(logs).all() or log_mass_ratio_var<0 or not np.isfinite(log_mass_ratio_var)
            or masses.shape!=(2,) or np.any(masses<=0) or not np.isfinite(masses).all() or not 0<alpha<1):
        return {"status":"undecided","half_width":None,"reason":"invalid_observations_or_masses"}
    means=[];variance=log_mass_ratio_var;checks=[]
    for r in (0,1):
        x=logs[region==r]
        if len(x)<2:return {"status":"undecided","half_width":None,"reason":"missing_region"}
        w=np.exp(x-x.max());check=weight_check(w);checks.append(check)
        means.append(float(np.log(masses[r])+x.max()+np.log(w.mean())))
        variance+=float(w.var(ddof=1)/(len(w)*w.mean()**2))
    u=means[0]-means[1]
    ok=all(v["pass"] for v in checks)
    if not ok:
        # A long-tail warning remains observable and cannot substitute a different point estimate.
        # Missing/failed labels and inadequate ESS do not qualify for recovery.
        ess_ok=all(v.get("ess",0)>=max(20,.10*v.get("n",0)) for v in checks)
        if (not ess_ok or validation_backup is None or validation_backup.get("status")!="ok" or
            validation_backup.get("origin")!="independent_validation_q0" or
            not 0<validation_backup.get("alpha",1)<1 or alpha+validation_backup["alpha"]>.05+1e-15):
            return {"status":"undecided","half_width":None,"tails":checks,"reason":"production_tail"}
        center=-rt*u
        source=validation_backup["free_energy"]
        lo,hi=min(center,source["low"]),max(center,source["high"])
        if not np.isfinite([lo,hi]).all() or hi<lo:
            return {"status":"undecided","half_width":None,"reason":"invalid_validation_interval","tails":checks}
        method="validation_interval_enclosed"
    else:
        d=norm.isf(alpha/2)*math.sqrt(variance)
        lo,hi=-rt*(u+d),-rt*(u-d)
        method="production_delta"
    return {"status":"ok","population":{"low":float(expit(-hi/rt)),"high":float(expit(-lo/rt))},
            "free_energy":{"low":float(lo),"high":float(hi)},"half_width":float((hi-lo)/2),
            "method":method,"alpha":float(alpha),"production_tail_pass":ok,"tails":checks}



def validation_interval_backup(log_weights,region,masses,log_mass_ratio_var,*,rt=.59616,alpha=.025):
    """The q0 C/O validation draws estimate the same target, independent of final production draws."""
    result=deployment_delta(log_weights,region,masses,log_mass_ratio_var,rt=rt,alpha=alpha)
    result.update(origin="independent_validation_q0",alpha=alpha)
    return result


@lru_cache(maxsize=32)
def bias_planning_factor(groups, batches, molecules, probability=0.95):
    """Normal planning model for the upper absolute bias of G group means; final tests use the observed groups."""
    from scipy.integrate import quad
    from scipy.optimize import brentq

    df = groups - 1
    zsim = student_t.isf((0.025 / 3) / (2 * molecules), df)

    def cdf(u):
        # |Z| + t*sqrt(chi-square/df), Z independent of the estimated standard deviation.
        value, _ = quad(
            lambda z: 2 * norm.pdf(z) * chi2.cdf(df * ((u - z) / zsim) ** 2, df),
            0,
            u,
            epsabs=1e-10,
        )
        return value

    return brentq(lambda u: cdf(u) - probability, 0.0, 50.0 * zsim) / np.sqrt(
        groups * batches
    )


def choose_precision_count(
    p,
    chi,
    quota,
    bank_log_variance,
    menu,
    rt,
    *,
    bias_assurance=False,
    interval_alpha=0.05,
    groups=5,
    batches=4,
    molecules=4,
    halfwidth_limit=0.15,
    bias_limit=0.05,
):
    """First qualifying budget. The optional planning reserve anticipates the group-level bias bound."""
    if not 0 < quota < 1 or len(chi) != 2 or min(chi) < 0 or bank_log_variance < 0:
        raise ValueError("Invalid planning moments")
    if not 0 < interval_alpha < 1:
        raise ValueError("Invalid deployment interval error rate")
    if not (np.isfinite(halfwidth_limit) and halfwidth_limit > 0):
        raise ValueError("Invalid planning halfwidth limit")
    if not (np.isfinite(bias_limit) and bias_limit > 0):
        raise ValueError("Invalid planning bias limit")
    interval_critical = norm.isf(interval_alpha / 2)
    if bias_assurance:
        if groups < 2 or batches < 1 or molecules < 1:
            raise ValueError("Invalid design for planning the bias bound")
        reserve = bias_planning_factor(groups, batches, molecules)
    else:
        reserve = 0.0
    for n in menu:
        vc, vo = chi[0] / (n * quota), chi[1] / (n * (1 - quota))
        variance = vc + vo + bank_log_variance
        sd = rt * np.sqrt(variance)
        predicted_bias = 0.5 * rt * abs(vc - vo)
        if (
            (not bias_assurance or n * min(quota, 1 - quota) >= 40)
            and interval_critical * sd <= halfwidth_limit
            and (p * (1 - p)) ** 2 * variance <= 0.0004
            and predicted_bias + reserve * sd <= bias_limit
        ):
            return {
                "status": "ok",
                "n_star": int(n),
                "approximate_log_ratio_variance": float(variance),
                "bias_planning_allowance": float(reserve * sd),
                "bias_assurance": bool(bias_assurance),
            }
    return {
        "status": "precision_unresolved",
        "n_star": None,
        "bias_assurance": bool(bias_assurance),
    }


def plan_delta(
    candidate,
    data,
    dictionary,
    masses,
    base_masses,
    log_mass_ratio_var,
    menu,
    rt=0.59616,
    *,
    bias_assurance=False,
    interval_alpha=0.05,
    groups=5,
    batches=4,
    molecules=4,
    halfwidth_limit=0.118,
    bias_limit=0.05,
):
    if candidate.status != "ok":
        return {"n_star": None, "status": "candidate_unresolved"}
    region = np.asarray(data.region)
    tilt = candidate.features(dictionary, data) @ candidate.alpha
    chi = []
    ilog = []
    for r in (0, 1):
        take = region == r
        lv = (data.log_f - data.log_pre)[take]
        w = np.exp(lv - lv.max())
        k2 = w * w * np.exp(tilt[take])
        if not (weight_check(w)["pass"] and weight_check(k2)["pass"]):
            return {"n_star": None, "status": "planning_tail_unresolved"}
        ilog.append(np.log(base_masses[r]) + lv.max() + np.log(w.mean()))
        # The population moment is nonnegative; use zero only for the planning approximation.
        chi.append(max(0.0, masses[r] / base_masses[r] * k2.mean() / w.mean() ** 2 - 1))
    p = expit(ilog[0] - ilog[1])
    q = candidate.k / 8
    return choose_precision_count(
        p,
        chi,
        q,
        log_mass_ratio_var,
        menu,
        rt,
        bias_assurance=bias_assurance,
        interval_alpha=interval_alpha,
        groups=groups,
        batches=batches,
        molecules=molecules,
        halfwidth_limit=halfwidth_limit,
        bias_limit=bias_limit,
    )
