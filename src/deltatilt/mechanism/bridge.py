"""Capacity forecasts and independent regional scoring for the CHNO series."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from .homologous import WIDTHS, COUNTS
from .spectral import fit_spectral, error_gram


def masks(region):
    r = np.asarray(region)
    if r.ndim != 1 or set(r) != {0, 1}:
        raise ValueError("Both strata required")
    return r == 0, r == 1


def weights(log_w, region):
    out = np.zeros(len(region))
    for take in masks(region):
        out[take] = 0.5 * softmax(log_w[take])
    return out


def center(x, w, region):
    ans = np.array(x, float, copy=True)
    for take in masks(region):
        ans[..., take] -= np.sum(ans[..., take] * w[take], axis=-1, keepdims=True) / w[take].sum()
    return ans


def forecast(reference, fit, region, log_jac_over_q, *, fixed_weights=None):
    """No target input. Array order is replica, width, conformation."""
    n = len(region)
    if reference.shape != (4, n) or fit.shape != (12, 5, n) or not np.isfinite(fit).all():
        raise ValueError("Expected 4 reference and 12 x 5 fit outputs")
    w = weights(log_jac_over_q - reference.mean(0), region) if fixed_weights is None else fixed_weights
    x = center(fit, w, region)
    mean = x.mean(0)
    dev = x - mean
    cov = np.einsum("rci,rdi,i->cd", dev, dev, w, optimize=True) / 11
    gram = (mean * w) @ mean.T - cov / 12
    counts = [COUNTS[1, c] for c in WIDTHS]
    spec = fit_spectral(gram, counts)
    ess = [float(0.25 / (w[m] @ w[m]) / m.sum()) for m in masks(region)]
    if spec["status"] != "point_fit_complete":
        return dict(status="unresolved", ess=ess, spectral=spec)
    cap = spec["K0"] * error_gram(counts, spec["nu"], spec["gamma"])
    steps = {}
    for weak in (96, 32):
        i = WIDTHS.index(weak)
        a = cap[-1, -1] - cap[-1, i]
        d = gram[-1, -1] + gram[i, i] - 2 * gram[-1, i]
        vs, vw, c = cov[-1, -1], cov[i, i], cov[-1, i]
        for pairing, r, shared in (
            ("matched", 1, c), ("cross", 1, 0.0), ("average", 4, c), ("cross_average", 4, 0.0)
        ):
            b = a + (vs - shared) / r
            h = d + (vs + vw - 2 * shared) / r
            if min(h, d) <= 0:
                return dict(status="unresolved", ess=ess, spectral=spec)
            steps[f"{weak}-{pairing}"] = dict(
                C1=-a / d,
                C12=-b / h,
                B=b,
                H=h,
                A=a,
                D=d,
                C=shared,
                matched_covariance=c,
                Vs=vs,
                Vw=vw,
                predicted_gain=b * b / h,
                predicted_shift={str(t): 2 * t * (1 + t) * c / r for t in (-0.5, 0.5)},
            )
    return dict(status="ok", ess=ess, spectral=spec, steps=steps)


def replicas(outputs, role, width, order=1):
    n = {"reference": 4, "fit": 12, "test": 16}[role]
    return np.stack([outputs[f"{role}-{i:02d}-L{order}-c{width}"] for i in range(n)])


def fit_outputs(outputs, region, log_jac_over_q):
    return forecast(
        replicas(outputs, "reference", 128),
        np.stack([replicas(outputs, "fit", c) for c in WIDTHS], axis=1),
        region,
        log_jac_over_q,
    )


def pairings(strong, weak):
    if strong.shape != weak.shape or len(strong) != 16:
        raise ValueError("Need 16 matching seed outputs")
    for mode in ("matched", "cross", "average", "cross_average"):
        r = 4 if mode in ("average", "cross_average") else 1
        paired = np.roll(weak, 8, axis=0) if mode in ("cross", "cross_average") else weak
        for i in range(0, 16, r):
            s = strong[i : i + r].mean(0)
            yield mode, i // r, s, s - paired[i : i + r].mean(0)


def mismatch(log_w, tilt, region, norm_tilt=None, norm_region=None, quota=0.5):
    """log_w = log(f/q0), tilt = log(q0/q) up to regional constants."""
    if not 0 < quota < 1 or not np.isfinite([log_w, tilt]).all():
        raise ValueError("Invalid quota or nonfinite observations")
    if norm_tilt is None:
        norm_tilt, norm_region = tilt, region
    if not np.isfinite(norm_tilt).all():
        raise ValueError("Nonfinite normalization data")
    j = q = 0.0
    for a, b, omega in zip(masks(region), masks(norm_region), (1 - quota, quota)):
        lw = log_w[a]
        t = tilt[a]
        p = softmax(lw)
        delta = lw + t
        q += omega * (p @ (delta - p @ delta) ** 2)
        j += omega * np.expm1(
            logsumexp(2 * lw + t)
            - 2 * logsumexp(lw)
            + np.log(len(lw))
            + logsumexp(-norm_tilt[b])
            - np.log(b.sum())
        )
    return dict(J=float(j), Q=float(q), T=float(j - q))


@dataclass(frozen=True)
class Sample:
    ids: np.ndarray
    region: np.ndarray
    log_w: np.ndarray
    baseline: np.ndarray
    difference: np.ndarray

    def __post_init__(self):
        masks(self.region)
        if len(np.unique(self.ids)) != len(self.ids) or any(
            np.shape(x) != np.shape(self.ids)
            for x in (self.region, self.log_w, self.baseline, self.difference)
        ):
            raise ValueError("Duplicate IDs or unaligned sample")


def score_pair(step, cal, val, evaluation, normalization, anchor, scale):
    """baseline = u_s + log(q_pre) - log(J_phys). Normalization needs no DFT."""
    blocks = (cal, val, evaluation, normalization)
    ids = np.concatenate([s.ids for s in blocks])
    if len(np.unique(ids)) != len(ids) or scale <= 0:
        raise ValueError("Overlapping pools or invalid frozen scale")
    w = weights(cal.log_w, cal.region)
    d = center(cal.difference, w, cal.region)
    e = center(cal.log_w + cal.baseline, w, cal.region)
    if w @ (d * d) <= 0:
        raise ValueError("Unidentified direction")
    result = {}
    for bounded in (False, True):

        def tilt(s, x):
            z = np.tanh((s.difference - anchor) / scale) if bounded else s.difference
            return s.baseline + x * z

        def score(s, x):
            return mismatch(s.log_w, tilt(s, x), s.region, tilt(normalization, x), normalization.region)

        def optimum(s, bounds):
            opt = minimize_scalar(lambda x: score(s, x)["J"], bounds=bounds, method="bounded")
            if not opt.success:
                raise ValueError("Unresolved scalar optimization")
            return min([*bounds, opt.x], key=lambda x: score(s, x)["J"])

        fitted = optimum(cal, (-2, 2)) if bounded else np.clip(-(w @ (e * d)) / (w @ (d * d)), -4, 4)
        chosen = fitted if score(val, fitted)["J"] <= 0.95 * score(val, 0)["J"] else 0.0
        values = {
            "baseline": 0.0,
            "fitted": fitted,
            "validated": chosen,
            "oracle": optimum(evaluation, (-2, 2) if bounded else (-4.5, 6.0)),
        }
        if not bounded:
            values.update(forward=0.5, reverse=-0.5)
        for rule in ("C1", "C12"):
            values[rule] = np.clip(step[rule] * scale, -2, 2) if bounded else step[rule]
        result["bounded" if bounded else "raw"] = {
            k: dict(step=float(x), **score(evaluation, x)) for k, x in values.items()
        }
    return result


def pairing_shift(strong, weak, log_w, region):
    """All 240 off-diagonal pairings, target and strong seed held fixed."""
    w = weights(log_w, region)
    s = center(strong, w, region)
    t = center(weak, w, region)
    e = center(strong + log_w, w, region)
    if len(s) != 16 or t.shape != s.shape:
        raise ValueError("Expected sixteen seeds")
    out = {}
    for h in (-0.5, 0.5):
        gain = np.array([((e * w) * e).sum(1) - ((e + h * (s - u)) ** 2 * w).sum(1) for u in t]).T
        out[str(h)] = (np.diag(gain)[:, None] - gain)[~np.eye(16, dtype=bool)].reshape(16, 15)
    return out


def angular_effects(outputs, log_w, region, log_jac_over_q):
    j = []
    for order, width in [(1, 96), (1, 128), (2, 96), (2, 128)]:
        j.append(
            float(
                np.mean(
                    [
                        mismatch(log_w, u - log_jac_over_q, region)["J"]
                        for u in replicas(outputs, "test", width, order)
                    ]
                )
            )
        )
    a, b, c, d = j
    return dict(J=j, width=(a - b + c - d) / 2, order=(a - c + b - d) / 2, interaction=a - b - c + d)


def angular_corrections(blocks, outputs):
    """S7.7a. The four-replica averages share the (96,1) baseline."""
    from scipy.optimize import minimize

    base = []
    directions = []
    for block, o in zip(blocks, outputs):
        u = replicas(o, "test", 96).reshape(4, 4, -1).mean(1)
        base.append(u - block["offset"])
        directions.append(
            np.stack(
                [
                    replicas(o, "test", width, order).reshape(4, 4, -1).mean(1) - u
                    for width, order in [(128, 1), (96, 2)]
                ],
                axis=-1,
            )
        )
    anchor = np.median(directions[-1], axis=1, keepdims=True)
    scale = np.sqrt(np.mean((directions[-1] - anchor) ** 2, axis=1, keepdims=True))
    if np.any(scale <= 0):
        raise ValueError("Degenerate angular or width feature")
    phi = [np.tanh((d - anchor) / scale) for d in directions]
    rows = []
    for unit in range(4):

        def j(index, alpha):
            b = blocks[index]
            return mismatch(
                b["log_w"],
                base[index][unit] + phi[index][unit] @ alpha,
                b["region"],
                base[3][unit] + phi[3][unit] @ alpha,
                blocks[3]["region"],
            )["J"]

        zero = np.zeros(2)
        row = {"none": j(2, zero)}
        for label, bounds in (
            ("width", [(-2, 2), (0, 0)]),
            ("order", [(0, 0), (-2, 2)]),
            ("both", [(-2, 2)] * 2),
        ):
            opt = minimize(
                lambda a: j(0, a),
                zero,
                method="SLSQP",
                bounds=bounds,
                constraints={
                    "type": "ineq",
                    "fun": lambda a: 2 - np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) @ a,
                },
                options={"ftol": 1e-11, "maxiter": 500},
            )
            if not opt.success or np.linalg.norm(opt.x, 1) > 2 + 1e-7:
                raise ValueError("Unresolved bounded angular fit")
            deployed = opt.x if j(1, opt.x) <= 0.95 * j(1, zero) else zero
            row[label] = dict(alpha=deployed.tolist(), J=j(2, deployed))
        rows.append(row)
    return rows


def orthogonal_design(g, difference, region, log_weight):
    """Freeze regional slopes, offsets and RMS ratios on the independent design sample."""
    w = weights(log_weight, region)
    rows = []
    for take in masks(region):
        p = w[take] / w[take].sum()
        mean_g = p @ g[take]
        mean_d = p @ difference[take]
        x = g[take] - mean_g
        y = difference[take] - mean_d
        if p @ (y * y) <= 0:
            raise ValueError("Constant difference in design stratum")
        slope = (p @ (x * y)) / (p @ (y * y))
        residual = x - slope * y
        if p @ (residual**2) <= 1e-14 * (p @ (x * x)):
            raise ValueError("No orthogonal component in design stratum")
        factor = np.sqrt((p @ (x * x)) / (p @ (residual**2)))
        rows.append((mean_g, mean_d, slope, factor))
    return np.asarray(rows)


def orthogonal_field(design, g, difference, region):
    mu, md, slope, factor = design[np.asarray(region, int)].T
    return mu + factor * (g - mu - slope * (difference - md))


def shared_sweep(fit_bank, fit_models, blocks, outputs, design_bank, design_models):
    """S7.7b. Input energies contain the shared component g at eta=1."""
    from dataclasses import replace
    from scipy.special import rel_entr

    banks = [fit_bank, *blocks, design_bank]
    ids = np.concatenate([b["ids"] for b in banks])
    if np.unique(ids).size != len(ids):
        raise ValueError("Design, fitting and evaluation samples overlap")

    def pair(o, i):
        sl = slice(4 * i, 4 * i + 4)
        strong = replicas(o, "test", 128)[sl].mean(0)
        return strong, strong - replicas(o, "test", 96)[sl].mean(0)

    ref = replicas(fit_models, "reference", 128) - fit_bank["g"]
    fit = np.stack([replicas(fit_models, "fit", c) for c in WIDTHS], axis=1) - fit_bank["g"]
    w0 = weights(fit_bank["offset"] - ref.mean(0), fit_bank["region"])
    fixed = forecast(ref, fit, fit_bank["region"], fit_bank["offset"], fixed_weights=w0)
    if fixed["status"] != "ok":
        raise ValueError("Base proxy unidentified")
    rows = []
    for eta in (0.0, 0.5, 1.0, 1.5, 2.0):
        proxy = ref + eta * fit_bank["g"]
        current = forecast(proxy, fit + eta * fit_bank["g"], fit_bank["region"], fit_bank["offset"])
        if current["status"] != "ok":
            raise ValueError("Perturbed proxy unidentified")
        drift = rel_entr(weights(fit_bank["offset"] - proxy.mean(0), fit_bank["region"]), w0).sum()
        for i in range(4):
            _, d = pair(design_models, i)
            design = orthogonal_design(design_bank["g"], d, design_bank["region"], design_bank["log_w"])
            samples = []
            controls = []
            for b, o in zip(blocks, outputs):
                s, d = pair(o, i)
                base = s - b["g"] - b["offset"]
                orth = orthogonal_field(design, b["g"], d, b["region"])
                sample = Sample(
                    b["ids"], b["region"], b.get("log_w", np.zeros(len(s))), base + eta * b["g"], d
                )
                samples.append(sample)
                controls.append(replace(sample, baseline=base + eta * orth))
            delta = samples[-1].difference
            anchor = np.median(delta)
            scale = np.sqrt(np.mean((delta - anchor) ** 2))
            scored = score_pair(current["steps"]["96-average"], *samples, anchor, scale)
            step = fixed["steps"]["96-average"]["C12"]

            def frozen(pair):
                ev, norm = pair[2:]

                def risk(x):
                    return mismatch(
                        ev.log_w,
                        ev.baseline + x * ev.difference,
                        ev.region,
                        norm.baseline + x * norm.difference,
                        norm.region,
                    )["J"]

                return dict(baseline=risk(0), corrected=risk(step))

            rows.append(
                dict(
                    eta=eta,
                    unit=i,
                    proxy_kl=drift,
                    aligned=frozen(samples),
                    orthogonal=frozen(controls),
                    recomputed=scored,
                )
            )
    return rows
