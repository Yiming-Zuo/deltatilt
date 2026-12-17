"""Same-budget comparators, SI S2.5. Energies are reduced and densities use dy."""

from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from .dictionary import embedding
from .calibration import folds_by_region
from .mlip_control import FourSourceControl
from .paired_delta import validation
from .reuse import summarize
from ..mechanism.bridge import masks, weights


def target(data):
    return data.log_jac - data.log_f


def source_control(pilot, count=3, target_weighted=False):
    """Fit energy differences with an intercept. The returned callable predicts reduced energies."""
    x = pilot.source_u
    u = target(pilot)
    if count == 4 and not target_weighted:
        model = FourSourceControl.fit(x, u)
        return lambda data: model.predict(data.source_u)
    if count not in (3, 4) or not np.isfinite(x[:, :count]).all():
        raise ValueError("Expected ordered source columns L, M, AIMNet2, OFF24")
    w = weights(pilot.log_f - pilot.log_pre, pilot.region) if target_weighted else np.full(len(u), 1 / len(u))
    diff = x[:, 1:count] - x[:, 0, None]
    y = u - x[:, 0]
    center = w @ diff
    offset = w @ y
    beta = np.linalg.lstsq((diff - center) * np.sqrt(w[:, None]), (y - offset) * np.sqrt(w), rcond=1e-10)[0]

    def predict(data):
        a = data.source_u
        return a[:, 0] + offset + (a[:, 1:count] - a[:, 0, None] - center) @ beta

    return predict


@dataclass(frozen=True)
class KernelControl:
    dictionary: object
    bandwidth: float
    penalty: float
    beta: np.ndarray
    intercept: float

    def __call__(self, data):
        pred = data.source_u[:, 0] + self.intercept
        for i in range(0, len(pred), 4096):
            sl = slice(i, i + 4096)
            z = embedding(data.y[sl], self.dictionary.bounds, self.dictionary.periodic)
            d = cdist(z, self.dictionary.center_embedding, "sqeuclidean")
            pred[sl] += np.exp(-d / (2 * self.bandwidth**2)) @ self.beta
        return pred


def kernel_control(pilot, dictionary):
    fold = folds_by_region(pilot.region, pilot.sample_ids)
    y = target(pilot) - pilot.source_u[:, 0]
    z = embedding(pilot.y, dictionary.bounds, dictionary.periodic)
    d = cdist(z, dictionary.center_embedding, "sqeuclidean")

    def fit(x, y, ridge):
        mean = x.mean(0)
        a = x - mean
        b = solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ (y - y.mean()), assume_a="pos")
        return b, float(y.mean() - mean @ b)

    scores = []
    for factor in (0.5, 1.0, 2.0):
        h = dictionary.h0 * factor
        x = np.exp(-d / (2 * h * h))
        for ridge in (0.001, 0.01, 0.1, 1.0):
            errors = np.zeros_like(y, dtype=float)
            for i in range(4):
                test = fold == i
                b, c = fit(x[~test], y[~test], ridge)
                errors[test] = x[test] @ b + c - y[test]
            scores.append((float(errors @ errors), h, ridge))
    _, h, ridge = min(scores)
    return KernelControl(dictionary, h, ridge, *fit(np.exp(-d / (2 * h * h)), y, ridge))


def validate_kernel(model, pilot, held, bank):
    """Use the bounded residual of the corrected energy relative to q0."""

    def residual(d):
        return model(d) + d.log_pre - d.log_jac

    raw = residual(pilot)
    anchor = raw[np.argmin(pilot.sample_ids)]
    scale = np.sqrt(np.mean((raw - anchor) ** 2))

    def feature(d):
        return np.tanh((residual(d) - anchor) / scale) if scale else np.zeros(len(d.region))

    from scipy.optimize import minimize_scalar
    from ..mechanism.bridge import mismatch

    phi = feature(pilot)
    cheap = feature(bank)

    def risk(a):
        return mismatch(pilot.log_f - pilot.log_pre, a * phi, pilot.region, a * cheap, bank.region)["J"]

    opt = minimize_scalar(risk, bounds=(-2, 2), method="bounded")
    if not opt.success:
        raise ValueError("Kernel tilt optimization failed")
    alpha = min([-2.0, 0.0, opt.x, 2.0], key=risk)

    def tilts(d):
        return np.stack([np.zeros(len(d.region)), alpha * feature(d)])

    decision = validation(
        held.region,
        held.log_f - held.log_pre,
        tilts(held),
        [0.5, 0.5],
        bank.region,
        tilts(bank),
        ["base", "ss"],
        stratified_bank=True,
        estimator="second_moment",
    )
    deployed = alpha if decision["baseline"] == "ss" else 0.0
    return decision, lambda d: deployed * feature(d)


def integrate(data, log_q, rt=0.59616):
    log_w = data.log_f - log_q
    return summarize([logsumexp(log_w[m]) - np.log(m.sum()) for m in masks(data.region)], rt)


def nested_cv(control, pilot, pilot_log_q, main, main_log_q, cheap, cheap_log_q, rt=0.59616):
    """First n regional cheap observations carry DFT. Return unresolved for nonpositive integrals."""
    gt = pilot.log_f - pilot_log_q
    ht = pilot.log_jac - control(pilot) - pilot_log_q
    g = main.log_f - main_log_q
    h = cheap.log_jac - control(cheap) - cheap_log_q
    logs = []
    correlations = []
    for p, m, c in zip(masks(pilot.region), masks(main.region), masks(cheap.region)):
        n = m.sum()
        if (
            n > c.sum()
            or not np.array_equal(main.sample_ids[m], cheap.sample_ids[c][:n])
            or not np.allclose(main_log_q[m], cheap_log_q[c][:n], rtol=0, atol=1e-10)
        ):
            raise ValueError("The labelled observations must be the cheap regional prefix")
        a = max(gt[p].max(), g[m].max())
        b = max(ht[p].max(), h[c].max())
        x = np.exp(gt[p] - a)
        y = np.exp(ht[p] - b)
        x -= x.mean()
        y -= y.mean()
        beta = (x @ y) / (y @ y) if y @ y else 0.0
        correlations.append(float(x @ y / np.sqrt((x @ x) * (y @ y))) if (x @ x) * (y @ y) > 0 else None)
        hv = np.exp(h[c] - b)
        val = np.exp(g[m] - a).mean() + beta * (hv.mean() - hv[:n].mean())
        if not np.isfinite(val) or val <= 0:
            raise ValueError("Unresolved control-variate integral")
        logs.append(a + np.log(val))
    return dict(**summarize(logs, rt), correlation=correlations)


def combine(validation_cv, production_cv, rt=0.59616):
    return summarize(
        np.logaddexp(validation_cv["log_integrals"], production_cv["log_integrals"]) - np.log(2), rt
    )


def integrated_time(trace):
    """Initial positive pairs of empirical autocorrelations from a separate pilot chain."""
    x = np.asarray(trace, float)
    if len(x) < 16 or not np.isfinite(x).all():
        raise ValueError("Need a finite diagnostic chain")
    power = abs(np.fft.rfft(x - x.mean(), 2 * len(x))) ** 2
    cov = np.fft.irfft(power)[: len(x)]
    if cov[0] == 0:
        return 1.0
    pairs = cov[: 2 * (len(x) // 2)].reshape(-1, 2).sum(1) / cov[0]
    return float(max(1.0, 2 * pairs[: np.argmax(np.r_[pairs <= 0, True])].sum() - 1))


def independence_indices(log_ratios, rng, *, n=512, pilot=4096):
    """Regional iid q0 proposals. Repeated chain states remain repeated observations."""
    x = np.asarray(log_ratios, float)
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) <= pilot or n < 1:
        raise ValueError("Invalid independence sampler stream")

    def chain(start, stop):
        current = start
        for j in range(start + 1, stop):
            if np.log(rng.random()) < x[j] - x[current]:
                current = j
            yield current

    probe = np.fromiter(chain(0, pilot + 1), int)
    tau = integrated_time(x[probe])
    stride = int(np.ceil(20 * tau))
    start = pilot + 1
    stop = start + 1 + n * stride
    if stop > len(x):
        raise ValueError(f"Insufficient regional proposals, require {stop}")
    states = np.fromiter(chain(start, stop), int)
    return states[stride - 1 :: stride], dict(tau=tau, stride=stride, proposals=stop)


def indirect(control, mass_bank, proposals, label, rng, *, n=512, pilot=4096, rt=0.59616):
    """label(indices) returns reduced DFT energies in chain order, including repeats."""
    log_mass = mass_bank.log_jac - control(mass_bank) - mass_bank.log_pre
    cv = control(proposals)
    ratio = proposals.log_jac - cv - proposals.log_pre
    logs = []
    diagnostics = []
    for a, b in zip(masks(mass_bank.region), masks(proposals.region)):
        indices, record = independence_indices(ratio[b], rng, n=n, pilot=pilot)
        chosen = np.flatnonzero(b)[indices]
        u = np.asarray(label(chosen))
        if u.shape != (n,) or not np.isfinite(u).all():
            raise ValueError("Incomplete chain labels")
        logs.append(logsumexp(log_mass[a]) - np.log(len(log_mass)) + logsumexp(cv[chosen] - u) - np.log(n))
        diagnostics.append(record)
    return dict(**summarize(logs, rt), chains=diagnostics)


def run_comparators(
    workflow,
    group,
    batch,
    cal,
    held,
    dictionary,
    deployed,
    base_mass,
    mass,
    production,
    *,
    cheap_count=2**18,
    chain_pilot=4096,
):
    """Optional side analysis. New DFT queries are separate from the primary deployment."""
    from .calibration import CalibrationData
    from ..sampling.rejection import regional_sample
    from ..queries import CandidateFeatures

    if len(cal.region) != 256 or len(held.region) != 512 or cheap_count < 640:
        raise ValueError("Comparators require the 256/512 split")
    role = f"comparators/g{group}/b{batch}"
    rng = np.random.default_rng(np.random.SeedSequence([workflow.seed, workflow.code, group, batch, 719]))
    base = workflow.base
    domain = workflow.domain

    def data(y, ids, log_f=None, required=(0, 1, 2, 3)):
        source = np.zeros((len(y), 4))
        pre = np.empty(len(y))
        for i in range(0, len(y), 4096):
            sl = slice(i, i + 4096)
            u = workflow.queries.source_query(y[sl], role=role, required=required)
            for j in required:
                source[sl, j] = u[j]
            pre[sl] = base.log_pre(y[sl])
        return CalibrationData(
            y,
            domain.region(y),
            np.full(len(y), np.nan) if log_f is None else log_f,
            pre,
            domain.log_jacobian(y),
            source,
            ids,
            role,
        )

    def dft(y):
        return workflow.queries.hf_values(y, role=role)[1]

    def draw(n, fn=None, alpha=()):
        if fn is None:

            def fn(y):
                return np.empty((len(y), 0))

        parts = [
            regional_sample(
                base,
                fn,
                alpha,
                r,
                n,
                rng,
                stream_id=role,
                max_proposals=workflow.config["limits"]["max_rejection_proposals"],
            ).y
            for r in (0, 1)
        ]
        return np.vstack(parts)

    def logq(d, m, t=0.0):
        return d.log_pre - t - np.log(np.asarray(m)[d.region])

    def stack(first, rest):
        return data(np.vstack([first.y, rest]), np.r_[first.sample_ids, -1 - np.arange(len(rest))])

    def prefix(pool, n):
        ix = np.r_[0:n, cheap_count : cheap_count + n]
        return data(pool.y[ix], pool.sample_ids[ix], dft(pool.y[ix]))

    pilot_q = logq(cal, base_mass)
    controls = {
        "three": source_control(cal),
        "weighted": source_control(cal, 3, True),
        "four": source_control(cal, 4),
        "kernel": kernel_control(cal, dictionary),
    }
    result = {}
    pool = data(draw(cheap_count), np.arange(2 * cheap_count))
    uncal = prefix(pool, 640)
    result["uncalibrated"] = integrate(uncal, logq(uncal, base_mass))
    labelled = prefix(pool, 512)
    for key, model in controls.items():
        result[key + "_cv"] = nested_cv(
            model, cal, pilot_q, labelled, logq(labelled, base_mass), pool, logq(pool, base_mass)
        )
    # Independent validation normalizer and separate production normalizer for the KRR proposal.
    norm = data(draw(cheap_count), np.arange(2 * cheap_count), required=(0,))
    decision, tilt = validate_kernel(controls["kernel"], cal, held, norm)

    def feature(y):
        return tilt(data(y, np.arange(len(y)), required=(0,)))[:, None] / 2

    y = draw(256, feature, [2.0])
    kp = data(y, np.arange(512), dft(y), required=(0,))
    km = np.asarray(base_mass) * np.array([np.exp(-t).mean() for t in np.split(tilt(pool), 2)])
    result["kernel_proposal"] = dict(**integrate(kp, logq(kp, km, tilt(kp))), decision=decision)
    del norm, pool
    with np.load(production) as z:
        prod = data(z["y"][:512], z["sample_ids"][:512], z["log_f"][:512])
    if len(prod.region) != 512:
        raise ValueError("Missing 512-point production prefix")
    fn = CandidateFeatures(deployed, dictionary, base, workflow.queries, role)
    extra = []
    for r in (0, 1):
        n = cheap_count - np.sum(prod.region == r)
        extra.append(
            regional_sample(
                base,
                fn,
                deployed.alpha,
                r,
                int(n),
                rng,
                stream_id=role,
                max_proposals=workflow.config["limits"]["max_rejection_proposals"],
            ).y
        )
    prod_pool = stack(prod, np.vstack(extra))
    held_pool = stack(held, draw(cheap_count - 256))

    def tilted_q(d):
        tilt = np.concatenate(
            [
                deployed.features(dictionary, d.subset(slice(i, i + 2048))) @ deployed.alpha
                for i in range(0, len(d.y), 2048)
            ]
        )
        return logq(d, mass, tilt)

    prod_q = tilted_q(prod)
    cheap_q = tilted_q(prod_pool)
    for key in ("weighted", "four"):
        model = controls[key]
        v = nested_cv(model, cal, pilot_q, held, logq(held, base_mass), held_pool, logq(held_pool, base_mass))
        p = nested_cv(model, cal, pilot_q, prod, prod_q, prod_pool, cheap_q)
        result[key + "_tilted_P"] = p
        result[key + "_tilted_all"] = combine(v, p)
    del prod_pool, held_pool
    # q_pre restricted to the union of the two sets preserves their relative masses.
    y = np.vstack(
        [base.sample_pre(min(4096, 4 * cheap_count - i), rng) for i in range(0, 4 * cheap_count, 4096)]
    )
    y = y[domain.valid(y)]
    mass_bank = data(y, np.arange(len(y)))
    proposals = data(draw(cheap_count), np.arange(2 * cheap_count))

    def label(indices):
        y = proposals.y[indices]
        return domain.log_jacobian(y) - dft(y)

    for key in ("three", "four"):
        result[key + "_indirect"] = indirect(
            controls[key], mass_bank, proposals, label, rng, pilot=chain_pilot
        )
    return result


def budget_report(panel):
    """Aggregate every paired batch. Missing or failed estimators never reduce the denominator."""
    if set(panel) != {"F1", "F2", "F3", "F4"}:
        raise ValueError("Four confirmation molecules required")
    rows = []
    for molecule in panel.values():
        p = molecule["reference"]["reference_result"]["p"]
        if len(molecule["groups"]) != 5:
            raise ValueError("Expected five calibration groups")
        for group in molecule["groups"]:
            if len(group["production"]) != 4:
                raise ValueError("Expected four batches")
            for batch in group["production"]:
                estimates = dict(batch.get("comparators", {}))
                for arm in ("ss", "mv"):
                    record = batch["methods"][arm]
                    n = record["endpoints"]["equal_budget"]["n"]
                    estimates.update({f"{arm}_{e}": v for e, v in record["reuse"][str(n)].items()})
                rows.append({k: (v["population"] - p) ** 2 for k, v in estimates.items()})
    if any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("Inconsistent comparator coverage")
    mse = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return dict(
        deployments=len(rows),
        mse=mse,
        ratio_to_delta_P={k: v / mse["mv_P"] for k, v in mse.items()} if mse["mv_P"] > 0 else None,
    )
