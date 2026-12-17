"""Physical-run adapter for the same moment estimators used in the D0 development assessment."""

import json
from pathlib import Path
import numpy as np
from .physical.paired_delta import bank_moments
from .physical.delta_reference import ReferenceMoments
from .physical.mlip_control import FourSourceControl
from .sampling import DefensiveReference, ReferenceState
from .sampling.rejection import antithetic_pre_bank
from .runtime import atomic_json, atomic_npz


def molecular_reference(workflow, states, diagnostics, *, min_hf_points=None):
    """Persist independent pilot and cheap sample blocks; label only newly requested prefix points."""
    base = workflow.base
    queries = workflow.queries
    settings = workflow.settings
    folder = workflow.directory / "reference"
    folder.mkdir(parents=True, exist_ok=True)
    use_control = (
        settings.get("reference_mode", "nested_control_variate")
        == "nested_control_variate"
    )
    diag = [
        r
        for r in diagnostics
        if r.get("reference_evaluable", True) and "features_fn" in r
    ]
    records = states + diag
    names = [s["id"] for s in records]
    quotas = np.array([s["candidate"].k / 8 for s in records])
    mixing = np.r_[np.full(len(states), 1 / len(states)), np.zeros(len(diag))]

    def seed(role, block):
        return np.random.default_rng(
            np.random.SeedSequence([workflow.seed, workflow.code, 70241, role, block])
        )

    def tilt(y):
        t = np.zeros((len(y), len(records) + 1))
        for j, item in enumerate(records, 1):
            c = item["candidate"]
            if len(c.alpha):
                t[:, j] = item["features_fn"](y) @ c.alpha
        return t

    normalizer_points = settings.get(
        "reference_normalizer_points", settings["bank_prefixes"][0]
    )
    stratified = settings.get("reference_stratified_bank", False)
    normalizer_style = "transport" if stratified else "pooled"
    norm_file = folder / (
        f"delta_masses_{normalizer_points}_transport.npz"
        if stratified
        else f"delta_masses_{normalizer_points}.npz"
    )
    if not norm_file.exists():
        if stratified:
            from .physical.stratified_bank import stratified_transport_masses

            def regions(y):
                r = np.array(base.domain.region(y), int)
                r[~np.asarray(base.domain.valid(y), bool)] = -1
                return r

            mixing_weights = np.r_[
                base.wide_weight, np.full(16, (1 - base.wide_weight) / 16)
            ]
            mass, cov = stratified_transport_masses(
                normalizer_points,
                base.uniform_dimension,
                mixing_weights,
                lambda h: seed(1, h + 1),
                base.map_uniform,
                regions,
                lambda y, r: tilt(y),
                len(records) + 1,
            )
        else:
            size = normalizer_points // 2
            reg = []
            values = []
            gen = seed(1, 0)
            for start in range(0, size, 1024):
                draw = antithetic_pre_bank(
                    base, min(size - start, 1024), gen, start_id=2 * start
                )
                r = draw.region.ravel()
                y = draw.y.reshape(len(r), -1)
                val = np.zeros((len(r), len(records) + 1))
                mask = r >= 0
                if mask.any():
                    val[mask] = tilt(y[mask])
                reg.append(r)
                values.append(val)
            reg = np.concatenate(reg)
            mass, cov = bank_moments(reg, np.vstack(values).T, np.arange(len(reg)) // 2)
        atomic_npz(norm_file, names=np.array(names), masses=mass, covariance=cov)
    with np.load(norm_file, allow_pickle=False) as z:
        if list(z["names"]) != names:
            raise ValueError("Reference state identity changed")
        mass, cov = z["masses"], z["covariance"]
    mixture = DefensiveReference(
        base,
        [
            ReferenceState(
                s["features_fn"],
                s["candidate"].alpha,
                s["candidate"].k,
                np.log(mass[j + 1]),
                s["id"],
            )
            for j, s in enumerate(states)
        ],
        np.log(mass[0].sum()),
    )

    def sample(block, role, count):
        path = folder / f"delta-{role}-{block}.npz"
        if not path.exists():
            ys = []
            for R in (0, 1):
                gen = seed((2 if role == "pilot" else 4) + R, block)
                pieces = []
                left = count
                remaining = workflow.config["limits"]["max_rejection_proposals"]
                while left:
                    if remaining is not None and remaining < 1:
                        raise ValueError(
                            "Conditional reference sampling budget exhausted"
                        )
                    b = mixture.sample(max(32, 2 * left), gen, max_proposals=remaining)
                    if remaining is not None:
                        remaining -= b.counters["pre_proposals"]
                    add = b.y[base.domain.region(b.y) == R][:left]
                    pieces.append(add)
                    left -= len(add)
                ys.append(np.vstack(pieces))
            y = np.stack(ys, axis=1)
            flat = y.reshape(-1, base.dimension)
            lp = base.log_pre(flat).reshape(count, 2)
            atomic_npz(path, y=y, log_pre=lp, t=tilt(flat).reshape(count, 2, -1))
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        if use_control and "sources" not in data:
            flat = data["y"].reshape(-1, base.dimension)
            reduced = queries.source_query(
                flat, role=f"reference_control/{role}/{block}"
            )
            common = queries.domain.log_jacobian(flat) - data["log_pre"].ravel()
            data["sources"] = (
                common[:, None] - np.column_stack([reduced[j] for j in range(4)])
            ).reshape(count, 2, 4)
            queries.usage["control_requests"] += len(flat)
            atomic_npz(path, **data)
        return data

    def target(block, role, y, lp):
        path = folder / f"delta-hf-{role}-{block}.npz"
        if not path.exists():
            _, lf, _ = queries.hf_values(
                y.reshape(-1, base.dimension), role=f"reference_hf/{role}/{block}"
            )
            atomic_npz(path, hf=lf.reshape(len(y), 2) - lp)
        with np.load(path, allow_pickle=False) as z:
            return z["hf"]

    pilot_n = int(settings.get("reference_pilot", 256))
    M = int(settings["reference_cheap"])
    if pilot_n % 2 or M % 2:
        raise ValueError("Paired reference requires even budgets")
    pilot = sample(0, "pilot", pilot_n // 2)
    gp = target(0, "pilot", pilot["y"], pilot["log_pre"])
    control = FourSourceControl.fit(pilot["sources"], gp) if use_control else None

    def low_fidelity(block):
        return (
            control.predict(block["sources"])
            if use_control
            else np.zeros_like(block["log_pre"])
        )

    prefixes = list(map(int, settings["reference_hf_prefixes"]))
    # Keep the four-look error allocation even when the main analysis requires the final look.
    if settings.get("reference_decision") == "joint_projected_full":
        min_hf_points = prefixes[-1]
    nmax = prefixes[-1] // 2
    if nmax > 1024:
        raise ValueError("Unsupported reference cap")
    hc = []
    tc = []
    first_y = []
    first_lp = []
    for j in range(0, M // 2, 1024):
        b = sample(j, "main", min(1024, M // 2 - j))
        hc.append(low_fidelity(b))
        tc.append(b["t"])
        if j < nmax:
            first_y.append(b["y"][: nmax - j])
            first_lp.append(b["log_pre"][: nmax - j])
    ref = ReferenceMoments(
        gp,
        low_fidelity(pilot),
        pilot["t"],
        np.vstack(hc),
        np.vstack(tc),
        mass,
        cov,
        quotas,
        mixture_weights=mixing,
        use_control=use_control,
        known_density_controls=settings.get("reference_unit_controls", False),
        diagnostic_indices=(
            range(len(states), len(records))
            if settings.get("reference_test_diagnostics", False)
            else ()
        ),
    )
    y, lp = np.vstack(first_y), np.vstack(first_lp)
    chunks = []
    prev = 0
    history = []
    for n in prefixes:
        chunks.append(target(n, "main", y[prev : n // 2], lp[prev : n // 2]))
        prev = n // 2
        stats = ref.look(np.vstack(chunks), rt=workflow.config["rt_kcal_mol"])
        local_ok = bool(stats.get("reference_precision_ok"))
        if settings.get("reference_decision") == "joint_projected":
            local_ok = bool(
                stats.get("eligible")
                and stats.get("risk_tail_eligible")
                and stats["p_halfwidth"] <= 0.005
                and stats["free_energy_halfwidth"] <= 0.02
            )
        history.append(
            {
                "n": n,
                "p_halfwidth": stats.get("p_halfwidth"),
                "local_pass": local_ok,
            }
        )
        if local_ok and n >= int(min_hf_points or 0):
            break
    result = {
        "protocol": "paired_delta_v2",
        "status": "ok" if local_ok else "undecided",
        "normalizer_style": normalizer_style,
        "local_ok": local_ok,
        "planned_hf_prefixes": prefixes,
        "n_hf": n,
        "look_history": history,
        "state_names": names,
        "adopted_slots": len(states),
        "reference_result": stats,
        "normalizer_points": normalizer_points,
        "pilot_n": pilot_n,
        "n_cheap": M,
        "control": "pilot_four_source" if use_control else "none",
        "pilot_model": control.record() if use_control else None,
    }
    atomic_json(folder / "result.json", result)
    return result


def delta_panel(results, config):
    """Paired group inference with a shared independent reference for each fixed molecule."""
    from scipy.stats import t
    from .physical.paired_delta import panel_ratio

    names = [x["id"] if isinstance(x, dict) else x for x in config["molecules"]]
    scoped = [n for n in names if n in ("F1", "F2", "F3", "F4")]
    if set(scoped) != {"F1", "F2", "F3", "F4"} or not set(scoped) <= set(results):
        return {
            "status": "undecided",
            "protocol": "paired_delta_v2",
            "reason": "complete_confirmatory_panel_required",
        }
    m = len(scoped)
    G = config["physical"]["groups"]
    B = config["physical"]["production_batches"]
    if G < 2 or B < 1:
        return {"status": "undecided", "reason": "insufficient_independent_groups"}
    decision = config["physical"].get("reference_decision")
    project = decision in ("joint_projected", "joint_projected_full")
    observations = (
        {key: np.empty((2, m, G, B)) for key in ("fixed", "selected", "free", "half")}
        if project
        else {}
    )
    shape = (2, m, G)
    risk, labels, mse, mstar, bias, half = [np.zeros(shape) for _ in range(6)]
    ep_mean, star_mean = np.zeros(shape), np.zeros(shape)
    refs = []
    todo = {}
    reasons = []
    for j, mol in enumerate(scoped):
        item = results[mol]
        ref = item.get("reference", {})
        rs = ref.get("reference_result", {})
        if (
            ref.get("protocol") != "paired_delta_v2"
            or not rs.get("eligible")
            or len(item.get("groups", [])) != G
        ):
            reasons.append(mol + "/reference_or_groups")
            if ref.get("protocol") == "paired_delta_v2":
                todo[mol] = ref.get("n_hf", 0)
            continue
        refs.append(rs)
        local_ok = (
            (
                rs.get("eligible")
                and rs.get("risk_tail_eligible")
                and rs["p_halfwidth"] <= 0.005
                and rs["free_energy_halfwidth"] <= 0.02
            )
            if decision == "joint_projected"
            else rs.get("reference_precision_ok")
        )
        if decision == "joint_projected_full":
            local_ok = local_ok and ref.get("n_hf") == config["physical"]["reference_hf_prefixes"][-1]
        if not local_ok:
            todo[mol] = ref["n_hf"]
        p = rs["p"]
        F = -config["rt_kcal_mol"] * np.log(p / (1 - p))
        for g, grp in enumerate(item["groups"]):
            if grp.get("group") != g or len(grp.get("production", [])) != B:
                reasons.append(mol + "/group_order_or_batch_failure")
                continue
            for k, method in enumerate(("ss", "mv")):
                idx = 2 * g + k
                if ref["state_names"][idx] != f"g{g}/{method}":
                    reasons.append(mol + "/state_identity")
                    continue
                risk[k, j, g] = rs["state_risks"][idx]["point"]
                obs = [
                    b.get("methods", {}).get(method, {}).get("endpoints", {})
                    for b in grp["production"]
                ]
                if any(
                    row.get(e, {}).get("status") != "complete"
                    for row in obs
                    for e in ("equal_budget", "equal_precision")
                ):
                    reasons.append(mol + "/incomplete_deployment")
                    continue
                fixed = [z["equal_budget"] for z in obs]
                selected = [z["equal_precision"] for z in obs]
                if (
                    any(x["n"] != 512 for x in fixed)
                    or len({x["n"] for x in selected}) != 1
                    or any(
                        x["interval"].get("status") != "ok" for x in fixed + selected
                    )
                ):
                    reasons.append(mol + "/invalid_prefix_or_interval")
                    continue
                fixedp = np.array([x["estimate"]["population"] for x in fixed])
                starp = np.array([x["estimate"]["population"] for x in selected])
                if project:
                    observations["fixed"][k, j, g] = fixedp
                    observations["selected"][k, j, g] = starp
                    observations["free"][k, j, g] = [
                        x["estimate"]["free_energy"] for x in selected
                    ]
                    observations["half"][k, j, g] = [
                        x["interval"]["half_width"] for x in selected
                    ]
                mse[k, j, g] = np.mean((fixedp - p) ** 2)
                mstar[k, j, g] = np.mean((starp - p) ** 2)
                ep_mean[k, j, g] = fixedp.mean()
                star_mean[k, j, g] = starp.mean()
                bias[k, j, g] = (
                    np.mean([x["estimate"]["free_energy"] for x in selected]) - F
                )
                half[k, j, g] = np.mean([x["interval"]["half_width"] for x in selected])
                labels[k, j, g] = (
                    config["physical"]["calibration"]
                    + config["physical"]["validation"]
                    + selected[0]["n"]
                )
        if not project and rs["p_halfwidth"] ** 2 > 0.05 * min(mse[:, j, :].mean(1)):
            todo[mol] = ref["n_hf"]
    if reasons:
        return {"status": "undecided", "reason": reasons, "needs_reference": todo}
    alpha = 0.025 / 3
    z = t.isf(alpha, G - 1)
    zsim = t.isf(alpha / (2 * m), G - 1)
    var_r, var_m = 0.0, 0.0
    vps = []
    vfs = []
    for j, rs in enumerate(refs):
        C = np.asarray(rs["covariance"])
        v = np.asarray(rs["integrals"])
        pg = np.zeros(len(v))
        pg[:2] = np.array([1 - rs["p"], -rs["p"]]) / v[:2].sum()
        vp = max(0.0, float(pg @ C @ pg))
        vps.append(vp)
        vfs.append((config["rt_kcal_mol"] / (rs["p"] * (1 - rs["p"]))) ** 2 * vp)
        grad = np.asarray(rs["risk_gradients"][: 2 * G]).reshape(G, 2, -1).mean(0)
        if min(risk[0].mean(), risk[1].mean(), mse[0].mean(), mse[1].mean()) <= 0:
            return {
                "status": "undecided",
                "reason": "nonpositive_ratio_moment",
                "needs_reference": todo,
            }
        rg = grad[1] / risk[1].mean() - grad[0] / risk[0].mean()
        var_r += max(0.0, float(rg @ C @ rg)) / m**2
        mg = 2 * (
            (rs["p"] - ep_mean[1, j].mean()) / mse[1].mean()
            - (rs["p"] - ep_mean[0, j].mean()) / mse[0].mean()
        )
        var_m += mg**2 * vp / m**2
    ratios = {
        k: panel_ratio(v[1], v[0], alpha=alpha, reference_variance=extra)
        for k, v, extra in (
            ("risk", risk, var_r),
            ("MSE", mse, var_m),
            ("label", labels, 0.0),
        )
    }
    precision = {}
    for k, method in enumerate(("ss", "mv")):
        grad = np.array(
            [2 * (rs["p"] - star_mean[k, j].mean()) for j, rs in enumerate(refs)]
        )
        vm = (
            mstar[k].var(1, ddof=1).sum() / (G * m * m)
            + np.sum(grad**2 * np.array(vps)) / m**2
        )
        upper_m = float(mstar[k].mean() + z * np.sqrt(vm))
        upper_b = float(
            np.mean(
                abs(bias[k].mean(1))
                + zsim * np.sqrt(bias[k].var(1, ddof=1) / G + np.array(vfs))
            )
        )
        upper_h = half[k].mean(1) + zsim * np.sqrt(half[k].var(1, ddof=1) / G)
        precision[method] = {
            "mse_upper": upper_m,
            "abs_bias_upper": upper_b,
            "halfwidth_upper": upper_h.tolist(),
            "meets_precision": bool(
                upper_m <= 0.0004 and upper_b <= 0.05 and np.all(upper_h <= 0.15)
            ),
        }
    # Check whether any end of an independent population interval can reverse the paired MSE direction.
    # The paired difference is affine in the common p, so the worst rectangle corner is explicit.
    dm = mse[1] - mse[0]
    for j, rs in enumerate(refs):
        slope = 2 * (ep_mean[0, j] - ep_mean[1, j]).mean()
        lo, hi = rs["p_interval"]
        dm[j] += max(slope * (lo - rs["p"]), slope * (hi - rs["p"]))
    if dm.mean() >= 0 and (mse[1] - mse[0]).mean() < 0:
        todo.update({mol: results[mol]["reference"]["n_hf"] for mol in scoped})
    passed = (
        not todo
        and ratios["risk"]["upper"] < 0.8
        and ratios["MSE"]["upper"] < 1
        and ratios["label"]["upper"] < 1
        and all(x["meets_precision"] for x in precision.values())
    )
    projection = None
    if project:
        from .physical.panel_projection import projected_panel

        try:
            projection = projected_panel(
                refs,
                observations["fixed"],
                observations["selected"],
                observations["free"],
                observations["half"],
                labels,
                rt=config["rt_kcal_mol"],
            )
        except ValueError as exc:
            projection = {"pass": False, "reason": str(exc)}
        if not projection["pass"]:
            if ratios["label"]["upper"] < 1:
                todo.update({mol: results[mol]["reference"]["n_hf"] for mol in scoped})
            passed = False
    timing = {}
    for field in ("mean_incremental_seconds", "mean_cold_start_seconds"):
        per = []
        for n in scoped:
            summary = results[n].get("deployment_costs", {}).get("summaries", {})
            x = [
                summary.get(method, {}).get("equal_precision", {}).get(field)
                for method in ("ss", "mv")
            ]
            if any(v is None or v <= 0 for v in x):
                break
            per.append(x[1] / x[0])
        timing[field] = float(np.exp(np.mean(np.log(per)))) if len(per) == m else None
    return {
        "status": "pass" if passed else "undecided",
        "protocol": "paired_delta_v2",
        "reference_projection": projection,
        "ratios": ratios,
        "precision": precision,
        "needs_reference": todo,
        "conditional_label_result": (
            ratios["label"]
            if all(x["meets_precision"] for x in precision.values())
            and not todo
            and (not project or projection.get("stable_precision", False))
            else None
        ),
        "descriptive_time_ratios": timing,
    }
