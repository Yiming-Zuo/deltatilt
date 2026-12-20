"""Offline JCTC analyses. Each command reads only the banks needed at its disclosure time."""

import argparse
import json
from pathlib import Path
import numpy as np
from .mechanism import bridge
from .physical import forecasts
from .physical.calibration import Candidate, fit_candidates
from .physical.dictionary import Dictionary
from .physical.reuse import panel_curves, crossfit_summary
from .physical_workflow import load_data
from .runtime import atomic_json


def bank(path, *, labels=False):
    with np.load(path) as z:
        region = z["region"]
        ids = z["sample_ids"]
        if len(ids) != len(np.unique(ids)) or len(ids) != len(region):
            raise ValueError("Unaligned or repeated bank IDs")
        bridge.masks(region)
        out = dict(ids=ids, region=region, offset=z["log_jac"] - z["log_pre"])
        if labels:
            out["log_w"] = z["log_f"] - z["log_pre"]
        return out


def predictions(path, ids):
    with np.load(path) as z:
        if not np.array_equal(z["sample_ids"], ids):
            raise ValueError("Prediction order differs from bank order")
        return {key: z[key] for key in z.files if key != "sample_ids"}


def fit(folder):
    data = bank(folder / "fit.npz")
    model = predictions(folder / "fit-models.npz", data["ids"])
    result = bridge.fit_outputs(model, data["region"], data["offset"])
    result["sample_ids"] = data["ids"]
    return result


def score(folder, frozen, *, sweep=False):
    roles = ("calibration", "validation", "evaluation", "normalization")
    pools = [folder, folder, folder.parent, folder.parent]
    blocks = [bank(path / f"{role}.npz", labels=role != "normalization") for path, role in zip(pools, roles)]
    ids = np.concatenate([frozen["sample_ids"]] + [b["ids"] for b in blocks])
    if len(ids) != len(np.unique(ids)):
        raise ValueError("Bridge banks overlap")
    outputs = [
        predictions(path / f"{role}-models.npz", b["ids"]) for path, role, b in zip(pools, roles, blocks)
    ]
    if sweep:
        fit_bank = bank(folder.parent / "fit.npz")
        design = bank(folder.parent / "design.npz", labels=True)
        for b, path, role in zip(
            [fit_bank, *blocks, design], [folder.parent, *pools, folder.parent], ["fit", *roles, "design"]
        ):
            b["g"] = predictions(path / f"{role}-field.npz", b["ids"])["g"]
            if b["g"].shape != b["ids"].shape or not np.isfinite(b["g"]).all():
                raise ValueError("Missing or invalid shared error field")
        return bridge.shared_sweep(
            fit_bank,
            predictions(folder.parent / "fit-models.npz", fit_bank["ids"]),
            blocks,
            outputs,
            design,
            predictions(folder.parent / "design-models.npz", design["ids"]),
        )
    ev = blocks[2]
    result = {"angular": bridge.angular_effects(outputs[2], ev["log_w"], ev["region"], ev["offset"])}
    result["bounded_angular"] = bridge.angular_corrections(blocks, outputs)
    for weak in (32, 96):

        def pairs(o):
            return bridge.pairings(bridge.replicas(o, "test", 128), bridge.replicas(o, "test", weak))

        rows = []
        for group in zip(*(pairs(o) for o in outputs)):
            mode, i = group[0][:2]
            samples = [
                bridge.Sample(b["ids"], b["region"], b.get("log_w", np.zeros(len(s))), s - b["offset"], d)
                for b, (_, _, s, d) in zip(blocks, group)
            ]
            diff = samples[-1].difference
            anchor = np.median(diff)
            scale = np.sqrt(np.mean((diff - anchor) ** 2))
            scores = bridge.score_pair(frozen["steps"][f"{weak}-{mode}"], *samples, anchor, scale)
            rows.append(dict(mode=mode, unit=i, **scores))
        shifts = bridge.pairing_shift(
            bridge.replicas(outputs[2], "test", 128) - ev["offset"],
            bridge.replicas(outputs[2], "test", weak) - ev["offset"],
            ev["log_w"],
            ev["region"],
        )
        result[str(weak)] = dict(scores=rows, shifts=shifts)
    return result


def phi(dictionary, d):
    raw = d.source_u[:, 0, None] - d.source_u[:, 1:3] - dictionary.difference_anchor
    scales = dictionary.difference_scales
    return np.tanh(np.divide(raw, scales, out=np.zeros_like(raw), where=scales > 0))


def group_stage(stage, folder, prior=None, grid=None):
    dictionary = Dictionary.from_dict(json.loads((folder / "dictionary.json").read_text()))
    opt = load_data(folder / "optimization.npz")
    valid = np.isin(opt.region, (0, 1))
    masses = [np.mean(opt.region == r) for r in (0, 1)]
    legal = opt.subset(valid)
    if stage == "t0":
        models = predictions(folder / "optimization-models.npz", legal.sample_ids)
        if np.intersect1d(prior["sample_ids"], legal.sample_ids).size:
            raise ValueError("Proxy fit and forecast banks overlap")
        features = phi(dictionary, legal)
        return {
            name: forecasts.before_labels(u, legal.log_jac - legal.log_pre, legal.region, features)
            for name, u in forecasts.proxies(models, prior["steps"], legal.source_u[:, 3])
        }
    cal = load_data(folder / "calibration.npz")
    if stage == "t1":
        fits, _ = fit_candidates(
            cal, dictionary, opt, masses, grid=grid, variants=("ss",), risk_estimator="second_moment"
        )
        result = forecasts.after_single(
            fits["ss"], dictionary, cal, legal, phi(dictionary, cal), phi(dictionary, legal)
        )
        result["ss"] = fits["ss"].to_dict()
        return result
    if stage == "joint":
        fits, _ = fit_candidates(
            cal, dictionary, opt, masses, grid=grid, variants=("mv",), risk_estimator="second_moment"
        )
        candidate = fits["mv"]
        if candidate.status != "ok":
            raise ValueError("Joint fit unresolved")
        models = predictions(folder / "optimization-models.npz", legal.sample_ids)
        offset = legal.log_jac - legal.log_pre
        t = forecasts.candidate_tilt(candidate, dictionary, legal)
        off = forecasts.candidate_tilt(forecasts.zero_differences(candidate), dictionary, legal)

        def j(u, tilt):
            return bridge.mismatch(offset - u, tilt, legal.region, quota=candidate.k / 8)["J"]

        forecasts_by_seed = {
            name: dict(joint=j(u, t), off=j(u, off))
            for name, u in forecasts.proxies(models, prior["steps"], legal.source_u[:, 3])
            if name.startswith("matched-C12-")
        }
        return dict(candidate=candidate.to_dict(), forecast=forecasts_by_seed)
    val = load_data(folder / "validation.npz")
    if stage == "validate":
        norm = load_data(folder / "normalization.npz")
        norm = norm.subset(np.isin(norm.region, (0, 1)))
        ids = np.concatenate([x.sample_ids for x in (legal, cal, val, norm)])
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Forecast and evaluation streams overlap")
        ss = Candidate.from_dict(prior["t1"]["ss"])
        alpha = np.asarray(prior["t1"]["alpha"])
        args = (val.log_f - val.log_pre, val.region, phi(dictionary, val), phi(dictionary, norm), norm.region)
        j0 = forecasts.held_out(*args)
        j1 = forecasts.held_out(
            *args, ss.features(dictionary, val) @ alpha, ss.features(dictionary, norm) @ alpha
        )
        selected = {key: j0[row["choice"]] for key, row in prior["t0"].items()}
        joint = None
        if "joint" in prior:
            mv = Candidate.from_dict(prior["joint"]["candidate"])
            joint = forecasts.joint_gain(mv, dictionary, val, val.log_f - val.log_pre, norm)
        return dict(
            t0=j0,
            t1=j1,
            selected=selected,
            joint=joint,
            signed=[j1[0 if t == 0 else 1 + 2 * i + int(t < 0)] for i, t in enumerate(prior["t1"]["steps"])],
        )
    group = prior["groups"][int(folder.name.removeprefix("g"))]
    deployed = Candidate.from_dict(group["candidates"][group["decision"]["baseline"]])
    diag = load_data(folder / "diagnostic.npz")
    if np.intersect1d(diag.sample_ids, val.sample_ids).size:
        raise ValueError("Diagnostic and validation streams overlap")
    fits = group.get("diagnostics", {}).get("candidates", {})
    if fits:
        fits = {key: Candidate.from_dict(fits[key]) for key in ("same_family", "cross_family", "mv")}
    risks = forecasts.refit_risks(deployed, dictionary, cal, opt, masses, diag, grid=grid, fits=fits)
    p = prior["reference"]["reference_result"]["p"]
    output = {key: value * (p * (1 - p)) ** 2 for key, value in risks.items()}
    if "energy_target" in group.get("diagnostics", {}).get("candidates", {}):
        output["objectives"] = forecasts.objective_risks(group, prior["reference"], dictionary, diag)
    return output


def panel_summary(root):
    """Pool raw numerator and denominator values before forming panel ratios."""

    def read(g, key):
        return json.loads((g / f"{key}.json").read_text())

    dirs = [root / f"F{m}" / f"g{i}" for m in range(1, 5) for i in range(5)]
    rows = [{key: read(g, key) for key in ("t0", "t1", "joint", "validate", "t2", "score")} for g in dirs]
    proxies = {}
    empirical = np.asarray([r["validate"]["t0"] for r in rows])
    for kind in ("matched-C12", "matched-C1", "cross-C12", "cross-C1", "uncorrected", "off24"):
        keys = [kind] if kind == "off24" else [f"{kind}-{i}" for i in range(16)]
        forecast = np.array([[r["t0"][k]["J"] for k in keys] for r in rows]).mean(1)
        choices = forecast.argmin(1)
        selected = empirical[np.arange(len(rows)), choices]
        proxies[kind] = dict(
            best=int((choices == empirical.argmin(1)).sum()),
            kept=int((choices == 0).sum()),
            validation_ratio=selected.sum() / empirical[:, 0].sum(),
            mean_ratio=np.mean(selected / empirical[:, 0]),
            forecast_ratios=forecast.sum(0) / forecast[:, 0].sum(),
            mae_same=np.mean(abs(forecast[:, 1] / forecast[:, 0] - empirical[:, 1] / empirical[:, 0])),
        )
    v1 = np.asarray([r["validate"]["t1"] for r in rows])
    signed = np.asarray([r["validate"]["signed"] for r in rows])
    t2 = {k: sum(r["t2"][k] for r in rows) for k in ("baseline", "same_family", "cross_family", "mv")}
    gain = t2["baseline"] - t2["mv"]
    objectives = [r["t2"]["objectives"] for r in rows if "objectives" in r["t2"]]
    objective_ratios = {}
    if objectives:
        if len(objectives) != len(rows):
            raise ValueError("Incomplete objective comparison")
        for key, subset in [("panel", objectives)] + [
            (f"F{i+1}", objectives[5*i:5*i+5]) for i in range(4)
        ]:
            denominator = sum(x["ss"] for x in subset)
            objective_ratios[key] = {k: sum(x[k] for x in subset) / denominator for k in subset[0]}
    predicted = [v for r in rows for v in r["joint"]["forecast"].values()]
    measured = [r["validate"]["joint"] for r in rows]

    def joint_ratio(values):
        return sum(x["joint"] for x in values) / sum(x["off"] for x in values)

    ratios = {}
    for count in (3, 4):
        for weak in ("32", "96"):
            for mode in ("matched", "cross", "average", "cross_average"):
                units = [
                    s["raw"]
                    for r in rows[: count * 5]
                    for s in r["score"][weak]["scores"]
                    if s["mode"] == mode
                ]
                expected = count * (4 if mode in ("average", "cross_average") else 16)
                if len(units) != expected * 5:
                    raise ValueError(f"Incomplete pairing {weak}-{mode}")
                baseline = sum(u["baseline"]["J"] for u in units)
                ratios[f"{count}-{weak}-{mode}"] = dict(
                    units=len(units) // 5,
                    ratios={k: sum(u[k]["J"] for u in units) / baseline for k in units[0]},
                    better=sum(u["C12"]["J"] < u["C1"]["J"] for u in units) // 5,
                )
    return dict(
        objective_risk_ratios=objective_ratios,
        t0=proxies,
        observed=empirical.sum(0) / empirical[:, 0].sum(),
        t1=dict(
            slope=np.mean([r["t1"]["slope"] for r in rows], axis=0),
            positive_bounds=np.sum([[b["lower"] > 0 for b in r["t1"]["bounds"]] for r in rows], axis=0),
            validation=signed.sum(0) / v1[:, 0].sum(),
        ),
        joint=dict(predicted=joint_ratio(predicted), measured=joint_ratio(measured)),
        t2=dict(
            ratios={k: v / t2["baseline"] for k, v in t2.items()},
            same_share=(t2["baseline"] - t2["same_family"]) / gain if gain else None,
        ),
        pairings=ratios,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "fit",
            "score",
            "sweep",
            "t0",
            "t1",
            "joint",
            "validate",
            "t2",
            "curves",
            "summary",
            "budget",
        ],
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    stage = args.stage
    required = {"score": 1, "sweep": 1, "t0": 1, "joint": 1, "validate": 3, "t2": 1}.get(stage, 0)
    if len(args.prior or []) != required:
        parser.error(f"{stage} requires {required} prior files")
    inputs = [json.loads(p.read_text()) for p in args.prior or []]
    prior = dict(zip(("t0", "t1", "joint"), inputs)) if stage == "validate" else next(iter(inputs), None)
    if stage == "fit":
        result = fit(args.input)
    elif stage in ("score", "sweep"):
        result = score(args.input, prior, sweep=stage == "sweep")
    elif stage == "budget":
        from .physical.comparators import budget_report

        result = budget_report(json.loads(args.input.read_text()))
    elif stage == "summary":
        result = panel_summary(args.input)
    elif stage == "curves":
        records = json.loads(args.input.read_text())
        result = panel_curves(records)
        result["crossfit"] = crossfit_summary(records)
    else:
        result = group_stage(stage, args.input, prior)
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
