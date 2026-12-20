import numpy as np
import pytest
from deltatilt.physical import comparators as cv, forecasts as fc, reuse
from deltatilt.physical.calibration import CalibrationData, Candidate
from deltatilt.physical.dictionary import Dictionary
from deltatilt.mechanism import bridge as br, homologous as hm
from deltatilt.mechanism.spectral import error_gram


def sample(n=256, offset=0, role="calibration"):
    rng = np.random.default_rng(625 + offset)
    y = rng.uniform(-1, 1, (n, 2))
    r = np.arange(n) % 2
    x = y[:, 0]
    z = y[:, 1]
    u = np.column_stack([x, z, x * z, x**2])
    return CalibrationData(
        y,
        r,
        -(0.7 * x + 0.5 * z - 0.2 * x * z + 1.2),
        np.zeros(n),
        np.zeros(n),
        u,
        np.arange(n) + offset,
        role,
    )


def dictionary(d):
    return Dictionary.fit(
        d.y, d.source_u, d.log_pre, d.log_jac, np.array([[-1, 1], [-1, 1]]), np.zeros(2, bool)
    )


def test_unbalanced_reuse_and_shift():
    early = (np.array([0, 0, 1, 1]), np.log([1, 3, 2, 4]), np.log([1, 2, 3, 1]))
    prod = (np.array([0, 1, 1, 1]), np.log([4, 1, 2, 3]), np.log([2, 2, 1, 1]))
    res = reuse.estimates(early, prod, [1, 1], [0.5, 0.5])
    np.testing.assert_allclose(np.exp(res["P"]["log_integrals"]), [4, 7 / 6])
    np.testing.assert_allclose(np.exp(res["F"]["log_integrals"]), [3, (3 + 7 / 6) / 2])
    np.testing.assert_allclose(
        np.exp(res["M"]["log_integrals"]), [1 / 4 + 3 / 3 + 4 / 3, 2 / 4 + 4 / 8 + 1 / 5 + 2 / 8 + 3 / 8]
    )
    for t in (early, prod):
        t[1][:] += 900
    for k, row in reuse.estimates(early, prod, [1, 1], [0.5, 0.5]).items():
        assert row["population"] == pytest.approx(res[k]["population"])
    assert reuse.equal_error([100, 400], [4, 1], 2)["labels"] == pytest.approx(200)
    assert reuse.equal_error([100, 400], [4, 1], 0.1)["bound"] == "lower"


def test_jobs_graph_and_prediction_order():
    jobs = list(hm.jobs())
    assert len(set(map(hm.name, jobs))) == 144
    assert hm.seeds("test", 0, 96, 2, 1024) == hm.seeds("test", 0, 128, 1, 1024)
    assert hm.seeds("test", 0, 96, 2, 1024) != hm.seeds("fit", 0, 96, 1, 1024)
    assert hm.graph_key("CC[C@H](O)CO") == hm.graph_key("OCC(O)CC")
    with pytest.raises(ValueError):
        hm.graph_key("C1CC1")
    with pytest.raises(ValueError):
        hm.graph_key("CCl")


def test_spectral_forecast_and_pairing():
    x = np.random.default_rng(122).normal(size=(512, 5))
    x -= x.mean(0)
    q = np.linalg.qr(x)[0]
    gram = error_gram([hm.COUNTS[1, c] for c in hm.WIDTHS], 0.9, 1.1)
    u = np.linalg.cholesky(gram) @ q.T * np.sqrt(len(q))
    fit = np.repeat(np.tile(u, 2)[None], 12, axis=0)
    r = np.repeat([0, 1], 512)
    out = br.forecast(np.zeros((4, 1024)), fit, r, np.zeros(1024))
    assert out["spectral"]["gamma"] == pytest.approx(1.1, abs=1e-5)
    assert out["steps"]["96-matched"]["C12"] == pytest.approx(out["steps"]["96-cross"]["C1"])
    s = x[:16]
    pairs = list(br.pairings(s, s))
    assert len(pairs) == 40
    np.testing.assert_allclose(pairs[16][-1], s[0] - s[8])
    np.testing.assert_allclose(pairs[-1][2], s[-4:].mean(0))
    for i in range(4):
        assert pairs[32+i][:2] == ("average", i)
        np.testing.assert_allclose(pairs[32+i][-1], 0)
        assert pairs[36+i][:2] == ("cross_average", i)
        j = (i+2) % 4
        np.testing.assert_allclose(pairs[36+i][-1], s[i*4:i*4+4].mean(0)-s[j*4:j*4+4].mean(0))
    assert br.pairing_shift(s, s, np.zeros(5), np.array([0, 0, 1, 1, 1]))["0.5"].shape == (16, 15)


def test_bridge_score_and_no_overlap():
    def block(i):
        d = sample(256, i)
        return br.Sample(d.sample_ids, d.region, d.log_f, -d.log_f + d.y[:, 0], d.y[:, 0])

    score = br.score_pair(dict(C1=-1, C12=-1), block(0), block(300), block(600), block(900), 0, 1)
    assert score["raw"]["validated"]["step"] == pytest.approx(-1)
    assert score["raw"]["validated"]["Q"] == pytest.approx(0)
    with pytest.raises(ValueError):
        br.score_pair({}, block(0), block(0), block(600), block(900), 0, 1)


def test_forecast_derivative_and_lower_bound():
    d = sample()
    dic = dictionary(d)
    ss = Candidate("ss", np.r_[1.9, np.zeros(129)])
    phi = d.source_u[:, :2]
    res = fc.after_single(ss, dic, d, d, phi, phi)
    b = ss.features(dic, d) @ res["alpha"]
    assert np.linalg.norm(res["alpha"], 1) == pytest.approx(1.6)
    for i, bound in enumerate(res["bounds"]):

        def risk(x):
            return br.mismatch(d.log_f, b + x * phi[:, i], d.region)["J"]

        assert (np.log1p(risk(1e-5)) - np.log1p(risk(-1e-5))) / 2e-5 == pytest.approx(res["slope"][i])
        assert risk(0) - risk(bound["step"]) >= bound["lower"] - 1e-10
    out = fc.before_labels(-d.log_f, np.zeros(256), d.region, phi)
    assert out["J"] == fc.held_out(d.log_f, d.region, phi, phi, d.region)
    assert (
        len(
            list(
                fc.proxies(
                    {hm.name(j): d.log_f for j in hm.jobs()},
                    {"96-" + k: dict(C1=1, C12=2) for k in ["matched", "cross"]},
                    d.log_f,
                )
            )
        )
        == 81
    )


def test_controls_and_indirect():
    d = sample()
    cheap = sample(1024, 300)
    main = sample(512, 300)
    main = CalibrationData(**{k: v[:512] if isinstance(v, np.ndarray) else v for k, v in vars(cheap).items()})
    for model in (cv.source_control(d), cv.source_control(d, 3, True), cv.source_control(d, 4)):
        np.testing.assert_allclose(model(cheap), -cheap.log_f, atol=1e-11)
        out = cv.nested_cv(model, d, d.log_pre, main, main.log_pre, cheap, cheap.log_pre)
        assert out["population"] == pytest.approx(cv.integrate(cheap, cheap.log_pre)["population"])
        assert cv.combine(out, out)["population"] == pytest.approx(out["population"])
    dic = dictionary(d)
    kernel = cv.kernel_control(d, dic)
    assert kernel.penalty in (0.001, 0.01, 0.1, 1.0)
    assert np.isfinite(kernel(main)).all()
    decision, tilt = cv.validate_kernel(kernel, d, main, cheap)
    assert np.abs(tilt(main)).max() <= 2
    rng = np.random.default_rng(3)
    out = cv.indirect(
        lambda x: np.zeros(len(x.region)), cheap, cheap, lambda ix: np.zeros(len(ix)), rng, n=10, pilot=32
    )
    assert out["population"] == pytest.approx(0.5)
    assert out["chains"][0]["stride"] == 20
    with pytest.raises(ValueError):
        cv.independence_indices(np.zeros(80), rng, n=10, pilot=32)


def test_crossfit_uses_held_out_coefficients():
    d = sample()
    dic = dictionary(d)
    d.log_f[:] = 0
    candidate = Candidate("ss", np.r_[2.0, np.zeros(129)], fold_alpha=[np.zeros(130)] * 4)
    from deltatilt.config import load_preset

    settings = load_preset("physical")["physical"]
    cert = {"fold_masses": np.full((4, 2), 0.5), "log_ratio_variance": 0}
    assert reuse.crossfit_plan(candidate, d, dic, cert, [0.5, 0.5], settings, 0.59616)["n_star"] == 512
    cert["fold_masses"] *= 2
    assert reuse.crossfit_plan(candidate, d, dic, cert, [0.5, 0.5], settings, 0.59616)["n_star"] == 8192


def test_comparator_workflow(tmp_path):
    from types import SimpleNamespace

    def sources(y, **kw):
        x, z = y.T
        return dict(enumerate([x, z, x * z, x * x]))

    def labels(y, **kw):
        x, z = y.T
        return None, -(0.07 * x + 0.05 * z - 0.02 * x * z), None

    domain = SimpleNamespace(
        valid=lambda y: np.ones(len(y), bool),
        region=lambda y: (y[:, 0] > 0).astype(int),
        log_jacobian=lambda y: np.zeros(len(y)),
    )
    base = SimpleNamespace(
        sample_pre=lambda n, rng: rng.uniform(-1, 1, (n, 2)),
        log_pre=lambda y: np.zeros(len(y)),
        domain=domain,
        dimension=2,
    )
    runner = SimpleNamespace(
        seed=12,
        code=1,
        base=base,
        domain=domain,
        queries=SimpleNamespace(source_query=sources, hf_values=labels),
        config={"limits": {"max_rejection_proposals": None}},
    )
    cal = sample()
    held = sample(512, 512)
    for d in (cal, held):
        d.y[:, 0] = np.abs(d.y[:, 0]) * (2 * d.region - 1)
        d.source_u[:] = np.column_stack(list(sources(d.y).values()))
        d.log_f[:] = labels(d.y)[1]
    file = tmp_path / "prod.npz"
    prod = sample(512, 2048)
    np.savez(file, y=prod.y, sample_ids=prod.sample_ids, log_f=labels(prod.y)[1])
    result = cv.run_comparators(
        runner,
        0,
        0,
        cal,
        held,
        dictionary(cal),
        Candidate("base", np.array([])),
        [0.5, 0.5],
        [0.5, 0.5],
        file,
        cheap_count=15000,
        chain_pilot=128,
    )
    assert len(result) == 12
    assert all(0 < row["population"] < 1 for row in result.values())


def test_staged_forecasts(tmp_path):
    from deltatilt.study import group_stage
    from deltatilt.physical_workflow import save_data
    from deltatilt.runtime import atomic_json
    from deltatilt.physical.calibration import SearchGrid

    folder = tmp_path / "g0"
    folder.mkdir()
    opt = sample(512, 1000, "optimization_bank")
    atomic_json(folder / "dictionary.json", dictionary(opt).to_dict())
    save_data(folder / "optimization.npz", opt)
    np.savez(
        folder / "optimization-models.npz",
        sample_ids=opt.sample_ids,
        **{hm.name(j): opt.source_u[:, 0] for j in hm.jobs() if j["role"] == "test"},
    )
    prior = {"sample_ids": [-1], "steps": {"96-" + k: dict(C1=0.1, C12=0.1) for k in ("matched", "cross")}}
    t0 = group_stage("t0", folder, prior)
    assert len(t0) == 81
    save_data(folder / "calibration.npz", sample())
    grid = SearchGrid((0,), (1,), (1,), (1.0,), (4,))
    t1 = group_stage("t1", folder, grid=grid)
    joint = group_stage("joint", folder, prior, grid)
    assert len(joint["forecast"]) == 16
    save_data(folder / "validation.npz", sample(512, 2000, "validation"))
    save_data(folder / "normalization.npz", sample(512, 3000, "normalization"))
    result = group_stage("validate", folder, dict(t0=t0, t1=t1, joint=joint))
    assert set(result["joint"]) == {"joint", "off"}
    assert len(result["selected"]) == 81
    assert len(result["signed"]) == 2
    save_data(folder / "diagnostic.npz", sample(65536, 4000, "diagnostic"))
    prior = {
        "reference": {"reference_result": {"p": 0.5}},
        "groups": [
            dict(
                decision=dict(baseline="base"), candidates={"base": Candidate("base", np.zeros(0)).to_dict()}
            )
        ],
    }
    assert set(group_stage("t2", folder, prior, grid)) == {"baseline", "same_family", "cross_family", "mv"}


def test_paired_curves_require_all_runs():
    methods = {
        k: {
            "reuse": {
                str(n): {e: {"population": 0.5 + offset / np.sqrt(n)} for e in "PM"} for n in reuse.PREFIXES
            }
        }
        for k, offset in (("mv", 1), ("ss", 2))
    }
    result = {
        "reference": {"reference_result": {"p": 0.5}},
        "groups": [{"production": [{"methods": methods}] * 4}] * 5,
    }
    panel = {f"F{i}": result for i in range(1, 5)}
    assert reuse.panel_curves(panel)["P"]["ss_at_delta"][0]["labels"] == pytest.approx(2816)
    for row in methods.values():
        row["n_star_cf"] = 1024
        row["endpoints"] = {"equal_budget": {"n": 512}}
    assert cv.budget_report(panel)["ratio_to_delta_P"]["ss_P"] == pytest.approx(4.0)
    assert reuse.crossfit_summary(panel)["label_ratio"] == 1.0
    methods["ss"]["n_star_cf"] = None
    assert reuse.crossfit_summary(panel)["status"] == "unresolved"
    del panel["F4"]
    with pytest.raises(ValueError):
        reuse.panel_curves(panel)


def test_split_requires_explicit_sizes_and_study_flags():
    from deltatilt.config import load_preset, validate_physical_config

    cfg = load_preset("physical")
    p = cfg["physical"]
    p.update(budget_split=[128, 256, 896], calibration=128, validation=256, production=896)
    validate_physical_config(cfg)
    p["study_banks"] = True
    with pytest.raises(ValueError):
        validate_physical_config(cfg)
    p["study_banks"] = "false"
    with pytest.raises(ValueError):
        validate_physical_config(cfg)


def test_bridge_score_all_units(tmp_path):
    from deltatilt.study import score

    folder = tmp_path / "g0"
    folder.mkdir()
    rng = np.random.default_rng(31)
    for idx, role in enumerate(("calibration", "validation", "evaluation", "normalization")):
        path = folder if idx < 2 else tmp_path
        d = sample(32, 1000 + idx * 32)
        np.savez(
            path / f"{role}.npz",
            region=d.region,
            sample_ids=d.sample_ids,
            log_pre=d.log_pre,
            log_jac=d.log_jac,
            log_f=d.log_f,
        )
        np.savez(
            path / f"{role}-models.npz",
            sample_ids=d.sample_ids,
            **{hm.name(j): rng.normal(size=32) * 0.2 for j in hm.jobs() if j["role"] == "test"},
        )
    steps = {
        f"{width}-{mode}": {"C1": 0.4, "C12": 0.3}
        for width in (32, 96)
        for mode in ("matched", "average", "cross", "cross_average")
    }
    result = score(folder, {"steps": steps, "sample_ids": [1, 2]})
    assert len(result["96"]["scores"]) == len(result["32"]["scores"]) == 40
    assert result["96"]["shifts"]["0.5"].size == 240
    angular = result["angular"]
    assert angular["width"] + angular["order"] == pytest.approx(angular["J"][0] - angular["J"][3])


def test_research_streams_are_separate(tmp_path):
    from types import SimpleNamespace
    from deltatilt.physical.study_banks import export_banks
    from deltatilt.physical_workflow import save_data, load_data
    from deltatilt.study import bank

    domain = SimpleNamespace(
        valid=lambda y: np.ones(len(y), bool),
        region=lambda y: (y[:, 0] > 0).astype(int),
        atomic_numbers=[6],
        to_cartesian=lambda y: np.pad(y, ((0, 0), (0, 1)))[:, None, :],
        log_jacobian=lambda y: np.zeros(len(y)),
    )
    base = SimpleNamespace(
        sample_pre=lambda n, rng: rng.uniform(-1, 1, (n, 2)),
        log_pre=lambda y: np.zeros(len(y)),
        domain=domain,
        dimension=2,
    )
    calls = []

    def hf(y, role):
        calls.append((len(y), role))
        return None, -y[:, 0], None

    def sources(y, role):
        return {i: y[:, 0] * i for i in range(4)}

    workflow = SimpleNamespace(
        seed=42,
        code=1,
        directory=tmp_path,
        base=base,
        domain=domain,
        queries=SimpleNamespace(source_query=sources, hf_values=hf),
        config={"limits": {"max_rejection_proposals": None}},
    )
    for i, role in enumerate(("optimization", "calibration", "validation")):
        save_data(tmp_path / "g0" / f"{role}.npz", sample(offset=i * 500))
    report = export_banks(workflow, [{"group": 0}])
    assert report["research_dft_labels"] == sum(n for n, _ in calls) == 98304
    assert len(bank(tmp_path / "fit.npz")["ids"]) == 16384
    assert np.isnan(load_data(tmp_path / "g0/normalization.npz").log_f).all()
    assert np.isfinite(load_data(tmp_path / "g0/diagnostic.npz").log_f).all()


def test_design_orthogonality_norm_and_batch_invariance():
    d = sample()
    g = d.source_u[:, 0] + d.source_u[:, 1]
    x = d.source_u[:, 0]
    design = br.orthogonal_design(g, x, d.region, d.log_f)
    orth = br.orthogonal_field(design, g, x, d.region)
    w = br.weights(d.log_f, d.region)
    for m in br.masks(d.region):
        p = w[m] / w[m].sum()
        assert p @ (orth[m] ** 2) == pytest.approx(p @ (g[m] ** 2))
        assert p @ ((x[m] - p @ x[m]) * orth[m]) == pytest.approx(0, abs=1e-12)
    np.testing.assert_array_equal(orth[::7], br.orthogonal_field(design, g[::7], x[::7], d.region[::7]))


def test_summary_pools_risks_before_dividing(tmp_path):
    from deltatilt.study import panel_summary
    from deltatilt.runtime import atomic_json

    proxies = {
        k: {"J": [2, 1, 3, 4, 5]}
        for k, _ in fc.proxies(
            {hm.name(j): np.ones(2) for j in hm.jobs() if j["role"] == "test"},
            {"96-" + x: dict(C1=0, C12=1) for x in ("matched", "cross")},
            np.ones(2),
        )
    }
    units = [
        dict(mode=k, raw=dict(C1={"J": 2}, C12={"J": 1}, baseline={"J": 4}))
        for k in ("matched", "cross", "average", "cross_average")
        for i in range(4 if k in ("average", "cross_average") else 16)
    ]
    for m in range(1, 5):
        for i in range(5):
            folder = tmp_path / f"F{m}" / f"g{i}"
            atomic_json(folder / "t0.json", proxies)
            atomic_json(folder / "t1.json", dict(slope=[1, 2], bounds=[dict(lower=1), dict(lower=-1)]))
            atomic_json(folder / "joint.json", dict(forecast={"a": dict(joint=1, off=2)}))
            atomic_json(
                folder / "validate.json",
                dict(t0=[4 * m, 1, 2, 3, 4], t1=[2], signed=[1, 2], joint=dict(joint=1, off=3)),
            )
            atomic_json(folder / "t2.json", dict(baseline=m, same_family=1, cross_family=2, mv=0.5,
                objectives=dict(ss=m,energy_target=1.,risk_half=.5)))
            atomic_json(folder / "score.json", {"32": {"scores": units}, "96": {"scores": units}})
    summary = panel_summary(tmp_path)
    assert summary["t0"]["off24"]["validation_ratio"] == pytest.approx(0.1)
    assert summary["t2"]["ratios"]["mv"] == pytest.approx(0.2)
    assert summary["pairings"]["4-96-cross"]["better"] == 64
    assert summary["pairings"]["4-96-cross_average"]["better"] == 16
    assert summary["objective_risk_ratios"]["panel"]["energy_target"] == pytest.approx(.4)
    assert summary["objective_risk_ratios"]["F4"]["risk_half"] == pytest.approx(.125)


def test_shared_error_sweep_uses_fixed_design():
    rng = np.random.default_rng(90)

    def pool(k):
        d = sample(64, 100 * k)
        b = dict(ids=d.sample_ids, region=d.region, log_w=d.log_f, offset=d.log_pre, g=0.2 * d.source_u[:, 0])
        o = {hm.name(j): rng.normal(size=64) * 0.2 + b["g"] for j in hm.jobs()}
        return b, o

    fit, model = pool(0)
    design, dm = pool(1)
    pools, models = zip(*(pool(j) for j in range(2, 6)))
    # Independent replicas with identical means give a known spectral Gram.
    gram = error_gram([hm.COUNTS[1, c] for c in hm.WIDTHS], 0.9, 1.1)
    x = rng.normal(size=(32, 5))
    q = np.linalg.qr(x - x.mean(0))[0]
    u = np.repeat(np.linalg.cholesky(gram) @ q.T * np.sqrt(32), 2, axis=1)
    for j in hm.jobs():
        if j["role"] == "reference":
            model[hm.name(j)] = fit["g"]
        if j["role"] == "fit":
            model[hm.name(j)] = fit["g"] + u[hm.WIDTHS.index(j["width"])]
    rows = br.shared_sweep(fit, model, pools, models, design, dm)
    assert len(rows) == 20
    assert rows[0]["proxy_kl"] == pytest.approx(0)
    assert rows[0]["aligned"] == rows[0]["orthogonal"]
    assert rows[-1]["proxy_kl"] > 0


def test_cross_average_uses_zero_covariance():
    # Choose the mean Gram so subtracting the known replica noise recovers the exact spectrum.
    x = np.random.default_rng(7).normal(size=(256, 6))
    q = np.linalg.qr(x - x.mean(0))[0].T * 16
    gram = error_gram([hm.COUNTS[1, c] for c in hm.WIDTHS], .9, 1.1)
    amplitude = np.arange(1, 6) * .02
    seeds = np.arange(12.) - 5.5
    seeds /= seeds.std(ddof=1)
    mean = np.linalg.cholesky(gram + np.outer(amplitude, amplitude)/12) @ q[:5]
    fit = mean + seeds[:, None, None] * amplitude[None, :, None] * q[5]
    region = np.repeat([0, 1], 256)
    result = br.forecast(np.zeros((4, 512)), np.tile(fit, 2), region, np.zeros(512))
    assert result["status"] == "ok"
    for width in (32, 96):
        a = result["steps"][f"{width}-average"]
        x = result["steps"][f"{width}-cross_average"]
        assert a["C"] > 0 and x["C"] == 0
        assert x["B"] == pytest.approx(a["B"] + a["C"]/4)
        assert x["H"] == pytest.approx(a["H"] + a["C"]/2)
        assert x["C12"] == pytest.approx(-x["B"]/x["H"])


def test_objective_diagnostic_uses_reference_denominator_and_independent_masses():
    from deltatilt.physical.ablations import DIAGNOSTIC_ENERGY, REFERENCE_ENERGY
    d = sample(65536)
    d.log_f[:] = np.tile([0., 0., np.log(3.), np.log(3.)], 16384)
    candidates = {k: Candidate("base", np.zeros(0)).to_dict() for k in DIAGNOSTIC_ENERGY}
    certs = {k: dict(point_gate=True,estimates=[.4,.4]) for k in ("base", *DIAGNOSTIC_ENERGY)}
    group = dict(group=2, diagnostics=dict(candidates=candidates, constants={"certificates":certs}))
    ref = dict(n_hf=2048,local_ok=True,state_names=["g2/ss"]+["g2/diagnostic/"+k for k in REFERENCE_ENERGY],
               reference_result=dict(p=.5,state_risks=[{"point":v} for v in (.2,.3,.4,.5)]))
    out = fc.objective_risks(group, ref, None, d)
    assert out["ss"] == .2 and out["risk_half"] == .5
    assert out["energy_target"] == pytest.approx(.0625)
    certs["energy_target"]["estimates"] = [.8,.8]
    out = fc.objective_risks(group, ref, None, d)
    assert out["energy_target"] == pytest.approx(.375)
    assert out["energy_target_full"] == pytest.approx(.0625)
