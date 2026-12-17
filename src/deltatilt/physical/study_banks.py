"""Optional research streams, disjoint from panel deployment and its cost accounting."""

import numpy as np
from ..runtime import atomic_npz
from ..sampling.rejection import regional_sample


def export_banks(workflow, groups):
    from ..physical_workflow import load_data, save_data
    from .calibration import CalibrationData

    domain = workflow.domain
    base = workflow.base
    root = workflow.directory

    def geometry(path, y, ids):
        atomic_npz(path, xyz=domain.to_cartesian(y), numbers=domain.atomic_numbers, sample_ids=ids)

    def draw(role, size, group, stream, *, labels=False, sources=False):
        rng = np.random.default_rng(
            np.random.SeedSequence([workflow.seed, workflow.code, group, 917, stream])
        )
        y = np.vstack(
            [
                regional_sample(
                    base,
                    lambda x: np.empty((len(x), 0)),
                    [],
                    r,
                    size // 2,
                    rng,
                    stream_id=role,
                    max_proposals=workflow.config["limits"]["max_rejection_proposals"],
                ).y
                for r in (0, 1)
            ]
        )
        ids = 6 * 10**15 + workflow.code * 10**11 + group * 10**9 + stream * 10**7 + np.arange(size)
        uid = f"study/{role}/g{group}"
        log_f = workflow.queries.hf_values(y, role=uid)[1] if labels else np.full(size, np.nan)
        u = np.empty((size, 0))
        if sources:
            cols = workflow.queries.source_query(y, role=uid)
            u = np.column_stack([cols[i] for i in range(4)])
        return CalibrationData(
            y, domain.region(y), log_f, base.log_pre(y), domain.log_jacobian(y), u, ids, role
        )

    for stream, (role, n) in enumerate((("fit", 16384), ("evaluation", 32768), ("normalization", 32768))):
        pool = draw(role, n, 0, stream, labels=role == "evaluation")
        save_data(root / f"{role}.npz", pool)
        geometry(root / f"{role}-xyz.npz", pool.y, pool.sample_ids)
    extra = 0
    if workflow.code == 4:
        extra = 16384
        design = draw("design", extra, 0, 5, labels=True)
        save_data(root / "design.npz", design)
        geometry(root / "design-xyz.npz", design.y, design.sample_ids)
    for row in groups:
        group = row["group"]
        folder = root / f"g{group}"
        for role in ("optimization", "calibration", "validation"):
            data = load_data(folder / f"{role}.npz")
            legal = np.isin(data.region, (0, 1))
            geometry(folder / f"{role}-xyz.npz", data.y[legal], data.sample_ids[legal])
        save_data(folder / "normalization.npz", draw("normalization", 262144, group, 3, sources=True))
        save_data(folder / "diagnostic.npz", draw("diagnostic", 65536, group, 4, labels=True, sources=True))
    return {"status": "complete", "research_dft_labels": 32768 + 65536 * len(groups) + extra}
