"""One fixed proposal bank per scientific role, with covariance over complete antithetic pairs."""

import json
import time
from pathlib import Path
import numpy as np
from .banks import BankManager
from .physical.calibration import CalibrationData
from .physical.paired_delta import bank_moments
from .runtime import atomic_json, atomic_npz


class DeltaBankManager(BankManager):
    def evaluate(
        self,
        candidates,
        role,
        batch=0,
        *,
        method_requirements=None,
        stop_callback=None,
        **kwargs
    ):
        folder = self._role_directory(role, batch)
        folder.mkdir(parents=True, exist_ok=True)
        start_time = time.perf_counter()
        count = self.looks[0] // 2
        self._ensure_pairs(role, batch, count)
        begin = 0
        if role == "calibration_bank":
            begin, count = json.loads(
                (self.directory / "calibration-partition.json").read_text()
            )["certificate_pair_slice"]
        active = {n: c for n, c in candidates.items() if c.status == "ok"}
        names = list(active)
        required = sorted({i for c in active.values() for i in c.required_sources()})
        qstart = time.perf_counter()
        raw = self._data(
            role, batch, begin, count, required=required, phase="fixed_delta_norm"
        )
        query_span = time.perf_counter() - qstart
        mask = np.isin(raw.region, (0, 1))
        selected = CalibrationData(
            raw.y[mask],
            raw.region[mask],
            raw.log_f[mask],
            raw.log_pre[mask],
            raw.log_jac[mask],
            raw.source_u[mask],
            raw.sample_ids[mask],
            role=raw.role,
        )
        tilts = np.zeros((len(names), len(mask)))
        features = []
        fold_masses = {}
        for j, n in enumerate(names):
            tic = time.perf_counter()
            c = active[n]
            if c.name != "base":
                phi = c.features(self.dictionary, selected)
                tilts[j, mask] = phi @ c.alpha
                if role == "calibration_bank" and len(c.fold_alpha) == 4:
                    values = np.exp(-phi @ np.asarray(c.fold_alpha).T)
                    fold_masses[n] = np.column_stack([
                        values[selected.region == r].sum(axis=0) / len(mask) for r in (0, 1)
                    ]).tolist()
            features.append({"candidates": [n], "seconds": time.perf_counter() - tic})
        ids = np.arange(len(mask)) // 2
        tic = time.perf_counter()
        masses, cov = bank_moments(raw.region, tilts, ids)
        certs = {}
        path = folder / "fixed-observations.npz"
        atomic_npz(
            path,
            region=raw.region,
            tilts=tilts,
            pair_ids=ids,
            names=np.asarray(names),
            log_mass_covariance=cov,
            masses=masses,
        )
        for j, n in enumerate(names):
            m = masses[j]
            C = cov[2 * j : 2 * j + 2, 2 * j : 2 * j + 2]
            sd = np.sqrt(np.maximum(0, np.diag(C)))
            var = float(max(0, C[0, 0] + C[1, 1] - 2 * C[0, 1]))
            lr = float(np.log(m[0] / m[1]))
            half = 1.959963984540054 * np.sqrt(var)
            certs[n] = {
                "estimates": m.tolist(),
                "intervals": [
                    {
                        "low": float(x * np.exp(-1.96 * s)),
                        "high": float(x * np.exp(1.96 * s)),
                        "status": "ok",
                    }
                    for x, s in zip(m, sd)
                ],
                "log_ratio_interval": {
                    "low": lr - half,
                    "high": lr + half,
                    "status": "ok",
                },
                "point_gate": True,
                "point_error": float(half),
                "log_ratio_variance": var,
                "method": "paired_delta",
                "bank_file": str(path),
                "bank_name": n,
            }
            if n in fold_masses:
                certs[n]["fold_masses"] = fold_masses[n]
            elif n == "base":
                certs[n]["fold_masses"] = [m.tolist()] * 4
        for n in candidates.keys() - active.keys():
            certs[n] = {"point_gate": False, "status": "candidate_unavailable"}
        elapsed = time.perf_counter() - tic
        if stop_callback is not None:
            stop_callback(certs, 0)
        counts = self._costs(role, batch, count)
        look = {
            "proposals": self.looks[0],
            "certificates": certs,
            "counters": counts,
            "feature_events": features,
            "certificate_seconds": {n: 0.0 for n in names},
            "overhead_events": [
                {"component": "joint_covariance_and_save", "seconds": elapsed}
            ],
        }
        result = {
            "status": "ok",
            "method": "paired_delta",
            "point_gate": all(c["point_gate"] for c in certs.values()),
            "certificates": certs,
            "looks": [look],
            "method_stops": dict.fromkeys(("ss", "mv"), 0),
            "controls_seconds": {
                **dict.fromkeys(names, 0.0),
                "common_overhead_seconds": 0.0,
            },
            "timing_scope": "algorithm_components_and_block_overheads",
            "bank_file": str(path),
            "counters": counts,
            "measured_read_query_span": query_span,
            "wall_seconds": time.perf_counter() - start_time,
        }
        atomic_json(folder / "result.json", result)
        return result
