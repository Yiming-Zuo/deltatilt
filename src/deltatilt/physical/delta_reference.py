"""Shared reference moments and their joint uncertainty, for measured or simulated input rows."""

import numpy as np
from .paired_delta import control_pilot, nested_reference, reference_columns


class ReferenceMoments:
    def __init__(
        self,
        pilot_hf,
        pilot_ml,
        pilot_t,
        cheap_ml,
        cheap_t,
        masses,
        cov_log_masses,
        quotas,
        *,
        mixture_weights=None,
        use_control=True,
        known_density_controls=False,
        diagnostic_indices=(),
    ):
        self.masses, self.cov, self.quotas = map(
            np.asarray, (masses, cov_log_masses, quotas)
        )
        self.use_control = use_control
        self.mixing = mixture_weights
        self.primary = (
            list(range(len(quotas)))
            if mixture_weights is None
            else list(np.flatnonzero(np.asarray(mixture_weights) > 0))
        )
        tested = sorted(set(self.primary) | set(diagnostic_indices))
        if any(j < 0 or j >= len(quotas) for j in tested):
            raise ValueError("Reference risk diagnostic index out of range")
        self.cols = [0, 1] + [2 + 2 * i + r for i in tested for r in (0, 1)]
        self.offset_g, self.offset_h = float(np.max(pilot_hf)), float(np.max(pilot_ml))
        self.gpilot = reference_columns(
            pilot_hf - self.offset_g,
            pilot_t,
            self.masses,
            self.quotas,
            mixture_weights=self.mixing,
        )[0]
        self.hpilot = reference_columns(
            pilot_ml - self.offset_h,
            pilot_t,
            self.masses,
            self.quotas,
            mixture_weights=self.mixing,
        )[0]
        self.b, self.corr = control_pilot(self.gpilot, self.hpilot)
        if not use_control:
            self.b = np.zeros_like(self.b)
            self.corr = np.full_like(self.corr, np.nan)
        self.unit_ids = [0, *[i + 1 for i in self.primary]]
        self.unit_beta = []
        if use_control and known_density_controls:
            u, _ = self._unit_values(pilot_t)
            for r in (0, 1):
                x = u[:, r] - u[:, r].mean(0)
                y = self.hpilot[:, r::2] - self.hpilot[:, r::2].mean(0)
                scale = np.sqrt(np.mean(x * x, axis=0))
                scale[scale < 1e-10] = 1.0
                xs = x / scale
                # Pilot-frozen regularization in standardized coordinates, also safe for duplicate adopted states.
                beta = np.linalg.solve(
                    xs.T @ xs + 0.01 * len(xs) * np.eye(xs.shape[1]), xs.T @ y
                )
                self.unit_beta.append(beta / scale[:, None])
        self.cheap_t = np.asarray(cheap_t)
        raw_cheap = []
        cols = []
        first = []
        self.sum_jac = 0.0
        for i in range(0, len(cheap_ml), 1024):
            h, j = reference_columns(
                cheap_ml[i : i + 1024] - self.offset_h,
                self.cheap_t[i : i + 1024],
                self.masses,
                self.quotas,
                mixture_weights=self.mixing,
            )
            raw_cheap.append(h)
            if self.unit_beta:
                h, j = self._adjust_known(h, j, self.cheap_t[i : i + 1024])
            cols.append(h)
            self.sum_jac = self.sum_jac + j.sum(0)
            if i < 1024:
                first.append(j)
        self.h = np.vstack(cols)
        self.raw_h = np.vstack(raw_cheap) if self.unit_beta else self.h
        self.prefix_jac = np.concatenate(first)

    def _unit_values(self, tilts):
        """q_jR/r_R has known conditional mean one for exact regional masses."""
        zeros = np.zeros(tilts.shape[:2])
        w, jac = reference_columns(
            zeros,
            tilts,
            self.masses,
            self.quotas,
            include_risks=False,
            mixture_weights=self.mixing,
        )
        ids = self.unit_ids
        unit = w[:, :, None] * np.exp(-tilts[:, :, ids]) / self.masses[ids].T
        grads = unit[:, :, :, None] * (jac / w[:, :, None])[:, :, None, :]
        for r in (0, 1):
            for k, j in enumerate(ids):
                grads[:, r, k, 2 * j + r] -= unit[:, r, k]
        return unit, grads

    def _adjust_known(self, values, jac, tilts, target=False):
        unit, grads = self._unit_values(tilts)
        v, j = values.copy(), jac.copy()
        for r in (0, 1):
            beta = self.unit_beta[r]
            if target:
                beta = beta * self.b[r::2]
            v[:, r::2] -= (unit[:, r] - 1) @ beta
            j[:, r::2] -= np.einsum("nkd,kj->njd", grads[:, r], beta, optimize=True)
        return v, j

    def look(self, hf, *, rt=0.59616, population_scope="molecule"):
        n = len(hf)
        M = len(self.h)
        if n > len(self.prefix_jac) or n >= M:
            raise ValueError("Unsupported reference prefix")
        g, j = reference_columns(
            hf - self.offset_g,
            self.cheap_t[:n],
            self.masses,
            self.quotas,
            mixture_weights=self.mixing,
        )
        raw_g = g
        if self.unit_beta:
            g, j = self._adjust_known(g, j, self.cheap_t[:n], target=True)
        c = self.b * (1 - n / M)
        a = self.prefix_jac[:n].sum(0)
        J = j.mean(0) + c[:, None] * ((self.sum_jac - a) / (M - n) - a / n)
        common = dict(
            rt=rt,
            extra_covariance=J @ self.cov @ J.T,
            population_scope=population_scope,
            use_control=self.use_control,
            raw_tail_data=(raw_g, self.raw_h),
        )
        stats = nested_reference(g, self.h, self.b, primary_columns=[0, 1], **common)
        all_ok = stats["eligible"]
        if all_ok and len(self.cols) > 2:
            joint = nested_reference(
                g, self.h, self.b, primary_columns=self.cols[2:], **common
            )
            all_ok = joint["eligible"]
            stats["risk_tails"] = joint["tails"]
        stats["risk_tail_eligible"] = bool(all_ok)
        stats.update(
            n_hf=2 * n,
            n_cheap=2 * M,
            M_over_n=M / n,
            control_coefficients=self.b.tolist(),
            c_gh=[float(x) if np.isfinite(x) else None for x in self.corr],
            known_density_controls=bool(self.unit_beta),
            normalizer_gradient=J.tolist(),
            energy_offsets=[self.offset_g, self.offset_h],
        )
        stats["prefix_c_gh"] = (
            [
                float(x) if np.isfinite(x) else None
                for x in control_pilot(raw_g, self.raw_h[:n])[1]
            ]
            if self.use_control
            else [None] * g.shape[1]
        )
        if not stats["eligible"]:
            return stats
        v = np.asarray(stats["integrals"])
        C = np.asarray(stats["covariance"])
        p = stats["p"]
        pref = (p * (1 - p)) ** 2
        dp = np.array([1 - p, -p]) / sum(v[:2])
        risks = []
        grads = []
        for j, q in enumerate(self.quotas):
            sl = slice(2 + 2 * j, 4 + 2 * j)
            Z = np.array([q, 1 - q])
            k2 = v[sl] / v[:2] ** 2
            u = np.sum((k2 - 1) / Z)
            jac = np.zeros(len(v))
            jac[:2] = 2 * p * (1 - p) * (1 - 2 * p) * dp * u - pref * 2 * k2 / (
                v[:2] * Z
            )
            jac[sl] = pref / (v[:2] ** 2 * Z)
            value = pref * u
            sd = np.sqrt(max(0.0, jac @ C @ jac))
            risks.append(
                {"point": float(value), "halfwidth": float(stats["risk_critical"] * sd)}
            )
            grads.append(jac)
        stats["state_risks"] = risks
        stats["risk_gradients"] = np.asarray(grads).tolist()
        stats["reference_precision_ok"] = bool(
            all_ok
            and stats["p_halfwidth"] <= 0.005
            and stats["free_energy_halfwidth"] <= 0.02
            and all(
                risks[i]["point"] > 0
                and risks[i]["halfwidth"] <= 0.05 * risks[i]["point"]
                for i in self.primary
            )
        )
        return stats
