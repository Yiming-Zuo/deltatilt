"""Primitive-level simulation input adapter for Paper 8 Wave 2 physical world studies.

Connects primitive physical world models (internal coordinates, regional base sampler,
4 frozen source energies, control energy, HF target energy, certified log-weight/residual bounds,
and calibrated 1xA100 + Studio Psi4 / GPU4PySCF timing profiles) directly to the REAL
deltatilt pipeline:
  1. Real 128-RBF + 4-source Dictionary.fit and 4-fold CV fit_candidates (C = 256)
  2. Real constant_interval normalizer certification & plan_sample_size (11-point n* menu)
  3. Real build_validation_set & nested_adoption (V = 512, fallback inherits frozen k/8 and n*)
  4. Real coupled rejection sampling for max(512, n*) production with exact per-point densities,
     exact deduplication of shared geometries, stratified_estimate, and deployment_interval
  5. Real 1xA100 + Studio Psi4 (and optional GPU4PySCF) standalone cold-start cost accounting
     via schedule_replay + paired_cost_gate (research reference cost strictly isolated)
  6. Real frozen 4-look defensive-mixture (0.75 q_0 + 0.25 q_bar_adopted) nested-CV reference
     with optional provenance-bound paired control residual certificates, coupled to the
     target-blind frozen adaptive stopping controller in joint_adjudication.py.
  7. Separated primary acceptance checker enforcing exact molecule-ID mapping (P8-巡检-002).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from pathlib import Path
from typing import Protocol, runtime_checkable

import mpmath as mp
import numpy as np
from scipy.special import logsumexp

from .cost_workflow import schedule_replay
from .joint_adjudication import (
    FROZEN_THRESHOLDS,
    METHODS,
    PAPER_MOLECULES,
    REFERENCE_CLAIMS,
    U_REFERENCE_OR_PANEL_UNDECIDED,
    U_VALIDATION_FALLBACK,
    project_joint_reference_claims,
    run_adaptive_reference_stopping,
)
from .molecules import molecule_label
from .panel import RunCertificate, halfwidth_gate, paired_cost_gate
from .panel_workflow import _collect, evaluate_panel
from .physical.calibration import CalibrationData, Candidate, SearchGrid, fit_candidates
from .physical.dictionary import Dictionary
from .physical.estimation import (
    PRODUCTION_MENU,
    RT as DEFAULT_RT,
    deployment_interval,
    plan_sample_size,
    stratified_estimate,
)
from .physical.inference import WeightRangeCertificate, build_validation_set, nested_adoption
from .physical.reference import fit_control_coefficients, reference_integrands
from .physical.statistics import Interval, _IV_LOCK, _iv_float, bounded_mean_interval, constant_interval, oscillation_parameters
from .reference_workflow import (
    _State,
    _auxiliary_bounds,
    _component_budget,
    _control_interval,
    _freeze_laplace,
    _kernel,
    _kernel_bound,
    _kernel_specifications,
    _paired_residual_range,
)
from .runtime import atomic_json, json_value

# Default calibrated 1xA100 (FP64, 6,250 outer FAB rounds) + Studio M2 Ultra Psi4 12x2 timing profile
DEFAULT_FLOW_BUILD_HOURS = {
    "D0": 85.0,
    "F1": 73.19,
    "F2": 64.29,
    "F3": 81.63,
    "F4": 75.07,
}
DEFAULT_STUDIO_HF_SECONDS = {
    "D0": 360.0,   # Studio 6x4 (~60 pts/hr => ~360s/job)
    "F1": 450.0,
    "F2": 420.0,
    "F3": 519.7,   # Studio 12x2 calibrated batch mean
    "F4": 380.1,   # Studio 12x2 calibrated batch mean
}


@dataclass(frozen=True)
class SimulatedTimingProfile:
    """Calibrated standalone cold-start timing & retry contract (provenance='simulated').

    All support bounds (hf_min_seconds, hf_max_seconds, max_attempts) are pre-declared and
    frozen BEFORE any test batch is simulated so S81 certificates are strictly prior, never
    self-certified from observed test batches.
    """

    hardware_label: str = "1xA100-SXM4-40GB_FP64 + Studio_M2_Ultra_Psi4_12x2"
    provenance: str = "simulated"
    flow_build_hours: float = 73.19
    hf_workers: int = 12
    hf_mean_seconds: float = 440.0
    hf_lognormal_sigma: float = 0.12
    hf_min_seconds: float | None = None
    hf_max_seconds: float | None = None
    retry_prob: float = 0.004
    deep_retry_prob: float = 0.0005  # explicit simulated deep-retry tail (3+ attempts)
    max_attempts: int = 5
    source_seconds_per_point_single: float = 0.004
    source_seconds_per_point_mv: float = 0.011
    search_seconds_ss: float = 95.0
    search_seconds_mv_extra: float = 105.0
    constant_bank_seconds_ss: float = 180.0
    constant_bank_seconds_mv_extra: float = 110.0
    validation_overhead_seconds_ss: float = 12.0
    validation_overhead_seconds_mv_extra: float = 10.0
    postprocess_seconds: float = 2.5
    # Optional pre-fixed discrete batch-difference atom law (fixed BEFORE test stream)
    fixed_diff_atoms_hours: tuple[float, ...] | None = None
    fixed_diff_atom_weights: tuple[float, ...] | None = None

    @property
    def effective_hf_min_seconds(self) -> float:
        return float(self.hf_min_seconds) if self.hf_min_seconds is not None else 0.45 * float(self.hf_mean_seconds)

    @property
    def effective_hf_max_seconds(self) -> float:
        return float(self.hf_max_seconds) if self.hf_max_seconds is not None else 2.50 * float(self.hf_mean_seconds)

    @classmethod
    def studio_default(cls, molecule: str) -> "SimulatedTimingProfile":
        workers = 6 if molecule == "D0" else 12
        return cls(
            hardware_label=(
                "1xA100-SXM4-40GB_FP64 + Studio_M2_Ultra_Psi4_6x4"
                if molecule == "D0"
                else "1xA100-SXM4-40GB_FP64 + Studio_M2_Ultra_Psi4_12x2"
            ),
            flow_build_hours=DEFAULT_FLOW_BUILD_HOURS.get(molecule, 73.19),
            hf_workers=workers,
            hf_mean_seconds=DEFAULT_STUDIO_HF_SECONDS.get(molecule, 440.0),
        )


def _substream(master_seed: int, *tags) -> np.random.Generator:
    """Deterministic independent named substream from master_seed (default 1024)."""
    encoded = [int(master_seed)]
    for tag in tags:
        if isinstance(tag, (int, np.integer)):
            encoded.append(int(tag) & 0xFFFFFFFF)
        else:
            acc = 2166136261
            for ch in str(tag).encode("utf-8"):
                acc = ((acc ^ ch) * 16777619) & 0xFFFFFFFF
            encoded.append(acc)
    return np.random.default_rng(np.random.SeedSequence(encoded))


def _simulate_hf_durations(n: int, timing: SimulatedTimingProfile, rng: np.random.Generator) -> dict:
    """Simulate per-query DFT wall durations strictly within the pre-declared generative timing contract."""
    t_min = timing.effective_hf_min_seconds
    t_max = timing.effective_hf_max_seconds
    max_att = max(1, int(timing.max_attempts))
    sigma = float(timing.hf_lognormal_sigma)
    mu = math.log(max(float(timing.hf_mean_seconds), 1e-6)) - 0.5 * sigma * sigma

    def _draw_attempts(size: int) -> np.ndarray:
        if sigma <= 0:
            raw = np.full(size, float(timing.hf_mean_seconds))
        else:
            raw = rng.lognormal(mean=mu, sigma=sigma, size=size)
        return np.clip(raw, t_min, t_max)

    base_times = _draw_attempts(n)
    attempts = np.minimum(max_att, rng.geometric(max(1e-6, 1.0 - float(timing.retry_prob)), size=n))
    if timing.deep_retry_prob > 0 and max_att >= 3:
        deep_mask = rng.random(n) < float(timing.deep_retry_prob)
        if np.any(deep_mask):
            attempts[deep_mask] = np.maximum(
                attempts[deep_mask],
                rng.integers(3, max_att + 1, size=int(deep_mask.sum())),
            )
    total_durations = np.empty(n, dtype=float)
    for i in range(n):
        k = int(attempts[i])
        if k == 1:
            total_durations[i] = base_times[i]
        else:
            total_durations[i] = float(base_times[i] + _draw_attempts(k - 1).sum())
    return {
        "durations": total_durations,
        "attempts": attempts.astype(int),
        "retried_queries": int(np.sum(attempts > 1)),
        "extra_attempts": int(np.sum(attempts - 1)),
        "deep_retry_queries": int(np.sum(attempts >= 3)),
        "provenance": "simulated",
    }


def _simulate_hf_durations_by_query_ids(
    query_ids: list[str],
    timing: SimulatedTimingProfile,
    *,
    master_seed: int,
    mol_code: int,
    group_id: int,
) -> dict:
    """Simulate per-query DFT wall durations deterministically keyed by exact query_id.

    Identical query_ids across coupled SS/MV or shared C/V receive identical (duration, attempts)
    while distinct query_ids have independent, identically distributed durations drawn from the
    exact pre-declared SimulatedTimingProfile law (continuous lognormal + geometric/deep retries).
    """
    n = len(query_ids)
    durations = np.empty(n, dtype=float)
    attempts = np.empty(n, dtype=int)
    cache: dict[str, tuple[float, int]] = {}
    for i, qid in enumerate(query_ids):
        if qid not in cache:
            q_rng = _substream(master_seed, mol_code, group_id, "query_time", str(qid))
            one = _simulate_hf_durations(1, timing, q_rng)
            cache[qid] = (float(one["durations"][0]), int(one["attempts"][0]))
        durations[i], attempts[i] = cache[qid]
    return {
        "durations": durations,
        "attempts": attempts,
        "retried_queries": int(np.sum(attempts > 1)),
        "extra_attempts": int(np.sum(attempts - 1)),
        "deep_retry_queries": int(np.sum(attempts >= 3)),
        "provenance": "simulated",
    }


def timing_query_moments(timing: SimulatedTimingProfile) -> dict:
    """Exact 128-bit outward analytic moments (mean, variance) of one query duration under SimulatedTimingProfile."""
    t_min = float(timing.effective_hf_min_seconds)
    t_max = float(timing.effective_hf_max_seconds)
    max_att = max(1, int(timing.max_attempts))
    t_max_total = float(max_att) * t_max
    sigma = float(timing.hf_lognormal_sigma)
    p_stop = max(1e-6, 1.0 - float(timing.retry_prob))
    p_deep = float(timing.deep_retry_prob) if max_att >= 3 else 0.0

    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            # Exact discrete PMF of K = max(min(max_att, Geom(p_stop)), U) under deep_retry_prob
            p0 = mp.iv.mpf(p_stop)
            q0 = 1 - p0
            pd = mp.iv.mpf(p_deep)
            cdf_prev = mp.iv.mpf(0)
            pmf = []
            for k in range(1, max_att + 1):
                cdf_g = mp.iv.mpf(1) if k == max_att else (1 - q0 ** k)
                if p_deep > 0 and max_att >= 3:
                    cdf_u = mp.iv.mpf(0) if k < 3 else mp.iv.mpf(k - 2) / (max_att - 2)
                    cdf_k = (1 - pd) * cdf_g + pd * cdf_g * cdf_u
                else:
                    cdf_k = cdf_g
                pmf.append(cdf_k - cdf_prev)
                cdf_prev = cdf_k
            ek = sum((mp.iv.mpf(k) * pk for k, pk in enumerate(pmf, start=1)), mp.iv.mpf(0))
            ek2 = sum((mp.iv.mpf(k * k) * pk for k, pk in enumerate(pmf, start=1)), mp.iv.mpf(0))
            vark = ek2 - ek * ek
            vark = mp.iv.mpf([max(0.0, float(vark.a)), max(0.0, float(vark.b))])

            # Exact closed-form moments of single clipped lognormal attempt X in [t_min, t_max]
            if sigma <= 0.0:
                val = min(t_max, max(t_min, float(timing.hf_mean_seconds)))
                ex = mp.iv.mpf(val)
                varx = mp.iv.mpf(0)
            else:
                sig = mp.iv.mpf(sigma)
                mu = mp.iv.log(mp.iv.mpf(max(float(timing.hf_mean_seconds), 1e-6))) - sig * sig / 2
                a_iv, b_iv = mp.iv.mpf(t_min), mp.iv.mpf(t_max)
                sqrt2 = mp.iv.sqrt(2)

                def _phi(z):
                    # Normal CDF Phi(z) is strictly increasing; evaluate endpoints in 160-bit scalar mp
                    # and widen outward by 2^-120 (avoids mp.iv.erf hyp1f1 divergence at |z| > 4).
                    old_dps = mp.mp.dps
                    try:
                        mp.mp.dps = 50
                        z_lo = mp.mp.mpf(z._mpi_[0])
                        z_hi = mp.mp.mpf(z._mpi_[1])
                        lo_v = mp.mp.ncdf(z_lo)
                        hi_v = mp.mp.ncdf(z_hi)
                        pad = mp.mp.power(2, -120)
                        lo_c = max(mp.mp.mpf(0), lo_v - pad)
                        hi_c = min(mp.mp.mpf(1), hi_v + pad)
                        return mp.iv.mpf([mp.nstr(lo_c, 45), mp.nstr(hi_c, 45)])
                    finally:
                        mp.mp.dps = old_dps

                za = (mp.iv.log(a_iv) - mu) / sig
                zb = (mp.iv.log(b_iv) - mu) / sig
                pa = _phi(za)
                pb_tail = 1 - _phi(zb)
                ex = a_iv * pa + b_iv * pb_tail + mp.iv.exp(mu + sig * sig / 2) * (_phi(zb - sig) - _phi(za - sig))
                ex2 = (
                    a_iv * a_iv * pa
                    + b_iv * b_iv * pb_tail
                    + mp.iv.exp(2 * mu + 2 * sig * sig) * (_phi(zb - 2 * sig) - _phi(za - 2 * sig))
                )
                varx = ex2 - ex * ex
                varx = mp.iv.mpf([max(0.0, float(varx.a)), max(0.0, float(varx.b))])

            et_sec = ek * ex
            vart_sec2 = ek * varx + vark * ex * ex
            sec_per_hr = mp.iv.mpf(3600)
            et_hr = et_sec / sec_per_hr
            vart_hr2 = vart_sec2 / (sec_per_hr * sec_per_hr)
            return {
                "mean_seconds_interval": [
                    max(t_min, float(np.nextafter(float(et_sec.a), -math.inf))),
                    min(t_max_total, float(np.nextafter(float(et_sec.b), math.inf))),
                ],
                "mean_hours_interval": [
                    max(t_min / 3600.0, float(np.nextafter(float(et_hr.a), -math.inf))),
                    min(t_max_total / 3600.0, float(np.nextafter(float(et_hr.b), math.inf))),
                ],
                "variance_hours2_upper": max(0.0, float(np.nextafter(float(vart_hr2.b), math.inf))),
                "t_min_hours": t_min / 3600.0,
                "t_max_total_hours": t_max_total / 3600.0,
                "expected_attempts_interval": [float(ek.a), float(ek.b)],
            }
        finally:
            mp.iv.prec = old


def conditional_graham_cost_bounds(
    timing: SimulatedTimingProfile,
    n_ss: int,
    n_mv: int,
    *,
    calibration_n: int = 256,
    validation_n: int = 512,
    is_fallback: bool = False,
    batches: int = 4,
    moments: dict | None = None,
) -> dict:
    """Exact conditional Graham list-scheduling expectation & positive-diff second-moment bounds.

    Shared setup (`flow_build_hours + cal_hf_wall + val_hf_wall`) cancels identically in
    `T_mv - T_ss`. Uses Graham's exact inequality `sum(T)/w <= W(n) <= sum(T)/w + ((w-1)/w)*t_max_total`
    and the universal lemma `E[Z_+^2] <= max(0, E[Z])^2 + Var(Z)` (valid for all `E[Z] in R`).
    """
    mom = timing_query_moments(timing) if moments is None else moments
    mu_lo, mu_hi = mom["mean_hours_interval"]
    var_hi = mom["variance_hours2_upper"]
    t_max_tot = mom["t_max_total_hours"]
    w = max(1, int(timing.hf_workers))
    graham_slack = ((w - 1.0) / w) * t_max_tot

    fixed_ss_hr = (
        float(timing.flow_build_hours)
        + (
            timing.search_seconds_ss + timing.constant_bank_seconds_ss
            + timing.validation_overhead_seconds_ss + timing.postprocess_seconds
            + (calibration_n + validation_n + n_ss) * timing.source_seconds_per_point_single
        ) / 3600.0
    )
    delta_fixed_hr = (
        timing.search_seconds_mv_extra
        + timing.constant_bank_seconds_mv_extra
        + timing.validation_overhead_seconds_mv_extra
        + (calibration_n + validation_n) * (timing.source_seconds_per_point_mv - timing.source_seconds_per_point_single)
        + n_mv * timing.source_seconds_per_point_mv
        - n_ss * timing.source_seconds_per_point_single
    ) / 3600.0

    # Conditional expectation bounds on baseline SS hours E[T_ss | n_ss]
    total_ss_q = int(calibration_n) + int(validation_n) + int(n_ss)
    l_ss_mean = float(np.nextafter(fixed_ss_hr + (total_ss_q * mu_lo) / w, -math.inf))
    u_ss_mean = float(np.nextafter(fixed_ss_hr + (total_ss_q * mu_hi) / w + 3.0 * graham_slack, math.inf))

    # Conditional upper bound on E[(mean_b(T_mv,b - T_ss,b))_+^2 | n_ss, n_mv, is_fallback]
    if is_fallback and int(n_mv) == int(n_ss):
        # Fallback reuses exact same candidate and exact same query durations -> W_mv - W_ss == 0 identically!
        omega = max(0.0, delta_fixed_hr) ** 2
    else:
        n_diff = int(n_mv) - int(n_ss)
        mu_diff = (n_diff * (mu_hi if n_diff >= 0 else mu_lo)) / w
        mu_z_hi = delta_fixed_hr + mu_diff + graham_slack
        var_z_hi = ((int(n_mv) + int(n_ss)) * var_hi) / (max(1, int(batches)) * w * w)
        omega = max(0.0, mu_z_hi) ** 2 + var_z_hi
    omega = float(np.nextafter(max(0.0, omega), math.inf))
    return {
        "baseline_mean_lower_hours": l_ss_mean,
        "baseline_mean_upper_hours": u_ss_mean,
        "positive_diff_second_moment_upper_hours2": omega,
        "delta_fixed_hours": delta_fixed_hr,
    }


@runtime_checkable
class SimulatedMoleculeWorld(Protocol):
    """Primitive interface implemented by Wave 2 simulated physical worlds."""

    molecule: str
    bounds: np.ndarray
    periodic: np.ndarray
    rt: float
    base_masses: tuple[float, float]
    log_v_bounds: np.ndarray
    control_log_v_bounds: np.ndarray
    paired_log_ratio_bounds: np.ndarray | None
    timing: SimulatedTimingProfile

    def sample_base_region(self, region: int, n: int, rng: np.random.Generator) -> dict: ...
    def sample_base_valid(self, n: int, rng: np.random.Generator) -> dict: ...
    def evaluate_sources(self, y: np.ndarray, region: np.ndarray) -> np.ndarray: ...
    def evaluate_control(self, y: np.ndarray, region: np.ndarray) -> np.ndarray: ...
    def evaluate_hf(self, y: np.ndarray, region: np.ndarray) -> np.ndarray: ...
    def input_identity(self) -> dict: ...


@dataclass
class ContinuousMixtureWorld:
    """Self-contained continuous-domain primitive world for tests and Wave 2 prototyping.

    Lives on a d-dimensional box with a periodic primary torsion coordinate y[:, -1] in [-pi, pi],
    region C = (|phi| < pi/2), region O = (|phi| >= pi/2), uniform base proposal q_0 over each
    region (so log_pre is exact constant -log(volume) and A_C(0) = A_O(0) = 0.5), exact positive
    Jacobian, 4 correlated frozen sources, GFN2-xTB-like control potential with certified paired
    log-ratio bounds, and exact HF target energy.
    """

    molecule: str
    dimension: int = 6
    rt: float = DEFAULT_RT
    region_c_energy_shift: float = 0.0
    common_error_scale: float = 0.55
    diff_signal_scale: float = 0.45
    control_discrepancy_scale: float = 0.08
    source_noise_scales: tuple[float, float, float, float] = (0.12, 0.25, 0.28, 0.20)
    timing: SimulatedTimingProfile = field(default=None)
    provenance: str = "simulated"

    def __post_init__(self):
        if self.timing is None:
            self.timing = SimulatedTimingProfile.studio_default(self.molecule)
        lows = np.concatenate([np.full(self.dimension - 1, -1.0), np.array([-np.pi])])
        highs = np.concatenate([np.full(self.dimension - 1, 1.0), np.array([np.pi])])
        self.bounds = np.column_stack([lows, highs])
        self.periodic = np.array([False] * (self.dimension - 1) + [True], dtype=bool)
        self.volume = float(np.prod(highs - lows))
        self.log_pre_const = -math.log(self.volume)
        self.base_masses = (0.5, 0.5)

        # Deterministic smooth basis coefficients per molecule
        code = int(self.molecule[1:]) if self.molecule.startswith("F") else 0
        rng = np.random.default_rng(7000 + 97 * code)
        self._w_true = rng.normal(0.0, 0.35, size=self.dimension - 1)
        self._w_common = rng.normal(0.0, 1.0, size=self.dimension - 1)
        self._w_common /= max(float(np.linalg.norm(self._w_common)), 1e-8)
        self._w_diff = rng.normal(0.0, 1.0, size=self.dimension - 1)
        self._w_diff /= max(float(np.linalg.norm(self._w_diff)), 1e-8)
        self._w_ctrl = rng.normal(0.0, 1.0, size=self.dimension - 1)
        self._w_ctrl /= max(float(np.linalg.norm(self._w_ctrl)), 1e-8)

        # Compute rigorous analytic global bounds on log(f_HF/q_pre), log(f_ctrl/q_pre), log(f_HF/f_ctrl)
        max_u_base = float(np.sum(np.abs(self._w_true))) + abs(self.region_c_energy_shift) + 0.35
        max_common = abs(self.common_error_scale) * float(np.sum(np.abs(self._w_common)))
        max_diff = abs(self.diff_signal_scale) * float(np.sum(np.abs(self._w_diff)))
        max_ctrl_err = abs(self.control_discrepancy_scale) * (float(np.sum(np.abs(self._w_ctrl))) + 1.0)
        hf_max_abs = max_u_base + max_common + max_diff + 0.5
        ctrl_max_abs = hf_max_abs + max_ctrl_err
        self.log_v_bounds = np.array([
            [-hf_max_abs - self.log_pre_const, hf_max_abs - self.log_pre_const],
            [-hf_max_abs - self.log_pre_const, hf_max_abs - self.log_pre_const],
        ], dtype=float)
        self.control_log_v_bounds = np.array([
            [-ctrl_max_abs - self.log_pre_const, ctrl_max_abs - self.log_pre_const],
            [-ctrl_max_abs - self.log_pre_const, ctrl_max_abs - self.log_pre_const],
        ], dtype=float)
        self.paired_log_ratio_bounds = np.array([
            [-max_ctrl_err - 1e-9, max_ctrl_err + 1e-9],
            [-max_ctrl_err - 1e-9, max_ctrl_err + 1e-9],
        ], dtype=float)

    def sample_base_region(self, region: int, n: int, rng: np.random.Generator) -> dict:
        y = np.empty((n, self.dimension), dtype=float)
        y[:, :-1] = rng.uniform(-1.0, 1.0, size=(n, self.dimension - 1))
        if int(region) == 0:
            y[:, -1] = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=n)
        else:
            half = rng.random(n) < 0.5
            phi = np.empty(n, dtype=float)
            n_left = int(half.sum())
            phi[half] = rng.uniform(-math.pi, -0.5 * math.pi, size=n_left)
            phi[~half] = rng.uniform(0.5 * math.pi, math.pi, size=n - n_left)
            y[:, -1] = phi
        return {
            "y": y,
            "region": np.full(n, int(region), dtype=int),
            "log_pre": np.full(n, self.log_pre_const, dtype=float),
            "log_jac": np.zeros(n, dtype=float),
        }

    def sample_base_valid(self, n: int, rng: np.random.Generator) -> dict:
        y = np.empty((n, self.dimension), dtype=float)
        y[:, :-1] = rng.uniform(-1.0, 1.0, size=(n, self.dimension - 1))
        y[:, -1] = rng.uniform(-math.pi, math.pi, size=n)
        region = (np.abs(y[:, -1]) >= 0.5 * math.pi).astype(int)
        return {
            "y": y,
            "region": region,
            "log_pre": np.full(n, self.log_pre_const, dtype=float),
            "log_jac": np.zeros(n, dtype=float),
        }

    def _fields(self, y: np.ndarray, region: np.ndarray):
        x = y[:, :-1]
        phi = y[:, -1]
        base_field = x @ self._w_true + 0.25 * np.cos(phi) + self.region_c_energy_shift * (region == 0)
        common_err = self.common_error_scale * np.sin(1.5 * (x @ self._w_common))
        diff_sig = self.diff_signal_scale * np.tanh(1.5 * (x @ self._w_diff)) * np.cos(2.0 * phi)
        ctrl_err = self.control_discrepancy_scale * np.sin(x @ self._w_ctrl + phi)
        return base_field, common_err, diff_sig, ctrl_err

    def evaluate_hf(self, y: np.ndarray, region: np.ndarray) -> np.ndarray:
        base_field, common_err, diff_sig, _ = self._fields(y, region)
        return base_field + common_err + diff_sig

    def evaluate_control(self, y: np.ndarray, region: np.ndarray) -> np.ndarray:
        base_field, common_err, diff_sig, ctrl_err = self._fields(y, region)
        return base_field + common_err + diff_sig + ctrl_err

    def evaluate_sources(self, y: np.ndarray, region: np.ndarray) -> np.ndarray:
        base_field, common_err, diff_sig, _ = self._fields(y, region)
        # Source 0 (off23-L): captures base + partial common error, misses diff_sig
        u0 = base_field + 0.65 * common_err
        # Source 1 (off23-M): same family, stronger diff_sig error -> (u0 - u1) reveals diff_sig!
        u1 = base_field + 0.65 * common_err - 1.15 * diff_sig + self.source_noise_scales[1] * np.sin(y[:, 0])
        # Source 2 (aimnet2-mean): cross family, complementary error -> (u0 - u2) reveals common + diff!
        u2 = base_field - 0.35 * common_err - 0.85 * diff_sig + self.source_noise_scales[2] * np.cos(y[:, 1])
        # Source 3 (off24-M): slightly perturbed strong single source
        u3 = base_field + 0.70 * common_err + 0.15 * diff_sig + self.source_noise_scales[3] * np.sin(y[:, -1])
        return np.column_stack([u0, u1, u2, u3])

    def input_identity(self) -> dict:
        return {
            "domain": {
                "kind": "simulated_continuous_mixture_world",
                "molecule": self.molecule,
                "dimension": self.dimension,
                "provenance": self.provenance,
            },
            "flow_artifact": {
                "kind": "simulated_uniform_box_base",
                "molecule": self.molecule,
                "log_pre_const": self.log_pre_const,
            },
            "target_identity": {
                "kind": "simulated_hf_target",
                "molecule": self.molecule,
                "rt_kcal_mol": float(self.rt),
                "provenance": self.provenance,
            },
        }


FORMAL_BANK_PREFIXES: tuple[int, ...] = (2**18, 2**19, 2**20, 2**21, 2**22)
FORMAL_CONSTANT_POINT_TOLERANCE: float = 0.002


def _resolve_bank_prefixes(
    constant_bank_size: int | None,
    bank_prefixes: tuple[int, ...] | list[int] | None,
    *,
    default_size: int = 8192,
) -> tuple[int, ...]:
    """Validate and bind actual constant-bank look prefixes (P8-巡检-009).

    Never allows declaring formal [2^18..2^22] while passing a conflicting smaller constant_bank_size.
    """
    if bank_prefixes is not None:
        looks = tuple(int(x) for x in bank_prefixes)
        if not looks or len(looks) > 5:
            raise ValueError(f"bank_prefixes 须包含 1 到 5 个查看档，当前为 {list(looks)}")
        if any(n < 128 or n % 2 != 0 for n in looks) or any(a >= b for a, b in zip(looks, looks[1:])):
            raise ValueError(f"bank_prefixes 须为严格递增且 >=128 的偶数，当前为 {list(looks)}")
        if constant_bank_size is not None:
            sz = int(constant_bank_size)
            if sz < 128 or sz % 2 != 0:
                raise ValueError(f"constant_bank_size 须为 >=128 的偶数，当前为 {sz}")
            if sz not in looks:
                raise ValueError(
                    f"constant_bank_size={sz} 与 bank_prefixes={list(looks)} 冲突；"
                    "禁止在配置声明与实际采样规格之间出现不一致"
                )
        return looks
    sz = int(default_size if constant_bank_size is None else constant_bank_size)
    if sz < 128 or sz % 2 != 0:
        raise ValueError(f"constant_bank_size 须为 >=128 的偶数，当前为 {sz}")
    return (sz,)


def _estimate_candidate_constants(
    world: SimulatedMoleculeWorld,
    dictionary: Dictionary,
    candidates: dict[str, Candidate],
    bank_size: int | None,
    rng: np.random.Generator,
    delta_per_bound: float,
    point_tolerance: float = FORMAL_CONSTANT_POINT_TOLERANCE,
    *,
    bank_prefixes: tuple[int, ...] | list[int] | None = None,
    stop_callback=None,
    chunk_size: int = 16384,
    role: str | None = None,
    return_raw_values: bool = False,
) -> dict:
    """Multi-look incremental constant certification matching BankManager.evaluate (P8-巡检-009).

    Draws strictly nested incremental prefixes across `bank_prefixes` (stopping at the earliest
    look satisfying `stop_callback` or all-candidate `point_gate`), allocates union-bound error
    `delta_per_bound / (max(1, n_active) * len(looks) * 2)` across all candidates, looks, and both
    regions, and records exact `bank_size == stopping_look`, `bank_prefixes`, and per-look trace.
    """
    looks = _resolve_bank_prefixes(bank_size, bank_prefixes)
    base_m = np.asarray(world.base_masses, dtype=float)
    lr_base = math.log(base_m[0] / base_m[1])
    base_cert = {
        "estimates": base_m.tolist(),
        "intervals": [{"low": float(base_m[R]), "high": float(base_m[R]), "status": "ok"} for R in (0, 1)],
        "log_ratio_interval": {"low": lr_base, "high": lr_base, "status": "ok"},
        "point_error": 0.0,
        "point_gate": True,
    }

    active_names = [name for name, cand in candidates.items() if name != "base" and cand.status == "ok"]
    # Family error across all active candidates x all planned looks x 2 regions <= delta_per_bound
    delta_region_look = float(delta_per_bound) / (max(1, len(active_names)) * len(looks) * 2)
    val_chunks: dict[str, dict[int, list[np.ndarray]]] = {
        name: {0: [], 1: []} for name in active_names
    }
    drawn_per_r = 0
    looks_trace: list[dict] = []
    last_certs: dict = {"base": base_cert}
    last_point_gate = True
    stopped_proposals = looks[0]
    stopped_look_idx = 0
    callback_stopped_at: int | None = None

    for look_idx, proposals in enumerate(looks):
        target_per_r = proposals // 2
        need = target_per_r - drawn_per_r
        if need > 0 and active_names:
            for R in (0, 1):
                rem = need
                while rem > 0:
                    take = min(int(chunk_size), rem)
                    draw = world.sample_base_region(R, take, rng)
                    src_u = world.evaluate_sources(draw["y"], draw["region"])
                    for name in active_names:
                        cand = candidates[name]
                        phi = dictionary.transform(
                            draw["y"], src_u, draw["log_pre"], draw["log_jac"], draw["region"],
                            source=cand.source, beta_index=cand.beta_index,
                            bandwidth_index=cand.bandwidth_index, variant=cand.variant,
                        )
                        val_chunks[name][R].append(np.exp(-phi @ cand.alpha))
                    rem -= take
        drawn_per_r = target_per_r

        certs: dict = {"base": dict(base_cert)}
        for name, cand in candidates.items():
            if name == "base":
                continue
            if cand.status != "ok":
                certs[name] = {"estimates": [float("nan"), float("nan")], "point_gate": False, "status": cand.status}
                continue
            l1 = float(np.sum(np.abs(cand.alpha)))
            lo_bound = math.exp(-l1)
            hi_bound = math.exp(l1)
            est_list = []
            iv_list = []
            for R in (0, 1):
                vals = np.concatenate(val_chunks[name][R], axis=0)
                ci = constant_interval(vals, lo_bound, hi_bound, delta=delta_region_look)
                est_r = float(base_m[R] * np.mean(vals))
                lo_r = float(np.nextafter(base_m[R] * ci.low, -math.inf))
                hi_r = float(np.nextafter(base_m[R] * ci.high, math.inf))
                est_list.append(est_r)
                iv_list.append({"low": max(1e-300, lo_r), "high": hi_r, "status": ci.status})
            log_ratio_lo = math.log(iv_list[0]["low"] / iv_list[1]["high"])
            log_ratio_hi = math.log(iv_list[0]["high"] / iv_list[1]["low"])
            point_err = 0.5 * (log_ratio_hi - log_ratio_lo)
            iv_ok = all(iv["status"] == "ok" for iv in iv_list)
            certs[name] = {
                "estimates": est_list,
                "intervals": iv_list,
                "log_ratio_interval": {"low": log_ratio_lo, "high": log_ratio_hi, "status": "ok" if iv_ok else "unresolved"},
                "point_error": point_err,
                "point_gate": bool(iv_ok and point_err <= float(point_tolerance)),
                "status": "ok" if iv_ok else "unresolved",
                "structural_support": [
                    [float(base_m[0] * lo_bound), float(base_m[1] * lo_bound)],
                    [float(base_m[0] * hi_bound), float(base_m[1] * hi_bound)],
                ],
            }

        all_ok = all(c.get("point_gate", False) for c in certs.values())
        errs = [
            float(c["point_error"])
            for c in certs.values()
            if isinstance(c, dict) and c.get("point_error") is not None and math.isfinite(float(c["point_error"]))
        ]
        looks_trace.append({
            "look_index": int(look_idx),
            "proposals": int(proposals),
            "per_region_samples": int(target_per_r),
            "point_gate": bool(all_ok),
            "max_point_error": max(errs) if errs else None,
        })
        last_certs = certs
        last_point_gate = all_ok
        stopped_proposals = int(proposals)
        stopped_look_idx = int(look_idx)

        if stop_callback is not None:
            cb_done = bool(stop_callback(certs, look_idx))
            if cb_done and callback_stopped_at is None:
                callback_stopped_at = int(look_idx)
            if cb_done:
                break
        elif all_ok:
            break

    result_out = {
        "role": role,
        "certificates": last_certs,
        "point_gate": bool(last_point_gate),
        "bank_size": int(stopped_proposals),
        "stopping_look": int(stopped_proposals),
        "stopping_look_index": int(stopped_look_idx),
        "bank_prefixes": [int(x) for x in looks],
        "per_region_samples": int(stopped_proposals // 2),
        "looks_evaluated": len(looks_trace),
        "looks": looks_trace,
        "callback_stopped_at": callback_stopped_at,
        "delta_bank": float(delta_per_bound),
        "delta_per_region_look": float(delta_region_look),
        "point_tolerance": float(point_tolerance),
        "uses_official_formal_bank_prefixes": bool(tuple(looks) == FORMAL_BANK_PREFIXES),
    }
    if return_raw_values:
        raw_map: dict[str, np.ndarray] = {}
        n_rows = int(stopped_proposals // 2)
        if "base" in candidates:
            raw_map["base"] = np.column_stack([
                np.full(n_rows, float(base_m[0]), dtype=float),
                np.full(n_rows, float(base_m[1]), dtype=float),
            ])
        for name in active_names:
            raw_map[name] = np.column_stack([
                float(base_m[0]) * np.concatenate(val_chunks[name][0], axis=0),
                float(base_m[1]) * np.concatenate(val_chunks[name][1], axis=0),
            ])
        result_out["raw_values_by_candidate"] = raw_map
    return result_out


def _coupled_regional_rejection(
    world: SimulatedMoleculeWorld,
    dictionary: Dictionary,
    cand_ss: Candidate,
    cand_mv: Candidate,
    req_ss: int,
    req_mv: int,
    region: int,
    rng: np.random.Generator,
    *,
    id_prefix: str,
    chunk_size: int = 512,
    max_proposals: int = 500_000,
) -> dict:
    """Exact maximally coupled rejection sampling for (SS, MV) in region R.

    Each method receives its exact marginal distribution q_{a,R} proportional to
    q_{0,R}(y) exp(-alpha_a^T phi_a(y)) using known upper bound exp(||alpha_a||_1).
    Shared proposals accepted by both methods receive identical query_id for exact
    research deduplication while preserving standalone deployment costs.
    """
    l1_ss = float(np.sum(np.abs(cand_ss.alpha)))
    l1_mv = float(np.sum(np.abs(cand_mv.alpha)))
    same_cand = (cand_ss.name == cand_mv.name)

    acc = {m: {"y": [], "log_pre": [], "log_jac": [], "source_u": [], "phi": [], "qids": []} for m in METHODS}
    got = {"ss": 0, "mv": 0}
    total_props = 0
    prop_counter = 0

    while got["ss"] < req_ss or got["mv"] < req_mv:
        if total_props >= max_proposals:
            raise RuntimeError(f"耦合拒绝采样超过最大提议数上限 ({max_proposals})")
        draw = world.sample_base_region(region, chunk_size, rng)
        y = draw["y"]
        reg = draw["region"]
        lp = draw["log_pre"]
        lj = draw["log_jac"]
        src = world.evaluate_sources(y, reg)
        u_unif = rng.random(chunk_size)

        phi_ss = (
            np.zeros((chunk_size, 0)) if cand_ss.name == "base"
            else dictionary.transform(
                y, src, lp, lj, reg,
                source=cand_ss.source, beta_index=cand_ss.beta_index,
                bandwidth_index=cand_ss.bandwidth_index, variant=cand_ss.variant,
            )
        )
        if same_cand:
            phi_mv = phi_ss
        else:
            phi_mv = (
                np.zeros((chunk_size, 0)) if cand_mv.name == "base"
                else dictionary.transform(
                    y, src, lp, lj, reg,
                    source=cand_mv.source, beta_index=cand_mv.beta_index,
                    bandwidth_index=cand_mv.bandwidth_index, variant=cand_mv.variant,
                )
            )

        prob_ss = np.ones(chunk_size) if cand_ss.name == "base" else np.exp(-phi_ss @ cand_ss.alpha - l1_ss)
        prob_mv = prob_ss if same_cand else (
            np.ones(chunk_size) if cand_mv.name == "base" else np.exp(-phi_mv @ cand_mv.alpha - l1_mv)
        )

        qids_chunk = [f"{id_prefix}/R{region}/p{prop_counter + i}" for i in range(chunk_size)]
        prop_counter += chunk_size
        total_props += chunk_size

        for method, req, prob, phi_arr in (("ss", req_ss, prob_ss, phi_ss), ("mv", req_mv, prob_mv, phi_mv)):
            need = req - got[method]
            if need <= 0:
                continue
            hits = np.flatnonzero(u_unif <= prob)[:need]
            if len(hits):
                acc[method]["y"].append(y[hits])
                acc[method]["log_pre"].append(lp[hits])
                acc[method]["log_jac"].append(lj[hits])
                acc[method]["source_u"].append(src[hits])
                acc[method]["phi"].append(phi_arr[hits])
                acc[method]["qids"].extend([qids_chunk[int(idx)] for idx in hits])
                got[method] += len(hits)

    out = {"total_proposals": total_props}
    for method in METHODS:
        req = req_ss if method == "ss" else req_mv
        if req == 0:
            out[method] = {
                "y": np.empty((0, world.bounds.shape[0])),
                "log_pre": np.empty(0),
                "log_jac": np.empty(0),
                "source_u": np.empty((0, 4)),
                "phi": np.empty((0, len(cand_ss.alpha if method == "ss" else cand_mv.alpha))),
                "qids": [],
            }
        else:
            out[method] = {
                "y": np.concatenate(acc[method]["y"], axis=0),
                "log_pre": np.concatenate(acc[method]["log_pre"], axis=0),
                "log_jac": np.concatenate(acc[method]["log_jac"], axis=0),
                "source_u": np.concatenate(acc[method]["source_u"], axis=0),
                "phi": np.concatenate(acc[method]["phi"], axis=0),
                "qids": acc[method]["qids"],
            }
    return out


def _interleave_8block(reg0: dict, reg1: dict, n: int, k: int) -> dict:
    """Interleave C (region 0) and O (region 1) samples in exact 8-point blocks (k C then 8-k O)."""
    if n % 8 != 0 or k not in range(1, 8):
        raise ValueError("前缀长度须为8的倍数且配额k在1..7内")
    regions = np.tile(np.r_[np.zeros(k, dtype=int), np.ones(8 - k, dtype=int)], n // 8)
    n0 = int(np.sum(regions == 0))
    n1 = int(np.sum(regions == 1))
    d = reg0["y"].shape[1]
    p_dim = reg0["phi"].shape[1]
    y = np.empty((n, d), dtype=float)
    lp = np.empty(n, dtype=float)
    lj = np.empty(n, dtype=float)
    src = np.empty((n, 4), dtype=float)
    phi = np.empty((n, p_dim), dtype=float)
    qids = [""] * n
    idx0 = np.flatnonzero(regions == 0)
    idx1 = np.flatnonzero(regions == 1)
    y[idx0], y[idx1] = reg0["y"][:n0], reg1["y"][:n1]
    lp[idx0], lp[idx1] = reg0["log_pre"][:n0], reg1["log_pre"][:n1]
    lj[idx0], lj[idx1] = reg0["log_jac"][:n0], reg1["log_jac"][:n1]
    src[idx0], src[idx1] = reg0["source_u"][:n0], reg1["source_u"][:n1]
    phi[idx0], phi[idx1] = reg0["phi"][:n0], reg1["phi"][:n1]
    for pos, qid in zip(idx0, reg0["qids"][:n0]):
        qids[int(pos)] = qid
    for pos, qid in zip(idx1, reg1["qids"][:n1]):
        qids[int(pos)] = qid
    return {"y": y, "region": regions, "log_pre": lp, "log_jac": lj, "source_u": src, "phi": phi, "qids": qids}


def run_simulated_group(
    world: SimulatedMoleculeWorld,
    group_id: int,
    *,
    master_seed: int = 1024,
    production_batches: int = 4,
    calibration_n: int = 256,
    validation_n: int = 512,
    production_n: int = 512,
    dictionary_points: int = 4096,
    opt_bank_points: int = 1024,
    constant_bank_size: int | None = None,
    bank_prefixes: tuple[int, ...] | list[int] | None = None,
    constant_point_tolerance: float = FORMAL_CONSTANT_POINT_TOLERANCE,
    search_grid: SearchGrid | None = None,
    n_star_menu: tuple[int, ...] = PRODUCTION_MENU,
    run_ablations: bool = False,
    save_raw_production_bank: bool = False,
) -> dict:
    """Execute one full physical C -> V -> max(512, n*) production group from primitive inputs."""
    mol = world.molecule
    mol_code = int(mol[1:]) if mol.startswith("F") else 901
    rt = float(world.rt)
    base_m = np.asarray(world.base_masses, dtype=float)
    effective_bank_prefixes = _resolve_bank_prefixes(constant_bank_size, bank_prefixes)

    # 1. Dictionary & Optimization bank (independent substreams)
    dict_rng = _substream(master_seed, mol_code, group_id, "dictionary")
    dict_draw = world.sample_base_valid(dictionary_points, dict_rng)
    dict_src = world.evaluate_sources(dict_draw["y"], dict_draw["region"])
    dictionary = Dictionary.fit(
        dict_draw["y"], dict_src, dict_draw["log_pre"], dict_draw["log_jac"],
        world.bounds, world.periodic, sample_ids=np.arange(dictionary_points), centers=128,
    )

    opt_rng = _substream(master_seed, mol_code, group_id, "optimization_bank")
    opt_draw = world.sample_base_valid(opt_bank_points, opt_rng)
    opt_src = world.evaluate_sources(opt_draw["y"], opt_draw["region"])
    opt_bank = CalibrationData(
        opt_draw["y"], opt_draw["region"], np.zeros(opt_bank_points),
        opt_draw["log_pre"], opt_draw["log_jac"], opt_src,
        np.arange(10_000_000, 10_000_000 + opt_bank_points), role="optimization_bank",
    )

    # 2. Calibration C (256 = 128 C + 128 O)
    cal_rng = _substream(master_seed, mol_code, group_id, "calibration")
    c0 = world.sample_base_region(0, calibration_n // 2, cal_rng)
    c1 = world.sample_base_region(1, calibration_n // 2, cal_rng)
    y_cal = np.concatenate([c0["y"], c1["y"]], axis=0)
    reg_cal = np.concatenate([c0["region"], c1["region"]], axis=0)
    lp_cal = np.concatenate([c0["log_pre"], c1["log_pre"]], axis=0)
    lj_cal = np.concatenate([c0["log_jac"], c1["log_jac"]], axis=0)
    src_cal = world.evaluate_sources(y_cal, reg_cal)
    hf_cal = world.evaluate_hf(y_cal, reg_cal)
    log_f_cal = -hf_cal + lj_cal
    cal_data = CalibrationData(
        y_cal, reg_cal, log_f_cal, lp_cal, lj_cal, src_cal,
        np.arange(1_000_000, 1_000_000 + calibration_n), role="calibration",
    )
    cal_qids = [f"{mol}/g{group_id}/cal/{i:06d}" for i in range(calibration_n)]
    cal_timing = _simulate_hf_durations_by_query_ids(
        cal_qids, world.timing, master_seed=master_seed, mol_code=mol_code, group_id=group_id,
    )
    cal_hf_wall = schedule_replay(cal_timing["durations"], world.timing.hf_workers)["seconds"]

    # Real 4-fold CV fit_candidates
    grid = SearchGrid() if search_grid is None else search_grid
    candidates, search_audit = fit_candidates(cal_data, dictionary, opt_bank, base_m, grid=grid, variants=("ss", "mv"))

    # Calibration constant bank & real plan_sample_size with multi-look planning_stop (physical_workflow.py:272-320)
    delta_const = (1.0 / 360.0) / (4 * 5 * 3 * 9)
    plan_mol = mol if mol.startswith("F") else "F1"
    first_plans: dict[str, dict] = {}
    last_plans: dict[str, dict] = {}

    def _plan_at_certs(cert_records: dict, cand: Candidate) -> dict:
        if cand.status != "ok":
            return {"n_star": None, "status": "candidate_unavailable"}
        if not cert_records["base"].get("point_gate") or not cert_records[cand.name].get("point_gate"):
            return {"n_star": None, "status": "constant_precision_unresolved"}
        base_ci = tuple(Interval(r["low"], r["high"], r.get("status", "ok")) for r in cert_records["base"]["intervals"])
        cand_ci = tuple(Interval(r["low"], r["high"], r.get("status", "ok")) for r in cert_records[cand.name]["intervals"])
        if any(x.low <= 0 for x in (*base_ci, *cand_ci)):
            return {"n_star": None, "status": "nonpositive_constant_lower_bound"}
        return plan_sample_size(
            cand, cal_data, dictionary, cand_ci, base_ci,
            molecule=plan_mol,
            calibration_log_ratio_radius=cert_records["base"]["point_error"],
            menu=n_star_menu, rt=rt,
        )

    def _planning_stop(cert_records: dict, look_idx: int) -> bool:
        for name, cand in candidates.items():
            if name not in first_plans:
                plan = _plan_at_certs(cert_records, cand)
                last_plans[name] = plan
                if plan.get("n_star") is not None:
                    first_plans[name] = {
                        **plan,
                        "calibration_look": int(look_idx),
                        "calibration_proposals": int(effective_bank_prefixes[look_idx]),
                    }
        return all(name in first_plans or cand.status != "ok" for name, cand in candidates.items())

    cal_consts = _estimate_candidate_constants(
        world, dictionary, candidates, None,
        _substream(master_seed, mol_code, group_id, "cal_const"), delta_const,
        point_tolerance=constant_point_tolerance,
        bank_prefixes=effective_bank_prefixes,
        stop_callback=_planning_stop if len(effective_bank_prefixes) > 1 else None,
        role="calibration_constants",
    )
    plans = {}
    for name, cand in candidates.items():
        if cand.status != "ok":
            plans[name] = {"n_star": None, "status": "candidate_unavailable"}
            cand.n_star = None
            continue
        if len(effective_bank_prefixes) > 1:
            plans[name] = first_plans[name] if name in first_plans else last_plans.get(
                name, {"n_star": None, "status": "constant_precision_unresolved"}
            )
        else:
            # Single-look reduced/unit-test mode preserves direct planning while keeping point_gate honest
            base_ci = tuple(Interval(r["low"], r["high"], r.get("status", "ok")) for r in cal_consts["certificates"]["base"]["intervals"])
            cand_ci = tuple(Interval(r["low"], r["high"], r.get("status", "ok")) for r in cal_consts["certificates"][name]["intervals"])
            plans[name] = plan_sample_size(
                cand, cal_data, dictionary, cand_ci, base_ci,
                molecule=plan_mol,
                calibration_log_ratio_radius=cal_consts["certificates"]["base"]["point_error"],
                menu=n_star_menu, rt=rt,
            )
        cand.n_star = plans[name]["n_star"]

    # 3. Validation V (512 = 256 C + 256 O) -> independent nested adoption / fallback
    val_rng = _substream(master_seed, mol_code, group_id, "validation")
    v0 = world.sample_base_region(0, validation_n // 2, val_rng)
    v1 = world.sample_base_region(1, validation_n // 2, val_rng)
    y_val = np.concatenate([v0["y"], v1["y"]], axis=0)
    reg_val = np.concatenate([v0["region"], v1["region"]], axis=0)
    lp_val = np.concatenate([v0["log_pre"], v1["log_pre"]], axis=0)
    lj_val = np.concatenate([v0["log_jac"], v1["log_jac"]], axis=0)
    src_val = world.evaluate_sources(y_val, reg_val)
    hf_val = world.evaluate_hf(y_val, reg_val)
    log_f_val = -hf_val + lj_val
    val_data = CalibrationData(
        y_val, reg_val, log_f_val, lp_val, lj_val, src_val,
        np.arange(2_000_000, 2_000_000 + validation_n), role="validation",
    )
    val_qids = [f"{mol}/g{group_id}/val/{i:06d}" for i in range(validation_n)]
    val_timing = _simulate_hf_durations_by_query_ids(
        val_qids, world.timing, master_seed=master_seed, mol_code=mol_code, group_id=group_id,
    )
    val_hf_wall = schedule_replay(val_timing["durations"], world.timing.hf_workers)["seconds"]

    val_consts = _estimate_candidate_constants(
        world, dictionary, candidates, None,
        _substream(master_seed, mol_code, group_id, "val_const"), delta_const,
        point_tolerance=constant_point_tolerance,
        bank_prefixes=effective_bank_prefixes,
        role="validation_constants",
    )
    range_cert = WeightRangeCertificate(
        world.log_v_bounds,
        certificate_id=f"sim-world-range-{mol}",
        provenance="analytic_bounds_of_defined_simulated_world",
    )
    mass_iv_map = {
        name: tuple(Interval(r["low"], r["high"], r.get("status", "ok")) for r in val_consts["certificates"][name]["intervals"])
        for name in ("base", "ss", "mv")
    }
    joint_v = build_validation_set(
        val_data, dictionary, candidates, mass_iv_map,
        range_certificate=range_cert, delta=1.0 / 360.0, scope_groups=20,
    )
    decision = nested_adoption(candidates, joint_v)
    decision["constant_point_gate"] = bool(val_consts["point_gate"])
    decision["u_category"] = U_VALIDATION_FALLBACK if (not decision["multiview_adopted"]) else None
    decision["fallback"] = bool(decision["multiview"] != "mv")

    # 4. Production constants & 4 production batches of max(512, n*) with exact per-point densities
    deployed = {"ss": candidates[decision["baseline"]], "mv": candidates[decision["multiview"]]}
    prod_consts = _estimate_candidate_constants(
        world, dictionary,
        {name: candidates[name] for name in ("base", "ss", "mv") if name in {decision["baseline"], decision["multiview"]}},
        None,
        _substream(master_seed, mol_code, group_id, "prod_const"), delta_const,
        point_tolerance=constant_point_tolerance,
        bank_prefixes=effective_bank_prefixes,
        role="production_constants",
        return_raw_values=save_raw_production_bank,
    )

    flow_sec = float(world.timing.flow_build_hours) * 3600.0
    fixed_sec = {
        "ss": (
            flow_sec + cal_hf_wall + val_hf_wall
            + world.timing.search_seconds_ss
            + world.timing.constant_bank_seconds_ss
            + world.timing.validation_overhead_seconds_ss
            + (calibration_n + validation_n) * world.timing.source_seconds_per_point_single
        ),
        "mv": (
            flow_sec + cal_hf_wall + val_hf_wall
            + world.timing.search_seconds_ss + world.timing.search_seconds_mv_extra
            + world.timing.constant_bank_seconds_ss + world.timing.constant_bank_seconds_mv_extra
            + world.timing.validation_overhead_seconds_ss + world.timing.validation_overhead_seconds_mv_extra
            + (calibration_n + validation_n) * world.timing.source_seconds_per_point_mv
        ),
    }

    production_batches_out = []
    deployment_costs = []
    unique_prod_qids = set()
    prod_retried = 0
    prod_extra_attempts = 0
    prod_deep_retries = 0
    per_batch_point_records = []

    for batch_id in range(production_batches):
        counts = {m: max(production_n, int(deployed[m].n_star or 0)) for m in METHODS}
        reg_samples = {}
        for R in (0, 1):
            req_ss = counts["ss"] * (deployed["ss"].k if R == 0 else 8 - deployed["ss"].k) // 8
            req_mv = counts["mv"] * (deployed["mv"].k if R == 0 else 8 - deployed["mv"].k) // 8
            reg_samples[R] = _coupled_regional_rejection(
                world, dictionary, deployed["ss"], deployed["mv"], req_ss, req_mv, R,
                _substream(master_seed, mol_code, group_id, "production", batch_id, R),
                id_prefix=f"{mol}/g{group_id}/b{batch_id}",
            )

        ordered = {
            m: _interleave_8block(reg_samples[0][m], reg_samples[1][m], counts[m], deployed[m].k)
            for m in METHODS
        }
        # Deduplicate HF evaluations by exact query_id across paired SS & MV batches
        qid_to_row = {}
        for m in METHODS:
            o = ordered[m]
            for i, qid in enumerate(o["qids"]):
                if qid not in qid_to_row:
                    qid_to_row[qid] = (o["y"][i], o["region"][i], o["log_jac"][i])
        unique_qids = list(qid_to_row.keys())
        unique_prod_qids.update(unique_qids)
        u_y = np.asarray([qid_to_row[q][0] for q in unique_qids], dtype=float)
        u_r = np.asarray([qid_to_row[q][1] for q in unique_qids], dtype=int)
        u_lj = np.asarray([qid_to_row[q][2] for q in unique_qids], dtype=float)
        u_hf = world.evaluate_hf(u_y, u_r)
        u_log_f = -u_hf + u_lj
        t_info = _simulate_hf_durations_by_query_ids(
            unique_qids, world.timing, master_seed=master_seed, mol_code=mol_code, group_id=group_id,
        )
        prod_retried += t_info["retried_queries"]
        prod_extra_attempts += t_info["extra_attempts"]
        prod_deep_retries += t_info["deep_retry_queries"]
        hf_map = {q: (float(u_log_f[i]), float(t_info["durations"][i]), int(t_info["attempts"][i]))
                  for i, q in enumerate(unique_qids)}

        methods_out = {}
        for m in METHODS:
            cand = deployed[m]
            o = ordered[m]
            n_tot = counts[m]
            log_f = np.asarray([hf_map[q][0] for q in o["qids"]], dtype=float)
            q_durs = np.asarray([hf_map[q][1] for q in o["qids"]], dtype=float)
            q_atts = np.asarray([hf_map[q][2] for q in o["qids"]], dtype=int)
            cert = prod_consts["certificates"][cand.name]
            masses = np.asarray(cert["estimates"], dtype=float)
            log_ratio_ci = Interval(float(cert["log_ratio_interval"]["low"]), float(cert["log_ratio_interval"]["high"]))
            osc = np.diff(world.log_v_bounds, axis=1).ravel() + 2.0 * float(np.sum(np.abs(cand.alpha)))

            # Exact per-point densities for rules P/F/M & prefix curves
            tilt_m = np.zeros(n_tot) if cand.name == "base" else (o["phi"] @ cand.alpha)
            log_q_m = o["log_pre"] - tilt_m - np.log(masses[o["region"]])
            log_q0 = o["log_pre"] - np.log(base_m[o["region"]])
            per_batch_point_records.append({
                "batch": batch_id,
                "method": m,
                "n": n_tot,
                "k": cand.k,
                "region": o["region"].tolist(),
                "log_f": log_f.tolist(),
                "log_pre": o["log_pre"].tolist(),
                "log_q0_R": log_q0.tolist(),
                "log_q_deployed_R": log_q_m.tolist(),
                "query_ids": o["qids"],
                "hf_seconds": q_durs.tolist(),
                "attempts": q_atts.tolist(),
                "provenance": "simulated",
            })

            endpoints = {}
            for ep_name, prefix in (("equal_budget", production_n), ("equal_precision", cand.n_star)):
                if prefix is None:
                    endpoints[ep_name] = {"status": "undecided", "reason": "no_nstar_frozen_on_calibration"}
                    continue
                est = stratified_estimate(
                    log_f[:prefix], o["log_pre"][:prefix], o["phi"][:prefix], o["region"][:prefix],
                    cand.alpha, masses, k=cand.k, rt=rt,
                )
                dep_iv = deployment_interval(
                    log_f[:prefix] - o["log_pre"][:prefix] + tilt_m[:prefix],
                    o["region"][:prefix], log_ratio_ci,
                    oscillations=osc, certificate_id=range_cert.certificate_id, rt=rt,
                )
                hf_wall = schedule_replay(q_durs[:prefix], world.timing.hf_workers)["seconds"]
                src_rate = (world.timing.source_seconds_per_point_single if m == "ss"
                            else world.timing.source_seconds_per_point_mv)
                cold_sec = fixed_sec[m] + hf_wall + prefix * src_rate + world.timing.postprocess_seconds
                endpoints[ep_name] = {
                    "status": "complete",
                    "n": int(prefix),
                    "estimate": est,
                    "interval": dep_iv,
                    "hf_schedule_replay_seconds": hf_wall,
                }
                deployment_costs.append({
                    "molecule": mol,
                    "molecule_label": molecule_label(mol),
                    "group": group_id,
                    "batch": batch_id,
                    "method": m,
                    "endpoint": ep_name,
                    "n": int(prefix),
                    "candidate": cand.name,
                    "status": "reconstructed",
                    "cold_start_seconds": float(cold_sec),
                    "hardware": world.timing.hardware_label,
                    "provenance": world.timing.provenance,
                })
            methods_out[m] = {
                "candidate": cand.name,
                "quota_k": cand.k,
                "n_star": cand.n_star,
                "endpoints": endpoints,
            }
        production_batches_out.append({
            "status": "complete",
            "group": group_id,
            "batch": batch_id,
            "methods": methods_out,
            "shared_hf_geometries": int(counts["ss"] + counts["mv"] - len(unique_qids)),
            "unique_hf_geometries": int(len(unique_qids)),
        })

    # Optional diagnostic ablations (same calibration C, zero extra production batches)
    diagnostics_out = None
    if run_ablations:
        abl_variants = ("same_family", "cross_family", "energy", "equal_energy", "stacking")
        abl_cands, _ = fit_candidates(
            cal_data, dictionary, opt_bank, base_m, grid=grid,
            variants=abl_variants, energy_measure="hf_target",
        )
        abl_cands["ss"] = candidates["ss"]
        abl_cands["mv"] = candidates["mv"]
        abl_consts = _estimate_candidate_constants(
            world, dictionary, abl_cands, constant_bank_size,
            _substream(master_seed, mol_code, group_id, "diag_const"), delta_const,
        )
        diagnostics_out = {
            "candidates": {k: v.to_dict() for k, v in abl_cands.items()},
            "constants": abl_consts,
            "metadata": {k: {"adoption_filter": False} for k in abl_cands},
        }

    return {
        "group": group_id,
        "dictionary": dictionary.to_dict(),
        "candidates": {k: v.to_dict() for k, v in candidates.items()},
        "plans": plans,
        "decision": decision,
        "bank_prefixes": [int(x) for x in effective_bank_prefixes],
        "calibration_constants": cal_consts,
        "validation_constants": val_consts,
        "production_constants": prod_consts,
        "production": production_batches_out,
        "deployment_costs": deployment_costs,
        "diagnostics": diagnostics_out,
        "query_accounting": {
            "calibration_unique": calibration_n,
            "calibration_retried": cal_timing["retried_queries"],
            "calibration_extra_attempts": cal_timing["extra_attempts"],
            "calibration_deep_retries": cal_timing["deep_retry_queries"],
            "validation_unique": validation_n,
            "validation_retried": val_timing["retried_queries"],
            "validation_extra_attempts": val_timing["extra_attempts"],
            "validation_deep_retries": val_timing["deep_retry_queries"],
            "production_unique": len(unique_prod_qids),
            "production_positions": int(sum(
                b["methods"]["ss"]["endpoints"]["equal_precision"]["n"]
                if b["methods"]["ss"]["endpoints"]["equal_precision"].get("status") == "complete"
                and b["methods"]["ss"]["endpoints"]["equal_precision"]["n"] > production_n else production_n
                for b in production_batches_out
            ) + sum(
                b["methods"]["mv"]["endpoints"]["equal_precision"]["n"]
                if b["methods"]["mv"]["endpoints"]["equal_precision"].get("status") == "complete"
                and b["methods"]["mv"]["endpoints"]["equal_precision"]["n"] > production_n else production_n
                for b in production_batches_out
            )),
            "production_retried": prod_retried,
            "production_extra_attempts": prod_extra_attempts,
            "production_deep_retries": prod_deep_retries,
        },
        "early_cv_records": {
            "calibration": {"region": reg_cal.tolist(), "log_f": log_f_cal.tolist(), "log_pre": lp_cal.tolist()},
            "validation": {"region": reg_val.tolist(), "log_f": log_f_val.tolist(), "log_pre": lp_val.tolist()},
        },
        "per_batch_point_records": per_batch_point_records,
        "search_audit_summary": {
            "attempted_fits": search_audit["attempted_fits"],
            "failures": len(search_audit["failures"]),
        },
        "calibration_contract_effective": {
            "l1_radius": 2.0,
            "quota_numerators": sorted({4, *(int(k) for k in grid.quota_numerators)}),
        },
    }


def _sample_defensive_reference_batch(
    world: SimulatedMoleculeWorld,
    adopted_states: list[dict],
    count: int,
    rng: np.random.Generator,
) -> dict:
    """Exact IID sample from defensive mixture r = 0.75 * q_0 + 0.25 * mean(q_adopted)."""
    n_states = len(adopted_states)
    u_mix = rng.random(count)
    from_base = u_mix < 0.75
    n_base = int(from_base.sum())
    n_adopt = count - n_base

    d = world.bounds.shape[0]
    y = np.empty((count, d), dtype=float)
    reg = np.empty(count, dtype=int)
    lp = np.empty(count, dtype=float)
    lj = np.empty(count, dtype=float)

    if n_base:
        bdraw = world.sample_base_valid(n_base, rng)
        y[from_base] = bdraw["y"]
        reg[from_base] = bdraw["region"]
        lp[from_base] = bdraw["log_pre"]
        lj[from_base] = bdraw["log_jac"]

    if n_adopt:
        adopt_idx = np.flatnonzero(~from_base)
        chosen_state = rng.integers(0, n_states, size=n_adopt)
        for s_idx in range(n_states):
            pos = adopt_idx[chosen_state == s_idx]
            if not len(pos):
                continue
            st = adopted_states[s_idx]
            cand: Candidate = st["candidate"]
            dictionary: Dictionary = st["dictionary"]
            quota = cand.k / 8.0
            is_c = rng.random(len(pos)) < quota
            for R, mask in ((0, is_c), (1, ~is_c)):
                sub_pos = pos[mask]
                need = len(sub_pos)
                if not need:
                    continue
                l1 = float(np.sum(np.abs(cand.alpha)))
                got = 0
                ys, lps, ljs = [], [], []
                while got < need:
                    batch_sz = max(64, int(math.ceil((need - got) * math.exp(min(l1, 2.5)) * 1.3)))
                    dr = world.sample_base_region(R, batch_sz, rng)
                    if cand.name == "base":
                        hits = np.arange(min(need - got, batch_sz))
                    else:
                        src = world.evaluate_sources(dr["y"], dr["region"])
                        phi = dictionary.transform(
                            dr["y"], src, dr["log_pre"], dr["log_jac"], dr["region"],
                            source=cand.source, beta_index=cand.beta_index,
                            bandwidth_index=cand.bandwidth_index, variant=cand.variant,
                        )
                        prob = np.exp(-phi @ cand.alpha - l1)
                        hits = np.flatnonzero(rng.random(batch_sz) <= prob)[: need - got]
                    if len(hits):
                        ys.append(dr["y"][hits])
                        lps.append(dr["log_pre"][hits])
                        ljs.append(dr["log_jac"][hits])
                        got += len(hits)
                y[sub_pos] = np.concatenate(ys, axis=0)
                reg[sub_pos] = R
                lp[sub_pos] = np.concatenate(lps, axis=0)
                lj[sub_pos] = np.concatenate(ljs, axis=0)

    src_all = world.evaluate_sources(y, reg)
    return {"y": y, "region": reg, "log_pre": lp, "log_jac": lj, "source_u": src_all}


def _outward_exp_lo(x: np.ndarray) -> np.ndarray:
    """Strict vectorized outward lower bound for exp(x) on float64 arrays."""
    with np.errstate(over="ignore", under="ignore"):
        y = np.exp(x)
    # 3 ULPs down covers <= 1.5-ULP vectorized libm plus _iv_interval's 1-ULP outward step
    y = np.nextafter(y, -np.inf)
    y = np.nextafter(y, -np.inf)
    y = np.nextafter(y, -np.inf)
    return np.maximum(0.0, y)


def _outward_exp_hi(x: np.ndarray) -> np.ndarray:
    """Strict vectorized outward upper bound for exp(x) on float64 arrays."""
    with np.errstate(over="ignore", under="ignore"):
        y = np.exp(x)
    # 3 ULPs up covers <= 1.5-ULP vectorized libm AND deep underflow (3*subnormal > _iv_interval(tiny).high)
    y = np.nextafter(y, np.inf)
    y = np.nextafter(y, np.inf)
    y = np.nextafter(y, np.inf)
    return y


def _kernel_outward_fast(data, log_r_pt, log_q_pt, state_index, state, spec, energy_key, density_lower, density_upper):
    """Exact reference_workflow._kernel (128-bit mp.iv for N<=4096; rigorous vectorized outward interval arithmetic for N>4096)."""
    n_rows = len(data["region"])
    if n_rows <= 4096:
        return _kernel(
            data, log_r_pt, log_q_pt, state_index, state, spec, energy_key,
            density_lower=density_lower, density_upper=density_upper,
        )
    R, k = int(spec["region"]), int(spec["order"])
    rows = data["region"] == R
    out = np.zeros(n_rows, dtype=float)
    low = np.zeros(n_rows, dtype=float)
    high = np.zeros(n_rows, dtype=float)
    if not np.any(rows):
        return out, low, high
    rl, ql = density_lower
    ru, qu = density_upper

    e_arr = np.asarray(data[energy_key][rows], dtype=float)
    lp_arr = np.asarray(data["log_pre"][rows], dtype=float)
    tilt_arr = np.asarray(data["tilt"][rows, state_index], dtype=float)

    # Point estimate identical to reference_workflow._kernel
    log_v_pt = np.log(state.masses[R]) + e_arr - lp_arr + tilt_arr
    s_pt = float(spec["t"]) / (float(spec["n_region"]) * float(spec["scale"]))
    log_s_pt = math.log(s_pt)
    max_log = math.log(np.finfo(float).max)
    exp_pt = np.full(len(log_v_pt), -np.inf, dtype=float)
    finite_exp = (log_v_pt + log_s_pt) < max_log
    exp_pt[finite_exp] = k * log_v_pt[finite_exp] - np.exp(log_v_pt[finite_exp] + log_s_pt)
    out[rows] = np.exp(log_q_pt[rows, state_index] - log_r_pt[rows] + exp_pt)

    # Rigorous outward float64 interval arithmetic enclosing 128-bit reference_workflow._kernel with 0.0 slack
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            mp.iv.prec = 128
            arg_iv = mp.iv.mpf(float(spec["t"])) / (int(spec["n_region"]) * mp.iv.mpf(float(spec["scale"])))
            mlog_iv = mp.iv.log(mp.iv.mpf(float(state.masses[R])))
            arg_lo = max(0.0, _iv_float(arg_iv, False))
            arg_hi = _iv_float(arg_iv, True)
            mlog_lo = _iv_float(mlog_iv, False)
            mlog_hi = _iv_float(mlog_iv, True)
        finally:
            mp.iv.prec = previous

    s1_lo = np.nextafter(mlog_lo + e_arr, -np.inf)
    s1_hi = np.nextafter(mlog_hi + e_arr, np.inf)
    s2_lo = np.nextafter(s1_lo - lp_arr, -np.inf)
    s2_hi = np.nextafter(s1_hi - lp_arr, np.inf)
    lv_lo = np.nextafter(s2_lo + tilt_arr, -np.inf)
    lv_hi = np.nextafter(s2_hi + tilt_arr, np.inf)

    exp_lv_lo = _outward_exp_lo(lv_lo)
    exp_lv_hi = _outward_exp_hi(lv_hi)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        term_lo = np.where(arg_lo == 0.0, 0.0, np.maximum(0.0, np.nextafter(arg_lo * exp_lv_lo, -np.inf)))
        term_hi = np.where(arg_hi == 0.0, 0.0, np.nextafter(arg_hi * exp_lv_hi, np.inf))

    if k == 0:
        klv_lo = np.zeros_like(lv_lo)
        klv_hi = np.zeros_like(lv_hi)
    elif k == 1:
        klv_lo = lv_lo
        klv_hi = lv_hi
    else:
        klv_lo = np.nextafter(float(k) * lv_lo, -np.inf)
        klv_hi = np.nextafter(float(k) * lv_hi, np.inf)

    klog_lo = np.nextafter(klv_lo - term_hi, -np.inf)
    klog_hi = np.nextafter(klv_hi - term_lo, np.inf)

    diff_lo = np.nextafter(ql[rows, state_index] - ru[rows], -np.inf)
    diff_hi = np.nextafter(qu[rows, state_index] - rl[rows], np.inf)
    arg_out_lo = np.nextafter(diff_lo + klog_lo, -np.inf)
    arg_out_hi = np.nextafter(diff_hi + klog_hi, np.inf)

    low[rows] = _outward_exp_lo(arg_out_lo)
    high[rows] = _outward_exp_hi(arg_out_hi)
    return out, low, high


class LazyMoleculeReferenceSession:
    """Stateful lazy 4-look defensive-mixture reference evaluator (P8-巡检-005).

    - Evaluates ONLY the independent pilot (256 points) in __init__ to freeze control coefficients b
      (and Laplace quadrature nodes / kernel control coefficients when compute_conditional_auxiliary=True).
    - Pre-generates the cheap pool (M = cheap_n) and evaluates control energies ONLY.
    - Main-reference world.evaluate_hf calls are STRICTLY LAZY and incremental: calling
      evaluate_look(n_hf) evaluates ONLY unqueried indices [prev_n, n_hf), recording unique query
      keys and zero duplicate HF calls on resume. The controller physically cannot observe any
      future unqueried HF label before requesting an extension.
    """

    def __init__(
        self,
        world: SimulatedMoleculeWorld,
        group_results: list[dict],
        *,
        master_seed: int = 1024,
        prefixes: tuple[int, ...] = (512, 1024, 1536, 2048),
        pilot_n: int = 256,
        cheap_n: int = 2**18,
        use_paired_residual_cert: bool = True,
        total_components: int | None = 61888,
        delta_ref: float = 1.0 / 360.0,
        compute_conditional_auxiliary: bool = False,
        laplace_node_count: int = 4,
        laplace_min: float = 1e-3,
        laplace_max: float = 30.0,
        production_n: int = 512,
        groups_count: int | None = None,
    ):
        self.world = world
        self.mol = world.molecule
        self.mol_code = int(self.mol[1:]) if self.mol.startswith("F") else 901
        self.rt = float(world.rt)
        self.prefixes = tuple(int(p) for p in prefixes)
        if not self.prefixes or any(b <= a for a, b in zip(self.prefixes, self.prefixes[1:])) or self.prefixes[-1] > cheap_n:
            raise ValueError("prefixes 须严格递增且不超过 cheap_n")
        self.pilot_n = int(pilot_n)
        self.cheap_n = int(cheap_n)
        self.delta_ref = float(delta_ref)
        self.base_m = np.asarray(world.base_masses, dtype=float)
        self.base_tot = float(self.base_m.sum())
        self.identity = world.input_identity()
        self.compute_conditional_auxiliary = bool(compute_conditional_auxiliary)

        self.adopted_states = []
        self._state_objs = []
        for grp in group_results:
            dictionary = Dictionary.from_dict(grp["dictionary"])
            cands = {k: Candidate.from_dict(v) for k, v in grp["candidates"].items()}
            for method, key in (("ss", "baseline"), ("mv", "multiview")):
                cname = grp["decision"][key]
                cand = cands[cname]
                cert = grp["production_constants"]["certificates"][cname]
                masses = np.asarray(cert["estimates"], dtype=float)
                bounds = np.asarray([[r["low"], r["high"]] for r in cert["intervals"]], dtype=float)
                sid = f"g{grp['group']}/{method}"
                self.adopted_states.append({
                    "id": sid,
                    "candidate": cand,
                    "dictionary": dictionary,
                    "masses": masses,
                    "bounds": bounds,
                    "constant_record": cert,
                })
                self._state_objs.append(_State(sid, cand, None, masses, bounds, cert))

        # 1. Independent pilot (pilot_n HF + control points; NEVER reused in main reference)
        pilot_rng = _substream(master_seed, self.mol_code, 0, "reference_pilot")
        pilot_batch = _sample_defensive_reference_batch(world, self.adopted_states, self.pilot_n, pilot_rng)
        pilot_hf_log_f = -world.evaluate_hf(pilot_batch["y"], pilot_batch["region"]) + pilot_batch["log_jac"]
        pilot_ctrl_log_f = -world.evaluate_control(pilot_batch["y"], pilot_batch["region"]) + pilot_batch["log_jac"]
        pilot_eval = self._eval_densities_and_integrands(pilot_batch, pilot_hf_log_f, pilot_ctrl_log_f)
        self.labels = pilot_eval["labels"]
        self.raw_b = fit_control_coefficients(pilot_eval["g_pt"], pilot_eval["h_pt"])
        self.pilot_query_keys = [f"{self.mol}/ref_pilot/idx-{i:06d}" for i in range(self.pilot_n)]

        # Optional Laplace quadrature freezing & pilot control coefficients (strictly from pilot!)
        self._laplace_frozen = None
        self._laplace_specs: list[dict] = []
        self._kernel_b: list[float] = []
        self._state_lookup = {s.identifier: s for s in self._state_objs}
        self._state_index = {s.identifier: idx for idx, s in enumerate(self._state_objs)}
        if self.compute_conditional_auxiliary:
            lap_settings = {
                "production": int(production_n),
                "reference_laplace_node_count": int(laplace_node_count),
                "reference_laplace_min": float(laplace_min),
                "reference_laplace_max": float(laplace_max),
                "groups": int(groups_count if groups_count is not None else len(group_results)),
            }
            if total_components is not None:
                lap_settings["reference_total_components"] = int(total_components)
            self._laplace_frozen = _freeze_laplace(pilot_eval["g_pt"], lap_settings, self._state_objs)
            self._laplace_specs = _kernel_specifications(self._state_objs, self._laplace_frozen)
            self.total_components, self.global_component_upper = _component_budget(
                lap_settings, len(self._state_objs), 0, self._laplace_frozen,
                len(self.labels) + len(self._laplace_specs),
            )
            pilot_kdata = {
                "region": pilot_batch["region"],
                "log_pre": pilot_batch["log_pre"],
                "tilt": pilot_eval["tilt"],
                "hf_log_f": pilot_hf_log_f,
                "control_log_f": pilot_ctrl_log_f,
            }
            p_gk = np.column_stack([
                _kernel(
                    pilot_kdata, pilot_eval["log_r_pt"], pilot_eval["log_q_pt"],
                    self._state_index[sp["state"]], self._state_lookup[sp["state"]], sp, "hf_log_f",
                )
                for sp in self._laplace_specs
            ]) if self._laplace_specs else np.empty((self.pilot_n, 0))
            p_hk = np.column_stack([
                _kernel(
                    pilot_kdata, pilot_eval["log_r_pt"], pilot_eval["log_q_pt"],
                    self._state_index[sp["state"]], self._state_lookup[sp["state"]], sp, "control_log_f",
                )
                for sp in self._laplace_specs
            ]) if self._laplace_specs else np.empty((self.pilot_n, 0))
            self._kernel_b = (
                fit_control_coefficients(p_gk, p_hk).tolist()
                if self._laplace_specs else []
            )
        else:
            self.total_components = int(61888 if total_components is None else total_components)
            self.global_component_upper = self.total_components
        self.allocation = self.delta_ref / (len(self.prefixes) * 3 * self.total_components)

        # 2. Pre-generate cheap pool (control ONLY; ZERO main-reference evaluate_hf calls here!)
        main_rng = _substream(master_seed, self.mol_code, 0, "reference_main")
        self._main_batch = _sample_defensive_reference_batch(world, self.adopted_states, self.cheap_n, main_rng)
        self._main_ctrl_log_f = -world.evaluate_control(self._main_batch["y"], self._main_batch["region"]) + self._main_batch["log_jac"]
        self._cheap_eval = self._eval_densities_and_integrands(self._main_batch, None, self._main_ctrl_log_f)

        # 3. Certified analytic integrand ranges from world.log_v_bounds and control_log_v_bounds
        factor = 4.0 / 3.0 * self.base_tot
        self.g_ranges, self.h_ranges = [], []
        for key_bounds, target_list in ((world.log_v_bounds, self.g_ranges), (world.control_log_v_bounds, self.h_ranges)):
            for R in (0, 1):
                target_list.append([0.0, float(np.nextafter(factor * math.exp(float(key_bounds[R, 1])), math.inf))])
            for st in self.adopted_states:
                l1 = float(np.sum(np.abs(st["candidate"].alpha)))
                for R in (0, 1):
                    mass_cap = max(float(st["bounds"][R, 1]), float(self.base_m[R]) * math.exp(l1))
                    cap = factor * mass_cap * math.exp(l1 + 2.0 * float(key_bounds[R, 1]))
                    target_list.append([0.0, float(np.nextafter(cap, math.inf))])

        self.ranges_dict = {
            "certificate_id": f"sim-ref-range-{self.mol}",
            "provenance": "analytic_bounds_of_defined_simulated_world",
            "reference_mixture": {"base": 0.75, "adopted": 0.25},
            "coverage_error": 0.0,
            "g": self.g_ranges,
            "h": self.h_ranges,
        }
        self.has_paired = bool(use_paired_residual_cert and world.paired_log_ratio_bounds is not None)
        if self.has_paired:
            self.ranges_dict["paired_log_ratio_bounds"] = world.paired_log_ratio_bounds.tolist()

        # Lazy main-reference HF state (strictly empty until evaluate_look is requested!)
        self._hf_evaluated = 0
        self._main_hf_log_f = np.empty(0, dtype=float)
        self._g_pt = np.empty((0, len(self.labels)), dtype=float)
        self._g_lo = np.empty((0, len(self.labels)), dtype=float)
        self._g_hi = np.empty((0, len(self.labels)), dtype=float)
        self._main_hf_query_keys: list[str] = []
        self._main_hf_key_set: set[str] = set()
        self._look_cache: dict[int, dict] = {}
        self.hf_call_ledger: list[dict] = []

    @property
    def main_hf_queries_evaluated(self) -> int:
        return int(self._hf_evaluated)

    @property
    def main_hf_query_keys(self) -> list[str]:
        return list(self._main_hf_query_keys)

    def _eval_densities_and_integrands(self, batch, hf_log_f=None, ctrl_log_f=None):
        n_rows = len(batch["region"])
        reg = batch["region"]
        lp = batch["log_pre"]
        lj = batch["log_jac"]
        src = batch["source_u"]

        tilts = np.zeros((n_rows, len(self.adopted_states)), dtype=float)
        for j, st in enumerate(self.adopted_states):
            cand = st["candidate"]
            if cand.name != "base":
                phi = st["dictionary"].transform(
                    batch["y"], src, lp, lj, reg,
                    source=cand.source, beta_index=cand.beta_index,
                    bandwidth_index=cand.bandwidth_index, variant=cand.variant,
                )
                tilts[:, j] = phi @ cand.alpha

        def _dens(which):
            log_q = np.empty((n_rows, len(self.adopted_states)), dtype=float)
            terms = [math.log(0.75) + lp - math.log(self.base_tot)]
            for j, st in enumerate(self.adopted_states):
                m_vec = st["masses"] if which == "point" else st["bounds"][:, 1 if which == "lower" else 0]
                log_q[:, j] = lp - tilts[:, j] - np.log(m_vec[reg])
                lam = st["candidate"].k / 8.0
                prop = np.where(reg == 0, lam, 1.0 - lam)
                terms.append(np.log(0.25 * prop / len(self.adopted_states)) + log_q[:, j])
            return logsumexp(np.stack(terms), axis=0), log_q

        log_r_pt, log_q_pt = _dens("point")
        log_r_lo, log_q_lo = _dens("lower")
        log_r_hi, log_q_hi = _dens("upper")

        def _make_mat(log_f_vec, log_r_vec, log_q_mat):
            cond = {}
            for j, st in enumerate(self.adopted_states):
                mat = np.full((n_rows, 2), -np.inf)
                mat[np.arange(n_rows), reg] = log_q_mat[:, j]
                cond[st["id"]] = mat
            return reference_integrands(log_f_vec, log_r_vec, reg, cond)

        out = {
            "tilt": tilts,
            "log_r_pt": log_r_pt, "log_q_pt": log_q_pt,
            "log_r_lo": log_r_lo, "log_r_hi": log_r_hi,
            "log_q_lo": log_q_lo, "log_q_hi": log_q_hi,
        }
        if hf_log_f is not None:
            g_pt, labels = _make_mat(hf_log_f, log_r_pt, log_q_pt)
            g_lo, _ = _make_mat(hf_log_f, log_r_hi, log_q_hi)
            g_hi, _ = _make_mat(hf_log_f, log_r_lo, log_q_lo)
            out.update(g_pt=g_pt, g_lo=g_lo, g_hi=g_hi, labels=labels)
        if ctrl_log_f is not None:
            h_pt, labels_h = _make_mat(ctrl_log_f, log_r_pt, log_q_pt)
            h_lo, _ = _make_mat(ctrl_log_f, log_r_hi, log_q_hi)
            h_hi, _ = _make_mat(ctrl_log_f, log_r_lo, log_q_lo)
            out.update(h_pt=h_pt, h_lo=h_lo, h_hi=h_hi, labels=labels_h)
        return out

    def _ensure_hf_prefix(self, n_k: int) -> None:
        if n_k <= self._hf_evaluated:
            return
        start, stop = self._hf_evaluated, int(n_k)
        new_keys = [f"{self.mol}/ref_main/idx-{i:06d}" for i in range(start, stop)]
        if any(k in self._main_hf_key_set for k in new_keys):
            raise RuntimeError("主参考惰性查询出现重复 query_key")
        # Evaluate world.evaluate_hf ONLY on the incremental slice [start:stop]
        y_inc = self._main_batch["y"][start:stop]
        reg_inc = self._main_batch["region"][start:stop]
        lj_inc = self._main_batch["log_jac"][start:stop]
        hf_inc = self.world.evaluate_hf(y_inc, reg_inc)
        log_f_inc = -hf_inc + lj_inc

        # Reuse precomputed cheap-pool density arrays on [start:stop]
        n_inc = stop - start
        def _make_mat_slice(log_f_vec, log_r_vec, log_q_mat):
            cond = {}
            for j, st in enumerate(self.adopted_states):
                mat = np.full((n_inc, 2), -np.inf)
                mat[np.arange(n_inc), reg_inc] = log_q_mat[:, j]
                cond[st["id"]] = mat
            return reference_integrands(log_f_vec, log_r_vec, reg_inc, cond)[0]

        g_pt_inc = _make_mat_slice(log_f_inc, self._cheap_eval["log_r_pt"][start:stop], self._cheap_eval["log_q_pt"][start:stop])
        g_lo_inc = _make_mat_slice(log_f_inc, self._cheap_eval["log_r_hi"][start:stop], self._cheap_eval["log_q_hi"][start:stop])
        g_hi_inc = _make_mat_slice(log_f_inc, self._cheap_eval["log_r_lo"][start:stop], self._cheap_eval["log_q_lo"][start:stop])

        self._main_hf_log_f = np.concatenate([self._main_hf_log_f, log_f_inc])
        self._g_pt = np.concatenate([self._g_pt, g_pt_inc], axis=0)
        self._g_lo = np.concatenate([self._g_lo, g_lo_inc], axis=0)
        self._g_hi = np.concatenate([self._g_hi, g_hi_inc], axis=0)
        self._main_hf_query_keys.extend(new_keys)
        self._main_hf_key_set.update(new_keys)
        self._hf_evaluated = stop
        self.hf_call_ledger.append({
            "start": start,
            "stop": stop,
            "new_queries": int(stop - start),
            "cumulative_main_hf": int(stop),
            "first_key": new_keys[0],
            "last_key": new_keys[-1],
        })

    def evaluate_look(self, n_hf: int) -> dict:
        n_k = int(n_hf)
        if n_k not in self.prefixes:
            raise ValueError(f"请求的参考档位 {n_k} 不在冻结前缀 {self.prefixes} 中")
        if n_k in self._look_cache:
            return self._look_cache[n_k]

        self._ensure_hf_prefix(n_k)

        g_pt = self._g_pt[:n_k]
        g_lo = self._g_lo[:n_k]
        g_hi = self._g_hi[:n_k]
        h_pt = self._cheap_eval["h_pt"]
        h_lo = self._cheap_eval["h_lo"]
        h_hi = self._cheap_eval["h_hi"]

        estimates = np.array([
            float(g_pt[:, j].mean() + self.raw_b[j] * (h_pt[:, j].mean() - h_pt[:n_k, j].mean()))
            for j in range(len(self.labels))
        ])
        raw_intervals = []
        for j in range(len(self.labels)):
            c_j = float(self.raw_b[j]) * (1.0 - n_k / self.cheap_n)
            res_range = (
                _paired_residual_range(self.labels[j], j, c_j, self.g_ranges[j], self.h_ranges[j], self.ranges_dict)
                if self.has_paired else None
            )
            f_bounds = None
            if res_range is not None:
                r_lo_n = self._cheap_eval["log_r_lo"][:n_k]
                r_hi_n = self._cheap_eval["log_r_hi"][:n_k]
                q_lo_n = self._cheap_eval["log_q_lo"][:n_k]
                q_hi_n = self._cheap_eval["log_q_hi"][:n_k]
                reg_n = self._main_batch["region"][:n_k]
                fl = np.zeros(n_k, dtype=float)
                fh = np.zeros(n_k, dtype=float)
                if j in (0, 1):
                    mask = reg_n == j
                    diff_num = np.exp(self._main_hf_log_f[:n_k][mask]) - c_j * np.exp(self._main_ctrl_log_f[:n_k][mask])
                    inv_r_lo = np.exp(-r_hi_n[mask])
                    inv_r_hi = np.exp(-r_lo_n[mask])
                    fl[mask] = np.where(diff_num >= 0, diff_num * inv_r_lo, diff_num * inv_r_hi)
                    fh[mask] = np.where(diff_num >= 0, diff_num * inv_r_hi, diff_num * inv_r_lo)
                else:
                    s_idx = (j - 2) // 2
                    target_r = (j - 2) % 2
                    mask = reg_n == target_r
                    diff_num = np.exp(2.0 * self._main_hf_log_f[:n_k][mask]) - c_j * np.exp(2.0 * self._main_ctrl_log_f[:n_k][mask])
                    inv_d_lo = np.exp(-(q_hi_n[mask, s_idx] + r_hi_n[mask]))
                    inv_d_hi = np.exp(-(q_lo_n[mask, s_idx] + r_lo_n[mask]))
                    fl[mask] = np.where(diff_num >= 0, diff_num * inv_d_lo, diff_num * inv_d_hi)
                    fh[mask] = np.where(diff_num >= 0, diff_num * inv_d_hi, diff_num * inv_d_lo)
                f_bounds = (np.nextafter(fl, -np.inf), np.nextafter(fh, np.inf))
            ci = _control_interval(
                g_lo[:, j], g_hi[:, j], h_lo[:, j], h_hi[:, j],
                float(self.raw_b[j]), self.g_ranges[j], self.h_ranges[j], self.allocation,
                residual_range=res_range, first_bounds=f_bounds,
            )
            raw_intervals.append(ci)

        i_c_est, i_o_est = float(estimates[0]), float(estimates[1])
        p_est = i_c_est / (i_c_est + i_o_est) if min(i_c_est, i_o_est) > 0 else None
        f_est = -self.rt * math.log(i_c_est / i_o_est) if min(i_c_est, i_o_est) > 0 else None
        with _IV_LOCK:
            old = mp.iv.prec
            try:
                mp.iv.prec = 128
                if raw_intervals[0].low > 0 and raw_intervals[1].low > 0:
                    ic_iv = mp.iv.mpf([raw_intervals[0].low, raw_intervals[0].high])
                    io_iv = mp.iv.mpf([raw_intervals[1].low, raw_intervals[1].high])
                    p_ci = {
                        "low": max(0.0, float(np.nextafter(float((ic_iv.a / (ic_iv.a + io_iv.b)).a), -math.inf))),
                        "high": min(1.0, float(np.nextafter(float((ic_iv.b / (ic_iv.b + io_iv.a)).b), math.inf))),
                        "status": "ok",
                    }
                    f_iv = -mp.iv.mpf(self.rt) * mp.iv.log(ic_iv / io_iv)
                    f_ci = {
                        "low": float(np.nextafter(float(f_iv.a), -math.inf)),
                        "high": float(np.nextafter(float(f_iv.b), math.inf)),
                        "status": "ok",
                    }
                else:
                    p_ci, f_ci = None, None
            finally:
                mp.iv.prec = old

        auxiliary_intervals = None
        if self.compute_conditional_auxiliary and self._laplace_frozen is not None:
            hf_kdata = {
                "region": self._main_batch["region"][:n_k],
                "log_pre": self._main_batch["log_pre"][:n_k],
                "tilt": self._cheap_eval["tilt"][:n_k],
                "hf_log_f": self._main_hf_log_f[:n_k],
            }
            cheap_kdata = {
                "region": self._main_batch["region"],
                "log_pre": self._main_batch["log_pre"],
                "tilt": self._cheap_eval["tilt"],
                "control_log_f": self._main_ctrl_log_f,
            }
            hf_dens_lo = (self._cheap_eval["log_r_lo"][:n_k], self._cheap_eval["log_q_lo"][:n_k])
            hf_dens_hi = (self._cheap_eval["log_r_hi"][:n_k], self._cheap_eval["log_q_hi"][:n_k])
            cheap_dens_lo = (self._cheap_eval["log_r_lo"], self._cheap_eval["log_q_lo"])
            cheap_dens_hi = (self._cheap_eval["log_r_hi"], self._cheap_eval["log_q_hi"])
            kernel_intervals = []
            for spec, kb in zip(self._laplace_specs, self._kernel_b):
                st_obj = self._state_lookup[spec["state"]]
                st_idx = self._state_index[spec["state"]]
                _, gl_k, gu_k = _kernel(
                    hf_kdata, self._cheap_eval["log_r_pt"][:n_k], self._cheap_eval["log_q_pt"][:n_k],
                    st_idx, st_obj, spec, "hf_log_f",
                    density_lower=hf_dens_lo, density_upper=hf_dens_hi,
                )
                _, hl_k, hu_k = _kernel_outward_fast(
                    cheap_kdata, self._cheap_eval["log_r_pt"], self._cheap_eval["log_q_pt"],
                    st_idx, st_obj, spec, "control_log_f",
                    density_lower=cheap_dens_lo, density_upper=cheap_dens_hi,
                )
                g_cap = _kernel_bound(spec, len(self._state_objs), st_obj, self.world.log_v_bounds)
                h_cap = _kernel_bound(spec, len(self._state_objs), st_obj, self.world.control_log_v_bounds)
                k_ci = _control_interval(gl_k, gu_k, hl_k, hu_k, float(kb), (0.0, g_cap), (0.0, h_cap), self.allocation)
                kernel_intervals.append(k_ci)
            auxiliary_intervals = _auxiliary_bounds(
                self._state_objs, self._state_objs, self._laplace_frozen, self._laplace_specs,
                kernel_intervals, raw_intervals[:2], {"log_v_bounds": self.world.log_v_bounds}, self.rt,
            )

        look_dict = json_value({
            "status": "ok" if all(ci.status == "ok" for ci in raw_intervals) and p_ci is not None else "unresolved",
            "issues": [],
            "population": p_est,
            "free_energy": f_est,
            "labels": self.labels,
            "integral_estimates": estimates.tolist(),
            "integral_intervals": [ci.to_dict() for ci in raw_intervals],
            "conditional_auxiliary_intervals": auxiliary_intervals if auxiliary_intervals is not None else {},
            "conditional_auxiliary_computed": bool(auxiliary_intervals is not None),
            "n_hf": n_k,
            "n_cheap": self.cheap_n,
            "pilot_hf": self.pilot_n,
            "pilot_reused": False,
            "lazy_hf_evaluation": True,
            "main_hf_queries_evaluated": self._hf_evaluated,
            "main_hf_query_keys_count": len(self._main_hf_query_keys),
            "paired_residual_certificate_active": self.has_paired,
            "main_control_failure": None,
            "total_components": self.total_components,
            "allocation_per_bound": self.allocation,
            "planned_hf_prefixes": list(self.prefixes),
            "precision": {
                "status": "ok" if p_ci is not None else "unresolved",
                "population_interval": p_ci,
                "free_energy_interval": f_ci,
            },
            "input_identity": self.identity,
            "provenance": "simulated",
        })
        self._look_cache[n_k] = look_dict
        return look_dict

    def counterfactual_all_looks_diagnostic(self) -> dict[int, dict]:
        """Explicit opt-in offline counterfactual diagnostic over all prefixes (NOT primary stopping usage)."""
        out = {}
        for p in self.prefixes:
            row = dict(self.evaluate_look(p))
            row["diagnostic_only"] = True
            row["provenance"] = "counterfactual_diagnostic"
            row["counts_as_primary_stopping_usage"] = False
            out[int(p)] = row
        return out


def build_simulated_molecule_reference_looks(
    world: SimulatedMoleculeWorld,
    group_results: list[dict],
    *,
    master_seed: int = 1024,
    prefixes: tuple[int, ...] = (512, 1024, 1536, 2048),
    pilot_n: int = 256,
    cheap_n: int = 2**18,
    use_paired_residual_cert: bool = True,
    total_components: int = 61888,
    delta_ref: float = 1.0 / 360.0,
) -> dict[int, dict]:
    """Offline counterfactual diagnostic evaluating all prefixes (explicitly tagged diagnostic_only)."""
    session = LazyMoleculeReferenceSession(
        world, group_results,
        master_seed=master_seed, prefixes=prefixes, pilot_n=pilot_n, cheap_n=cheap_n,
        use_paired_residual_cert=use_paired_residual_cert,
        total_components=total_components, delta_ref=delta_ref,
    )
    return session.counterfactual_all_looks_diagnostic()


def branch_universal_min_regional_n(
    search_grid: SearchGrid,
    *,
    production_n: int = 512,
    n_star_menu: tuple[int, ...] = PRODUCTION_MENU,
    endpoint: str = "equal_precision",
) -> int:
    """Minimum regional sample count guaranteed across 100% of allowed selection & fallback branches.

    Covers all quotas in search_grid.quota_numerators across both regions C (k/8) and O ((8-k)/8),
    plus the 'base' fallback quota (k=4), across all allowed menu prefixes (min(n_star_menu) for
    equal_precision, or production_n for equal_budget). Never depends on realized group selections.
    """
    quotas = tuple(int(k) for k in search_grid.quota_numerators)
    if not quotas or any(k not in range(1, 8) for k in quotas):
        raise ValueError("search_grid.quota_numerators 必须全部位于 1..7")
    min_k_region = min(4, min(quotas), 8 - max(quotas))
    if endpoint == "equal_budget":
        min_n = int(production_n)
    elif endpoint == "equal_precision":
        min_n = int(min(n_star_menu))
    else:
        raise ValueError(f"未知端点类型: {endpoint}")
    n_r = (min_n * min_k_region) // 8
    if n_r < 1:
        raise ValueError("分支全域最小区域样本数必须为正整数")
    return int(n_r)


def prior_halfwidth_structural_upper(
    world: SimulatedMoleculeWorld,
    *,
    l1_radius: float = 2.0,
    log_constant_ratio_margin: float = 0.05,
    min_regional_n: int | None = None,
    delta_region: float = 0.0225,
    search_grid: SearchGrid | None = None,
    n_star_menu: tuple[int, ...] = PRODUCTION_MENU,
    production_n: int = 512,
    endpoint: str = "equal_precision",
) -> float:
    """Strictly prior structural upper bound on deployment 95% free-energy halfwidth (kcal/mol).

    Derived purely from pre-declared world.log_v_bounds, world.rt, ||alpha||_1 <= l1_radius,
    log_constant_ratio_margin, and optional pre-declared min_regional_n (or derived branch-universally
    from search_grid + n_star_menu via branch_universal_min_regional_n) BEFORE observing any
    production halfwidths (never inflated from observed data).

    - When min_regional_n is None and search_grid is None: returns the universal n >= 1 ceiling
      rt * (osc_0 + osc_1 + 4 * l1_radius + log_constant_ratio_margin).
    - Otherwise: applies the exact deterministic finite-sample theorem of general_log_mean_interval
      (estimation.py:96-175, statistics.py:313-327) across 100% of allowed branches.
    """
    if min_regional_n is None and search_grid is not None:
        min_regional_n = branch_universal_min_regional_n(
            search_grid, production_n=production_n, n_star_menu=n_star_menu, endpoint=endpoint,
        )
    osc = np.diff(np.asarray(world.log_v_bounds, dtype=float), axis=1).ravel()
    omegas = [float(osc[0]) + 2.0 * float(l1_radius), float(osc[1]) + 2.0 * float(l1_radius)]
    if min_regional_n is None:
        return float(np.nextafter(
            float(world.rt) * (omegas[0] + omegas[1] + float(log_constant_ratio_margin)),
            math.inf,
        ))
    n_r = int(min_regional_n)
    if n_r < 1:
        raise ValueError("先验最小区域样本数 min_regional_n 须为正整数")
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            width_sum = mp.iv.mpf(0)
            for omega in omegas:
                w_struct = 2 * mp.iv.mpf(omega)
                if omega == 0.0:
                    w_reg = mp.iv.mpf(0)
                else:
                    _, _, eps = oscillation_parameters(omega, n_r, delta_region)
                    if eps < 1.0:
                        eps_iv = mp.iv.mpf(float(eps))
                        # Account for outward ULP step in general_log_mean_interval bisection
                        w_bennett = mp.iv.log((1 + eps_iv) / (1 - eps_iv)) + mp.iv.mpf(max(1.0, omega)) * (mp.iv.mpf(2) ** -48)
                        w_reg = w_bennett if w_bennett.b < w_struct.b else w_struct
                    else:
                        w_reg = w_struct
                width_sum += w_reg
            total = mp.iv.mpf(float(world.rt)) * (mp.iv.mpf(float(log_constant_ratio_margin)) + width_sum / 2)
            return float(np.nextafter(float(total.b), math.inf))
        finally:
            mp.iv.prec = old


def _full_menu_cost_boxes(
    tp: SimulatedTimingProfile,
    n_star_menu: tuple[int, ...],
    *,
    calibration_n: int,
    validation_n: int,
    batches: int,
) -> tuple[float, float, float]:
    """Exact full-menu extrema (box_lo, box_hi, box_omega) across ALL (n_ss, n_mv, is_fallback) menu pairs."""
    menu_sorted = sorted({int(x) for x in n_star_menu})
    mom = timing_query_moments(tp)
    box_lo = math.inf
    box_hi = -math.inf
    box_omega = 0.0
    for n_s in menu_sorted:
        cb_diag = conditional_graham_cost_bounds(
            tp, n_ss=n_s, n_mv=n_s,
            calibration_n=calibration_n, validation_n=validation_n,
            is_fallback=True, batches=batches, moments=mom,
        )
        box_lo = min(box_lo, cb_diag["baseline_mean_lower_hours"])
        box_hi = max(box_hi, cb_diag["baseline_mean_upper_hours"])
        box_omega = max(box_omega, cb_diag["positive_diff_second_moment_upper_hours2"])
        for n_m in menu_sorted:
            cb = conditional_graham_cost_bounds(
                tp, n_ss=n_s, n_mv=n_m,
                calibration_n=calibration_n, validation_n=validation_n,
                is_fallback=False, batches=batches, moments=mom,
            )
            box_omega = max(box_omega, cb["positive_diff_second_moment_upper_hours2"])
    return float(box_lo), float(box_hi), float(box_omega)


def freeze_prior_cost_certificate(
    worlds: dict[str, SimulatedMoleculeWorld],
    molecules: tuple[str, ...] = PAPER_MOLECULES,
    *,
    calibration_n: int = 256,
    validation_n: int = 512,
    n_star_menu: tuple[int, ...] = PRODUCTION_MENU,
    batches: int = 4,
) -> dict:
    """Construct a STRICTLY PRIOR S81 RunCertificate BEFORE any test batches are observed (P8-巡检-006).

    Computes deterministic prior bounds [L_ss_m, U_ss_m], [L_mv_m, U_mv_m], and positive-difference
    second moment omega_m purely from each molecule's pre-declared SimulatedTimingProfile contract
    (support [hf_min_seconds, max_attempts * hf_max_seconds] or pre-fixed discrete diff atom law).
    """
    n_min = int(min(n_star_menu))
    n_max = int(max(n_star_menu))
    ss_lower_by_mol, ss_upper_by_mol = {}, {}
    mv_lower_by_mol, mv_upper_by_mol = {}, {}
    diff_atoms_by_mol: dict[str, list[float] | None] = {}
    diff_weights_by_mol: dict[str, list[float] | None] = {}
    omegas = []

    for mol in molecules:
        tp = worlds[mol].timing
        t_min = tp.effective_hf_min_seconds
        t_max_total = float(tp.max_attempts) * tp.effective_hf_max_seconds
        workers = max(1, int(tp.hf_workers))
        flow_sec = float(tp.flow_build_hours) * 3600.0

        def _hf_bounds(n_q: int) -> tuple[float, float]:
            # Exact schedule_replay bounds for n_q queries across `workers` parallel slots
            per_worker_lo = math.ceil(n_q / workers) * t_min
            per_worker_hi = math.ceil(n_q / workers) * t_max_total
            return per_worker_lo, per_worker_hi

        cal_lo, cal_hi = _hf_bounds(calibration_n)
        val_lo, val_hi = _hf_bounds(validation_n)
        prod_lo, prod_hi = _hf_bounds(n_min)[0], _hf_bounds(n_max)[1]

        fixed_ss = (
            flow_sec + tp.search_seconds_ss + tp.constant_bank_seconds_ss
            + tp.validation_overhead_seconds_ss + tp.postprocess_seconds
            + (calibration_n + validation_n) * tp.source_seconds_per_point_single
        )
        fixed_mv = (
            flow_sec + tp.search_seconds_ss + tp.search_seconds_mv_extra
            + tp.constant_bank_seconds_ss + tp.constant_bank_seconds_mv_extra
            + tp.validation_overhead_seconds_ss + tp.validation_overhead_seconds_mv_extra
            + tp.postprocess_seconds
            + (calibration_n + validation_n) * tp.source_seconds_per_point_mv
        )

        l_ss = (fixed_ss + cal_lo + val_lo + prod_lo + n_min * tp.source_seconds_per_point_single) / 3600.0
        u_ss = (fixed_ss + cal_hi + val_hi + prod_hi + n_max * tp.source_seconds_per_point_single) / 3600.0
        l_mv = (fixed_mv + cal_lo + val_lo + prod_lo + n_min * tp.source_seconds_per_point_mv) / 3600.0
        u_mv = (fixed_mv + cal_hi + val_hi + prod_hi + n_max * tp.source_seconds_per_point_mv) / 3600.0

        ss_lower_by_mol[mol] = float(np.nextafter(l_ss, -math.inf))
        ss_upper_by_mol[mol] = float(np.nextafter(u_ss, math.inf))
        mv_lower_by_mol[mol] = float(np.nextafter(l_mv, -math.inf))
        mv_upper_by_mol[mol] = float(np.nextafter(u_mv, math.inf))

        if tp.fixed_diff_atoms_hours is not None:
            atoms = np.asarray(tp.fixed_diff_atoms_hours, dtype=float)
            if atoms.ndim != 1 or len(atoms) == 0 or not np.isfinite(atoms).all():
                raise ValueError("预声明离散差分原子必须为非空有限一维序列")
            weights = (
                np.full(len(atoms), 1.0 / len(atoms))
                if tp.fixed_diff_atom_weights is None
                else np.asarray(tp.fixed_diff_atom_weights, dtype=float)
            )
            if (
                weights.shape != atoms.shape
                or not np.isfinite(weights).all()
                or not math.isclose(float(weights.sum()), 1.0, rel_tol=1e-12, abs_tol=1e-12)
                or np.any(weights < 0)
            ):
                raise ValueError("预声明离散原子权重非法")
            diff_atoms_by_mol[mol] = [float(a) for a in atoms]
            diff_weights_by_mol[mol] = [float(w) for w in weights]
            # Exact enumeration of pre-fixed finite-atom distribution of 4-batch mean BEFORE test draw
            moment2 = 0.0
            for combo in itertools.product(range(len(atoms)), repeat=batches):
                prob = float(np.prod([weights[idx] for idx in combo]))
                mean_d = float(np.mean([atoms[idx] for idx in combo]))
                if mean_d > 0.0:
                    moment2 += prob * mean_d * mean_d
            omegas.append(float(np.nextafter(moment2, math.inf)))
        else:
            diff_atoms_by_mol[mol] = None
            diff_weights_by_mol[mol] = None
            # Exact branch-universal deterministic Graham bound over the FULL Cartesian product
            # n_star_menu x n_star_menu (no monotonicity assumption in n_ss or max_pos_n_diff premise!)
            _, _, full_omega = _full_menu_cost_boxes(
                tp, n_star_menu,
                calibration_n=calibration_n, validation_n=validation_n, batches=batches,
            )
            omegas.append(full_omega)

    # For continuous (non-atom) mode, Graham expectation bounds on E[T_ss] are exact for coverage_error=0.0
    if all(diff_atoms_by_mol[m] is None for m in molecules):
        mean_lo = {}
        mean_hi = {}
        for mol in molecules:
            tp = worlds[mol].timing
            b_lo, b_hi, _ = _full_menu_cost_boxes(
                tp, n_star_menu,
                calibration_n=calibration_n, validation_n=validation_n, batches=batches,
            )
            mean_lo[mol] = max(ss_lower_by_mol[mol], b_lo)
            mean_hi[mol] = min(ss_upper_by_mol[mol], b_hi)
        cert_base_lo = float(min(mean_lo.values()))
        cert_base_hi = tuple(mean_hi[m] for m in molecules)
    else:
        cert_base_lo = float(min(ss_lower_by_mol.values()))
        cert_base_hi = tuple(ss_upper_by_mol[m] for m in molecules)

    cert = RunCertificate(
        baseline_lower_hours=cert_base_lo,
        baseline_upper_hours=cert_base_hi,
        positive_difference_second_moment_hours2=tuple(omegas),
        basis="Strictly prior S81 certificate from frozen pre-declared generative timing contract (provenance='simulated')",
        coverage_error=0.0,
    )
    return {
        "certificate": cert,
        "ss_bounds_hours": {m: [ss_lower_by_mol[m], ss_upper_by_mol[m]] for m in molecules},
        "mv_bounds_hours": {m: [mv_lower_by_mol[m], mv_upper_by_mol[m]] for m in molecules},
        "fixed_diff_atoms_hours": diff_atoms_by_mol,
        "fixed_diff_atom_weights": diff_weights_by_mol,
        "full_unconstrained_menu_covered": True,
        "frozen_prior_to_test": True,
    }


def certify_prior_cost_certificate_from_stream(
    worlds: dict[str, SimulatedMoleculeWorld],
    prior_selection_draws: dict[str, list[tuple[int, int, bool]]],
    *,
    prior_cost_seed: int,
    forbidden_seeds: tuple[int, ...] = (1024,),
    molecules: tuple[str, ...] = PAPER_MOLECULES,
    calibration_n: int = 256,
    validation_n: int = 512,
    n_star_menu: tuple[int, ...] = PRODUCTION_MENU,
    batches: int = 4,
) -> dict:
    """Option 5B strictly prior statistical S81 RunCertificate (coverage_error=1/720, P8-巡检-006/007).

    Certifies (baseline_lower_hours, baseline_upper_hours, positive_difference_second_moment_hours2)
    via bounded_mean_interval at total error <= 1/720 (12 one-sided bounds across 4 molecules,
    each at delta_one_sided = (1/720)/12) over a STRICTLY DISJOINT pre-test calibration stream
    (`prior_cost_seed` forbidden from matching `master_seed=1024` or any verification stream seed)
    covering the FULL UNCONSTRAINED `n_star_menu` with ZERO unproved `max_pos_n_diff` assumption.
    """
    if int(prior_cost_seed) in {int(s) for s in forbidden_seeds}:
        raise ValueError(f"独立先验成本证书种子 prior_cost_seed={prior_cost_seed} 不得与测试或复核流种子重叠")
    menu_set = {int(x) for x in n_star_menu}
    n_min, n_max = min(menu_set), max(menu_set)

    # First obtain exact deterministic individual timing support bounds & full-menu structural boxes
    det_contract = freeze_prior_cost_certificate(
        worlds, molecules,
        calibration_n=calibration_n, validation_n=validation_n,
        n_star_menu=n_star_menu, batches=batches,
    )
    delta_one_sided = (1.0 / 720.0) / (3 * len(molecules))
    # Two-sided bounded_mean_interval at 2 * delta_one_sided gives exact one-sided tail <= delta_one_sided
    bm_delta = 2.0 * delta_one_sided

    base_lo_certified: dict[str, float] = {}
    base_hi_certified: dict[str, float] = {}
    omega_certified: dict[str, float] = {}
    draw_counts: dict[str, int] = {}

    for mol in molecules:
        draws = list(prior_selection_draws.get(mol) or [])
        if len(draws) < 2:
            raise ValueError(f"分子 {mol} 的独立先验成本认证流至少需要 2 条独立样本")
        tp = worlds[mol].timing
        mom = timing_query_moments(tp)
        box_lo, box_hi, box_omega = _full_menu_cost_boxes(
            tp, n_star_menu,
            calibration_n=calibration_n, validation_n=validation_n, batches=batches,
        )

        l_vals, u_vals, w_vals = [], [], []
        for n_ss, n_mv, is_fb in draws:
            n_ss_i, n_mv_i = int(n_ss), int(n_mv)
            if n_ss_i not in menu_set or n_mv_i not in menu_set:
                raise ValueError(f"独立先验流样本 ({n_ss_i}, {n_mv_i}) 超出冻结菜单 {sorted(menu_set)}")
            cb = conditional_graham_cost_bounds(
                tp, n_ss=n_ss_i, n_mv=n_mv_i,
                calibration_n=calibration_n, validation_n=validation_n,
                is_fallback=bool(is_fb), batches=batches, moments=mom,
            )
            l_vals.append(cb["baseline_mean_lower_hours"])
            u_vals.append(cb["baseline_mean_upper_hours"])
            w_vals.append(cb["positive_diff_second_moment_upper_hours2"])

        ci_lo = bounded_mean_interval(np.asarray(l_vals, dtype=float), box_lo, box_hi, bm_delta)
        ci_hi = bounded_mean_interval(np.asarray(u_vals, dtype=float), box_lo, box_hi, bm_delta)
        ci_w = bounded_mean_interval(np.asarray(w_vals, dtype=float), 0.0, box_omega, bm_delta)
        if ci_lo.status != "ok" or ci_hi.status != "ok" or ci_w.status != "ok":
            raise RuntimeError(f"分子 {mol} 的独立先验成本 BM 认证未收敛")
        base_lo_certified[mol] = max(box_lo, float(ci_lo.low))
        base_hi_certified[mol] = min(box_hi, float(ci_hi.high))
        omega_certified[mol] = min(box_omega, float(ci_w.high))
        draw_counts[mol] = len(draws)

    cert = RunCertificate(
        baseline_lower_hours=float(min(base_lo_certified.values())),
        baseline_upper_hours=tuple(base_hi_certified[m] for m in molecules),
        positive_difference_second_moment_hours2=tuple(omega_certified[m] for m in molecules),
        basis=(
            f"Option 5B strictly prior statistical S81 certificate (coverage_error=1/720, "
            f"prior_cost_seed={int(prior_cost_seed)}, draws={draw_counts}, full unconstrained n_star_menu, provenance='simulated')"
        ),
        coverage_error=1.0 / 720.0,
    )
    return {
        "certificate": cert,
        "ss_bounds_hours": det_contract["ss_bounds_hours"],
        "mv_bounds_hours": det_contract["mv_bounds_hours"],
        "fixed_diff_atoms_hours": {m: None for m in molecules},
        "fixed_diff_atom_weights": {m: None for m in molecules},
        "prior_cost_seed": int(prior_cost_seed),
        "disjoint_from_seeds": sorted({int(s) for s in forbidden_seeds}),
        "prior_draws_per_mol": draw_counts,
        "coverage_error": 1.0 / 720.0,
        "full_unconstrained_menu_covered": True,
        "frozen_prior_to_test": True,
    }


def evaluate_cost_gate_with_prior_certificate(
    results: dict,
    prior_contract: dict,
    molecules: tuple[str, ...] = PAPER_MOLECULES,
    *,
    groups: int = 5,
    batches: int = 4,
    precision_confirmed: bool = False,
    diff_atom_tol_hours: float = 1e-6,
) -> dict:
    """Validate observed batch timings against the strictly prior contract and run paired_cost_gate.

    Checks individual SS/MV prior support bounds AND, whenever `fixed_diff_atoms_hours` was declared
    for a molecule to compute `omega`, enforces that every paired batch difference `mv_b - ss_b`
    belongs to the declared atom set (within `diff_atom_tol_hours`). Any violation triggers
    `status='incompatible'` (NEVER inflates certificate bounds from observed data).
    """
    cert: RunCertificate = prior_contract["certificate"]
    ss_bounds = prior_contract["ss_bounds_hours"]
    mv_bounds = prior_contract["mv_bounds_hours"]
    declared_atoms_map = prior_contract.get("fixed_diff_atoms_hours") or {}
    diffs = np.zeros((len(molecules), groups), dtype=float)
    violations = []

    for m_idx, mol in enumerate(molecules):
        deployments = (results.get(mol) or {}).get("deployment_costs", {}).get("deployments", [])
        ep_rows = [r for r in deployments if r.get("endpoint") == "equal_precision" and r.get("status") == "reconstructed"]
        by_gbm: dict[tuple[int, int, str], float] = {}
        for r in ep_rows:
            key = (int(r.get("group", -1)), int(r.get("batch", -1)), str(r.get("method", "")))
            if key in by_gbm:
                return {"status": "incompatible", "reason": f"duplicate_cost_batch:{mol}/g{key[0]}/b{key[1]}/{key[2]}"}
            by_gbm[key] = float(r["cold_start_seconds"]) / 3600.0
        declared_atoms = declared_atoms_map.get(mol)
        for g in range(groups):
            batch_diffs = []
            for b in range(batches):
                if (g, b, "ss") not in by_gbm or (g, b, "mv") not in by_gbm:
                    return {"status": "undecided", "reason": f"incomplete_cost_batches:{mol}/g{g}/b{b}"}
                ss_val = by_gbm[(g, b, "ss")]
                mv_val = by_gbm[(g, b, "mv")]
                if ss_val < ss_bounds[mol][0] or ss_val > ss_bounds[mol][1]:
                    violations.append({
                        "molecule": mol, "group": g, "batch": b, "method": "ss",
                        "kind": "outside_individual_prior_bounds",
                        "observed_hours": ss_val, "prior_bounds": ss_bounds[mol],
                    })
                if mv_val < mv_bounds[mol][0] or mv_val > mv_bounds[mol][1]:
                    violations.append({
                        "molecule": mol, "group": g, "batch": b, "method": "mv",
                        "kind": "outside_individual_prior_bounds",
                        "observed_hours": mv_val, "prior_bounds": mv_bounds[mol],
                    })
                diff_b = mv_val - ss_val
                if declared_atoms is not None:
                    if not any(abs(diff_b - float(atom)) <= diff_atom_tol_hours for atom in declared_atoms):
                        violations.append({
                            "molecule": mol, "group": g, "batch": b,
                            "kind": "diff_outside_declared_atoms",
                            "observed_diff_hours": diff_b,
                            "declared_diff_atoms_hours": [float(a) for a in declared_atoms],
                            "tolerance_hours": float(diff_atom_tol_hours),
                        })
                batch_diffs.append(diff_b)
            diffs[m_idx, g] = float(np.mean(batch_diffs))

    if violations:
        return {
            "status": "incompatible",
            "reason": "observed_timing_violates_prior_contract_bounds",
            "violations": violations,
            "precision_confirmed": bool(precision_confirmed),
        }
    return paired_cost_gate(diffs, cert, precision_confirmed=bool(precision_confirmed))


def build_constant_bank_ledger(base_results: dict, config: dict) -> dict:
    """Bind actual constant-bank prefixes, stopping looks, and per-role sample counts from ledger (P8-巡检-009)."""
    phys = config.get("physical") or {}
    declared_prefixes = [int(x) for x in (phys.get("bank_prefixes") or [])]
    molecules = tuple(
        item["id"] if isinstance(item, dict) else str(item)
        for item in (config.get("molecules") or base_results.keys())
    )
    per_group_roles = []
    hist: dict[str, int] = {}
    config_mismatches = []
    for m in molecules:
        for grp in (base_results.get(m) or {}).get("groups", []):
            g_id = int(grp["group"])
            for role in ("calibration_constants", "validation_constants", "production_constants"):
                bank = grp.get(role) or {}
                actual_sz = int(bank.get("bank_size", 0))
                stop_look = int(bank.get("stopping_look", actual_sz))
                rec_prefixes = bank.get("bank_prefixes")
                rec_prefixes_int = [int(x) for x in rec_prefixes] if isinstance(rec_prefixes, (list, tuple)) else None
                certs = bank.get("certificates") or {}
                errs = [
                    float(c["point_error"])
                    for c in certs.values()
                    if isinstance(c, dict) and c.get("point_error") is not None and math.isfinite(float(c["point_error"]))
                ]
                max_err = max(errs) if errs else None
                tol = float(bank.get("point_tolerance", FORMAL_CONSTANT_POINT_TOLERANCE))
                pg = bool(
                    bank.get("point_gate", False)
                    and tol <= FORMAL_CONSTANT_POINT_TOLERANCE + 1e-12
                    and (max_err is not None and max_err <= FORMAL_CONSTANT_POINT_TOLERANCE)
                )
                per_group_roles.append({
                    "molecule": m,
                    "group": g_id,
                    "role": role,
                    "actual_bank_size": actual_sz,
                    "stopping_look": stop_look,
                    "stopping_look_index": int(bank.get("stopping_look_index", 0)),
                    "recorded_bank_prefixes": rec_prefixes_int,
                    "per_region_samples": int(bank.get("per_region_samples", actual_sz // 2)),
                    "point_gate": pg,
                    "max_point_error": max_err,
                    "point_tolerance": tol,
                    "provenance": "simulated",
                })
                hist[str(stop_look)] = hist.get(str(stop_look), 0) + 1
                if actual_sz not in declared_prefixes or stop_look != actual_sz:
                    config_mismatches.append(
                        f"{m}/g{g_id}/{role}:actual={actual_sz},stop={stop_look},declared={declared_prefixes}"
                    )
                if rec_prefixes_int is not None and rec_prefixes_int != declared_prefixes:
                    config_mismatches.append(
                        f"{m}/g{g_id}/{role}:recorded_prefixes={rec_prefixes_int}!=declared={declared_prefixes}"
                    )

    sizes = [r["actual_bank_size"] for r in per_group_roles]
    return {
        "provenance": "simulated",
        "declared_bank_prefixes": declared_prefixes,
        "official_formal_bank_prefixes": list(FORMAL_BANK_PREFIXES),
        "roles_checked": len(per_group_roles),
        "min_actual_bank_size": min(sizes) if sizes else 0,
        "max_actual_bank_size": max(sizes) if sizes else 0,
        "stopping_look_histogram": hist,
        "all_point_gates_passed": bool(per_group_roles) and all(r["point_gate"] for r in per_group_roles),
        "config_matches_ledger": len(config_mismatches) == 0,
        "config_mismatches": config_mismatches,
        "per_group_roles": per_group_roles,
    }


def export_constant_effect_run_artifacts(
    run_dir: str | Path,
    world: SimulatedMoleculeWorld,
    group_results: list[dict],
    raw_prod_bank_arrays: list[dict[str, np.ndarray]],
    primitive_partition: dict,
    *,
    master_seed: int = 1024,
    calibration_n: int = 256,
    validation_n: int = 512,
    production_n: int = 512,
    n_star_menu: tuple[int, ...] = PRODUCTION_MENU,
    bank_prefixes: tuple[int, ...] = FORMAL_BANK_PREFIXES,
    actual_l1_radius: float = 2.0,
    actual_quota_numerators: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7),
    calibration_contract: dict | None = None,
    layered_raw_bank_certificate: dict | None = None,
    program_failure_certificate: dict | None = None,
) -> dict:
    """Export standard shared-format run_dir + raw .npy production bank chunks + bound primitive JSON (Route B).

    Persists actual effective `l1_radius` and `quota_numerators` into `run.json["config"]["config"]["physical"]`
    (P8-巡检-012; defaults to standard paper contract radius=2.0, quotas=1..7, never silently narrow) and verifies
    every exported group's candidate satisfies the declared actual calibration branch bounds.
    """
    from fractions import Fraction
    from .constant_effect import constant_effect_input_identity

    folder = Path(run_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    mol = world.molecule
    mol_code = int(mol[1:]) if mol.startswith("F") else 901
    rt = float(world.rt)
    eff_l1 = float(actual_l1_radius)
    eff_quotas = sorted({int(k) for k in actual_quota_numerators})
    if not math.isfinite(eff_l1) or not 0.0 <= eff_l1 <= 2.0:
        raise ValueError(f"actual_l1_radius={actual_l1_radius} 非法")
    if not eff_quotas or any(k not in range(1, 8) for k in eff_quotas) or 4 not in eff_quotas:
        raise ValueError(f"actual_quota_numerators={actual_quota_numerators} 须位于 1..7 且包含基线配额 4")
    for g_idx, grp in enumerate(group_results):
        for cname, cdict in (grp.get("candidates") or {}).items():
            alpha_l1 = sum((Fraction.from_float(abs(float(v))) for v in (cdict.get("alpha") or ())), Fraction(0))
            if alpha_l1 > Fraction.from_float(eff_l1):
                raise ValueError(f"g{g_idx}/{cname} 实际 ||alpha||_1={float(alpha_l1)} 超出登记的 actual_l1_radius={eff_l1}")
            if int(cdict.get("k", 4)) not in eff_quotas:
                raise ValueError(f"g{g_idx}/{cname} 实际配额 k={cdict.get('k')} 不在登记的 actual_quota_numerators={eff_quotas}")
    looks = _resolve_bank_prefixes(None, bank_prefixes)
    first_proposals = int(looks[0])
    cert_start = first_proposals // 4
    cert_prefixes = [int(p) // 2 - cert_start for p in looks]
    if any(cp < 2 for cp in cert_prefixes):
        raise ValueError(f"bank_prefixes={list(looks)} 产生的证书对数前缀 {cert_prefixes} 须全部 >= 2")

    identity = world.input_identity()
    run_manifest = {
        "config": {
            "molecule": mol,
            "domain": identity["domain"],
            "flow": identity["flow_artifact"],
            "target_identity": identity["target_identity"],
            "config": {
                "seed": int(master_seed),
                "rt_kcal_mol": rt,
                "limits": {"max_rejection_proposals": None},
                "physical": {
                    "groups": len(group_results),
                    "production_batches": len(group_results[0].get("production", [])) if group_results else 4,
                    "production": int(production_n),
                    "calibration": int(calibration_n),
                    "validation": int(validation_n),
                    "n_star_menu": [int(x) for x in n_star_menu],
                    "bank_prefixes": [int(x) for x in looks],
                    "l1_radius": eff_l1,
                    "quota_numerators": eff_quotas,
                },
            },
        },
    }
    atomic_json(folder / "run.json", json_value(run_manifest))

    exported_groups = []
    for g_idx, (grp, raw_map) in enumerate(zip(group_results, raw_prod_bank_arrays)):
        stages_dir = folder / "stages"
        stages_dir.mkdir(parents=True, exist_ok=True)
        banks_dir = folder / f"g{g_idx}" / "banks"
        role_dir = banks_dir / "production_bank-0"
        cert_dir = role_dir / "certificate"
        cert_dir.mkdir(parents=True, exist_ok=True)

        decision = grp["decision"]
        candidates = grp["candidates"]
        prod_consts = grp["production_constants"]
        look_idx = int(prod_consts.get("stopping_look_index", 0))
        if not 0 <= look_idx < len(looks):
            raise ValueError(f"g{g_idx} 生产常数 stopping_look_index={look_idx} 越界")
        selected_pairs = int(cert_prefixes[look_idx])

        atomic_json(stages_dir / f"g{g_idx}-freeze.json", json_value({
            "frozen_before_validation": True,
            "candidates": candidates,
        }))
        atomic_json(stages_dir / f"g{g_idx}-adoption.json", json_value(decision))
        atomic_json(stages_dir / f"g{g_idx}-production-protocol.json", json_value({
            "scheme": "independent_region_streams_v1",
            "region_channels": [0, 1],
            "paired_methods_share_within_region": True,
            "seed": int(master_seed),
            "group": int(g_idx),
            "molecule_code": int(mol_code),
        }))
        atomic_json(banks_dir / "context.json", json_value({
            "seed": int(master_seed),
            "molecule": int(mol_code),
            "group": int(g_idx),
            "settings": {"looks": [int(x) for x in looks]},
        }))

        deployed_names = sorted({decision["baseline"], decision["multiview"]})
        atomic_json(role_dir / "candidates.json", json_value([
            candidates[name] for name in deployed_names
        ]))

        controls_payload = {"controls": {}}
        look_certs = {}
        for name in deployed_names:
            arr = np.asarray(raw_map[name], dtype=float)
            if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < selected_pairs:
                raise ValueError(f"g{g_idx}/{name} 原始生产 bank 数组形状 {arr.shape} 不满足 ({selected_pairs}, 2)")
            chunk = arr[:selected_pairs].copy()
            npy_path = cert_dir / f"{name}-{cert_start}-{cert_start + selected_pairs}.npy"
            np.save(npy_path, chunk)
            # Recompute exact estimates from saved raw .npy chunk so certificate & chunk agree within arithmetic_error
            est0 = float(math.fsum(chunk[:, 0].tolist()) / selected_pairs)
            est1 = float(math.fsum(chunk[:, 1].tolist()) / selected_pairs)
            orig_cert = dict((prod_consts.get("certificates") or {}).get(name) or {})
            base_m = np.asarray(world.base_masses, dtype=float)
            l1 = float(np.sum(np.abs(candidates[name]["alpha"])))
            struct_sup = orig_cert.get("structural_support") or [
                [float(min(base_m[0] * math.exp(-l1), float(np.min(chunk[:, 0])))),
                 float(min(base_m[1] * math.exp(-l1), float(np.min(chunk[:, 1]))))],
                [float(max(base_m[0] * math.exp(l1), float(np.max(chunk[:, 0])))),
                 float(max(base_m[1] * math.exp(l1), float(np.max(chunk[:, 1]))))],
            ]
            # Ensure structural_support encloses all chunk rows strictly
            struct_sup = [
                [min(float(struct_sup[0][0]), float(np.min(chunk[:, 0]))),
                 min(float(struct_sup[0][1]), float(np.min(chunk[:, 1])))],
                [max(float(struct_sup[1][0]), float(np.max(chunk[:, 0]))),
                 max(float(struct_sup[1][1]), float(np.max(chunk[:, 1])))],
            ]
            ivs = orig_cert.get("intervals") or [
                {"low": max(1e-300, struct_sup[0][0]), "high": struct_sup[1][0], "status": "ok"},
                {"low": max(1e-300, struct_sup[0][1]), "high": struct_sup[1][1], "status": "ok"},
            ]
            look_certs[name] = {
                **orig_cert,
                "estimates": [est0, est1],
                "intervals": ivs,
                "status": "ok",
                "structural_support": struct_sup,
            }
            controls_payload["controls"][name] = {"floor_error": [0.0, 0.0]}

        atomic_json(role_dir / "controls.json", json_value(controls_payload))
        looks_list = []
        for idx_l, prop_l in enumerate(looks):
            rec_l = {
                "proposals": int(prop_l),
                "certificate_pairs": int(cert_prefixes[idx_l]),
                "certificates": look_certs,
            }
            looks_list.append(rec_l)
            if idx_l == look_idx:
                atomic_json(role_dir / f"look-{idx_l}.json", json_value(rec_l))
        stage_prod_consts = {
            "method_stops": {"ss": look_idx, "mv": look_idx},
            "looks": looks_list,
            "certificates": look_certs,
            "point_gate": bool(prod_consts.get("point_gate", True)),
            "bank_size": int(looks[look_idx]),
            "stopping_look": int(looks[look_idx]),
            "bank_prefixes": [int(x) for x in looks],
        }
        atomic_json(stages_dir / f"g{g_idx}-production-constants.json", json_value(stage_prod_consts))
        exported_groups.append({
            "group": g_idx,
            "candidates": candidates,
            "decision": decision,
            "production_constants": stage_prod_consts,
        })

    prim_payload = {
        "partition": primitive_partition,
        "input_identity": constant_effect_input_identity(folder),
        "program_failure_certificate": program_failure_certificate,
    }
    if calibration_contract is not None:
        prim_payload["calibration_contract"] = calibration_contract
    if layered_raw_bank_certificate is not None:
        prim_payload["layered_raw_bank_certificate"] = layered_raw_bank_certificate
    prim_path = folder / "primitive-partition.json"
    atomic_json(prim_path, json_value(prim_payload))
    return {
        "run_dir": str(folder),
        "primitive_path": str(prim_path),
        "molecular_result": {
            "groups": exported_groups,
            "reference": {"input_identity": identity},
        },
        "config": {
            **run_manifest["config"]["config"],
            "project_root": str(folder.parent),
        },
    }


def run_simulated_panel(
    worlds: dict[str, SimulatedMoleculeWorld],
    *,
    master_seed: int = 1024,
    groups: int = 5,
    batches: int = 4,
    calibration_n: int = 256,
    validation_n: int = 512,
    production_n: int = 512,
    dictionary_points: int = 4096,
    opt_bank_points: int = 1024,
    constant_bank_size: int | None = None,
    bank_prefixes: tuple[int, ...] | list[int] | None = None,
    constant_point_tolerance: float = FORMAL_CONSTANT_POINT_TOLERANCE,
    search_grid: SearchGrid | None = None,
    prefixes: tuple[int, ...] = (512, 1024, 1536, 2048),
    pilot_n: int = 256,
    cheap_n: int = 2**18,
    use_paired_residual_cert: bool = True,
    compute_conditional_auxiliary: bool = False,
    run_ablations: bool = False,
    certificates: dict | None = None,
) -> dict:
    """Run full 4-molecule primitive physical simulation + strictly lazy 4-look stopping controller."""
    molecules = tuple(worlds.keys())
    rt = float(next(iter(worlds.values())).rt)
    effective_bank_prefixes = _resolve_bank_prefixes(constant_bank_size, bank_prefixes)
    eff_grid = SearchGrid() if search_grid is None else search_grid
    config = {
        "mode": "paper",
        "rt_kcal_mol": rt,
        "molecules": [{"id": m, "label": molecule_label(m)} for m in molecules],
        "physical": {
            "groups": groups,
            "production_batches": batches,
            "production": production_n,
            "calibration": calibration_n,
            "validation": validation_n,
            "n_star_menu": list(PRODUCTION_MENU),
            "bank_prefixes": [int(x) for x in effective_bank_prefixes],
            "l1_radius": 2.0,
            "quota_numerators": sorted({4, *(int(k) for k in eff_grid.quota_numerators)}),
            "reference_hf": prefixes[0],
            "reference_hf_prefixes": list(prefixes),
            "reference_pilot": pilot_n,
            "reference_cheap": cheap_n,
        },
    }

    # Freeze strictly prior S81 cost certificate and structural halfwidth bounds BEFORE running!
    prior_cost_contract = (
        freeze_prior_cost_certificate(
            worlds, molecules,
            calibration_n=calibration_n, validation_n=validation_n,
            n_star_menu=PRODUCTION_MENU, batches=batches,
        )
        if molecules == PAPER_MOLECULES
        else None
    )
    prior_hw_bounds = {m: prior_halfwidth_structural_upper(worlds[m]) for m in molecules}

    base_results = {}
    lazy_sessions: dict[str, LazyMoleculeReferenceSession] = {}
    for m in molecules:
        w = worlds[m]
        grp_list = []
        all_costs = []
        for g in range(groups):
            res_g = run_simulated_group(
                w, g,
                master_seed=master_seed,
                production_batches=batches,
                calibration_n=calibration_n,
                validation_n=validation_n,
                production_n=production_n,
                dictionary_points=dictionary_points,
                opt_bank_points=opt_bank_points,
                bank_prefixes=effective_bank_prefixes,
                constant_point_tolerance=constant_point_tolerance,
                search_grid=search_grid,
                run_ablations=run_ablations,
            )
            all_costs.extend(res_g["deployment_costs"])
            grp_list.append(res_g)
        # Instantiate LAZY reference session (0 main-reference HF calls executed here!)
        lazy_sessions[m] = LazyMoleculeReferenceSession(
            w, grp_list,
            master_seed=master_seed,
            prefixes=prefixes,
            pilot_n=pilot_n,
            cheap_n=cheap_n,
            use_paired_residual_cert=use_paired_residual_cert,
            compute_conditional_auxiliary=compute_conditional_auxiliary,
            production_n=production_n,
            groups_count=groups,
        )
        base_results[m] = {
            "molecule": m,
            "molecule_label": molecule_label(m),
            "groups": grp_list,
            "deployment_costs": {"deployments": all_costs},
            "reference": {},
        }

    constant_bank_ledger = build_constant_bank_ledger(base_results, config)

    # Collect realized records (independent of reference looks) & evaluate strictly prior halfwidth bounds
    _, records, group_index, _, _, failures = _collect(base_results, config)
    hw_gates = {}
    by_key = {(r["molecule"], r["group"], r["batch"], r["method"]): r for r in records}
    for m in molecules:
        hw_gates[m] = {}
        struct_max = prior_hw_bounds[m]
        for method in METHODS:
            hws = [[by_key[(m, g, b, method)].get("halfwidth") for b in range(batches)] for g in range(groups)]
            if any(v is None or not math.isfinite(float(v)) for row in hws for v in row):
                hw_gates[m][method] = {"status": "undecided", "reason": "missing_or_infinite_halfwidth"}
            else:
                g_means = np.mean(np.asarray(hws, dtype=float), axis=1)
                # Strictly prior struct_max: out-of-range observations yield status='incompatible', never inflated!
                hw_gates[m][method] = halfwidth_gate(g_means, struct_max)

    cost_gate_raw = None
    cost_cert_dict = None
    if not failures and prior_cost_contract is not None and groups == 5 and batches == 4:
        cert = prior_cost_contract["certificate"]
        cost_gate_raw = evaluate_cost_gate_with_prior_certificate(
            base_results, prior_cost_contract, molecules, groups=groups, batches=batches, precision_confirmed=True
        )
        cost_cert_dict = {
            "baseline_lower_hours": cert.baseline_lower_hours,
            "baseline_upper_hours": list(cert.baseline_upper_hours),
            "positive_difference_second_moment_hours2": list(cert.positive_difference_second_moment_hours2),
            "basis": cert.basis,
            "coverage_error": cert.coverage_error,
            "frozen_prior_to_test": True,
        }

    # Execute the target-blind frozen adaptive stopping controller with LAZY HF evaluation!
    stopping = run_adaptive_reference_stopping(
        base_results,
        records,
        group_index,
        config,
        reference_loader=lambda m, n_hf: lazy_sessions[m].evaluate_look(int(n_hf)),
        halfwidth_gates=hw_gates,
        cost_gate=cost_gate_raw,
    )
    panel_eval = evaluate_panel(stopping["final_results"], config, certificates=certificates)

    lazy_hf_audit = {
        m: {
            "main_hf_queries_evaluated": lazy_sessions[m].main_hf_queries_evaluated,
            "pilot_hf_queries_evaluated": lazy_sessions[m].pilot_n,
            "hf_call_ledger": lazy_sessions[m].hf_call_ledger,
        }
        for m in molecules
    }

    return json_value({
        "config": config,
        "stopping": stopping,
        "panel_evaluation": panel_eval,
        "cost_certificate": cost_cert_dict,
        "prior_halfwidth_structural_bounds": prior_hw_bounds,
        "lazy_hf_usage_audit": lazy_hf_audit,
        "constant_bank_ledger": constant_bank_ledger,
        "provenance": "simulated",
    })


def verify_primary_mock_acceptance(
    stopping_result: dict,
    *,
    panel_evaluation: dict | None = None,
    point_summary: dict | None = None,
    groups_fallback_count: int | None = None,
    n_star_by_molecule_method: dict | None = None,
    lazy_hf_usage_audit: dict | None = None,
    bank_prefixes_ledger_audit: dict | None = None,
    pilot_admission_audit: dict | None = None,
    smoke_grid_used: bool = False,
    require_formal_spec_binding: bool = False,
) -> dict:
    """SEPARATED fail-closed acceptance assertion layer (Paper 8 §6, P8-巡检-002, 004, 005, 006, 007, 009).

    - NEVER called by or passed into the stopping controller! Strictly post-hoc output verification.
    - FAIL-CLOSED: ANY missing required field yields primary_passed=False and is recorded in
      missing_required_fields (never skipped before all(checks.values())).
    - Formal panel_evaluation MUST be status=='pass' AND precision_confirmed==True; otherwise
      promotion is STRICTLY BLOCKED even if the stopping reference projection or simulated-only
      side diagnostics resolved favorably.
    - Separates `selected_formal_pass` from `promotion_eligible` / `promotion_allowed`: any reduced
      constant bank (e.g. 8196 vs frozen [2^18..2^22]), config-vs-ledger bank mismatch, reduced smoke
      grid, or incomplete pilot (<300 rows or missing verified blind check) unconditionally forces
      `promotion_eligible=False, primary_passed=False, promotion_allowed=False`.
    - Enforces exact molecule-ID mapping F1=512, F2=512, F3=1536, F4=2048 (permuted multiset
      matches FAIL primary acceptance and are flagged sensitivity_permuted_only).
    """
    expected_map = {"F1": 512, "F2": 512, "F3": 1536, "F4": 2048}
    actual_map = {str(k): int(v) for k, v in (stopping_result.get("final_n_hf") or {}).items()}
    exact_id_match = (actual_map == expected_map)
    multiset_match = (sorted(actual_map.values()) == sorted(expected_map.values()))
    sensitivity_permuted_only = bool((not exact_id_match) and multiset_match)

    # Verify DEG (F4) really had an undecided intermediate state at 1536 and resolved at 2048
    trace = stopping_result.get("trace") or []
    deg_1536_undecided_step = None
    deg_2048_decided_step = None
    for row in trace:
        n_map = row.get("n_hf") or {}
        dec = row.get("decision") or {}
        if int(n_map.get("F4", 0)) == 1536 and row.get("reference_claims_status") == "undecided":
            if dec.get("action") == "extend" and dec.get("selected_molecule") == "F4" and int(dec.get("next_n", 0)) == 2048:
                deg_1536_undecided_step = row
        if int(n_map.get("F4", 0)) == 2048 and row.get("reference_claims_status") == "pass" and dec.get("action") == "stop":
            deg_2048_decided_step = row
    deg_transition_verified = (deg_1536_undecided_step is not None and deg_2048_decided_step is not None)

    missing_required: list[str] = []
    if not isinstance(panel_evaluation, dict):
        missing_required.append("panel_evaluation")
    realized_formal_block = (
        panel_evaluation.get("realized_panel_formal_gates")
        if isinstance(panel_evaluation, dict)
        else None
    )
    if not isinstance(realized_formal_block, dict):
        missing_required.append("realized_panel_formal_gates")
    if point_summary is None and isinstance(panel_evaluation, dict):
        point_summary = panel_evaluation.get("point_summary")
    if point_summary is None:
        missing_required.append("point_summary")
    if groups_fallback_count is None:
        missing_required.append("groups_fallback_count")
    if n_star_by_molecule_method is None:
        missing_required.append("n_star_by_molecule_method")

    lazy_audit_complete = (
        isinstance(lazy_hf_usage_audit, dict)
        and all(
            m in lazy_hf_usage_audit
            and isinstance(lazy_hf_usage_audit[m], dict)
            and lazy_hf_usage_audit[m].get("main_hf_queries_evaluated") is not None
            for m in PAPER_MOLECULES
        )
    )
    if not lazy_audit_complete:
        missing_required.append("lazy_hf_usage_audit")

    proj = stopping_result.get("final_projection") or {}
    claims = proj.get("claims") or {}
    rv_ci = (claims.get("risk_ratio") or {}).get("ratio_interval")
    rmse_ci = (claims.get("mse512_ratio") or {}).get("ratio_interval")

    # Formal Layer B cost gate strictly from panel_evaluation (NEVER overridden by Layer A proj!)
    gates_cost = (
        (panel_evaluation.get("gates") or {}).get("equal_precision_cost")
        if isinstance(panel_evaluation, dict)
        else None
    )
    realized_cost = (
        realized_formal_block.get("equal_precision_cost")
        if isinstance(realized_formal_block, dict)
        else None
    )
    formal_cost_gates_present = isinstance(gates_cost, dict) and isinstance(realized_cost, dict)
    if not formal_cost_gates_present:
        missing_required.append("formal_cost_gate")
        cost_upper = None
        cost_gate_pass = False
    else:
        g_up = gates_cost.get("upper_ratio")
        r_up = realized_cost.get("upper_ratio")
        if g_up is None or r_up is None or not (math.isfinite(float(g_up)) and math.isfinite(float(r_up))):
            cost_upper = None
            cost_gate_pass = False
        else:
            # Conservative maximum across both formal Layer B cost gates
            cost_upper = max(float(g_up), float(r_up))
            cost_gate_pass = bool(
                gates_cost.get("status") == "pass"
                and realized_cost.get("status") == "pass"
                and cost_upper < 1.0
            )

    rv_pt = (claims.get("risk_ratio") or {}).get("ratio_point")
    rmse_pt = (claims.get("mse512_ratio") or {}).get("ratio_point")
    rcost_pt = ((point_summary or {}).get("ratios") or {}).get("equal_precision_cost")

    for field_name, val in (
        ("risk_ratio_point", rv_pt),
        ("mse512_ratio_point", rmse_pt),
        ("equal_precision_cost_point", rcost_pt),
        ("risk_ratio_interval", rv_ci),
        ("mse512_ratio_interval", rmse_ci),
        ("cost_upper_ratio", cost_upper),
    ):
        if val is None:
            missing_required.append(field_name)

    formal_panel_pass = bool(
        isinstance(panel_evaluation, dict)
        and panel_evaluation.get("status") == "pass"
        and panel_evaluation.get("precision_confirmed") is True
        and isinstance(realized_formal_block, dict)
        and realized_formal_block.get("status") == "pass"
        and realized_formal_block.get("precision_confirmed") is True
    )

    # Validate n_star_by_molecule_method covers all 4 molecules x 2 methods with >=2 distinct levels each
    nstar_complete_and_diverse = False
    if isinstance(n_star_by_molecule_method, dict):
        if all(
            m in n_star_by_molecule_method
            and isinstance(n_star_by_molecule_method[m], dict)
            and all(
                meth in n_star_by_molecule_method[m]
                and len(n_star_by_molecule_method[m][meth]) == 5
                and len(set(n_star_by_molecule_method[m][meth])) >= 2
                for meth in METHODS
            )
            for m in PAPER_MOLECULES
        ):
            nstar_complete_and_diverse = True

    cost_tightest = False
    if cost_upper is not None and rv_ci is not None and rmse_ci is not None:
        margin_cost = (1.0 - float(cost_upper)) / 1.0
        margin_rv = (0.8 - float(rv_ci[1])) / 0.8
        margin_rmse = (1.0 - float(rmse_ci[1])) / 1.0
        cost_tightest = bool(margin_cost < margin_rv and margin_cost < margin_rmse)

    if lazy_audit_complete:
        lazy_map = {str(m): int(lazy_hf_usage_audit[m]["main_hf_queries_evaluated"]) for m in PAPER_MOLECULES}
        lazy_matches = (lazy_map == actual_map)
    else:
        lazy_matches = False

    checks = {
        "formal_panel_evaluation_pass": formal_panel_pass,
        "exact_molecule_id_budget_gradient": exact_id_match,
        "deg_1536_undecided_to_2048_decided": deg_transition_verified,
        "all_reference_claims_resolved_favorable": all((claims.get(c) or {}).get("status") == "pass" for c in REFERENCE_CLAIMS),
        "precision_confirmed_on_C_ref": bool(proj.get("precision_confirmed_on_C_ref")),
        "risk_ratio_point_in_0p55_0p65": bool(rv_pt is not None and 0.55 <= float(rv_pt) <= 0.65),
        "mse512_ratio_point_in_0p60_0p70": bool(rmse_pt is not None and 0.60 <= float(rmse_pt) <= 0.70),
        "cost_ratio_point_in_0p88_0p95": bool(rcost_pt is not None and 0.88 <= float(rcost_pt) <= 0.95),
        "risk_ratio_upper_lt_0p8": bool(rv_ci is not None and float(rv_ci[1]) < FROZEN_THRESHOLDS["risk_ratio"]),
        "mse512_ratio_upper_lt_1p0": bool(rmse_ci is not None and float(rmse_ci[1]) < FROZEN_THRESHOLDS["mse512_ratio"]),
        "cost_gate_pass": cost_gate_pass,
        "cost_upper_in_0p94_0p98": bool(cost_upper is not None and 0.94 <= float(cost_upper) <= 0.98),
        "cost_tightest_relative_margin": cost_tightest,
        "fallbacks_in_2_to_3": bool(groups_fallback_count is not None and 2 <= int(groups_fallback_count) <= 3),
        "at_least_two_nstar_levels_per_mol_method": nstar_complete_and_diverse,
        "lazy_main_hf_matches_stopped_n": lazy_matches,
    }

    core_missing = list(missing_required)
    selected_formal_pass = (len(core_missing) == 0) and all(checks.values())

    # P8-巡检-009 fail-closed spec-binding & pilot-admission enforcement
    spec_checks: dict[str, bool] = {}
    if require_formal_spec_binding and not isinstance(bank_prefixes_ledger_audit, dict):
        missing_required.append("bank_prefixes_ledger_audit")
        spec_checks["formal_constant_bank_bound"] = False
    elif isinstance(bank_prefixes_ledger_audit, dict):
        declared = [int(x) for x in (bank_prefixes_ledger_audit.get("declared_bank_prefixes") or [])]
        roles_checked = int(bank_prefixes_ledger_audit.get("roles_checked", 0))
        min_actual = int(bank_prefixes_ledger_audit.get("min_actual_bank_size", 0))
        cfg_ok = bool(bank_prefixes_ledger_audit.get("config_matches_ledger", False))
        all_pg = bool(bank_prefixes_ledger_audit.get("all_point_gates_passed", False))
        per_roles = bank_prefixes_ledger_audit.get("per_group_roles") or []
        all_in_formal = bool(per_roles) and all(
            int(r.get("actual_bank_size", 0)) in FORMAL_BANK_PREFIXES
            and int(r.get("stopping_look", -1)) == int(r.get("actual_bank_size", 0))
            for r in per_roles
        )
        spec_checks["formal_constant_bank_bound"] = bool(
            declared == list(FORMAL_BANK_PREFIXES)
            and roles_checked == 60
            and min_actual >= FORMAL_BANK_PREFIXES[0]
            and cfg_ok
            and all_pg
            and all_in_formal
        )

    if require_formal_spec_binding and not isinstance(pilot_admission_audit, dict):
        missing_required.append("pilot_admission_audit")
        spec_checks["full_300_verified_pilot_bound"] = False
    elif isinstance(pilot_admission_audit, dict):
        pilot_rows = int(pilot_admission_audit.get("pilot_rows", pilot_admission_audit.get("rows", 0)))
        is_full_300 = bool(pilot_admission_audit.get("is_full_300_pilot", pilot_rows == 300))
        blind_ok = bool(
            pilot_admission_audit.get("blind_check_passed", pilot_admission_audit.get("blind_check_verified", False))
        )
        smoke_flag = bool(pilot_admission_audit.get("smoke_grid_used", False))
        spec_checks["full_300_verified_pilot_bound"] = bool(
            pilot_rows == 300 and is_full_300 and blind_ok and (not smoke_flag)
        )

    if smoke_grid_used:
        spec_checks["no_smoke_grid_reduction"] = False
    elif require_formal_spec_binding or bank_prefixes_ledger_audit is not None or pilot_admission_audit is not None:
        spec_checks["no_smoke_grid_reduction"] = True

    all_checks = {**checks, **spec_checks}
    spec_binding_passed = all(spec_checks.values()) if spec_checks else True
    promotion_eligible = bool(selected_formal_pass and spec_binding_passed and len(missing_required) == 0)
    primary_passed = promotion_eligible
    promotion_blocked_reasons = [k for k, ok in all_checks.items() if not ok]
    return json_value({
        "primary_passed": primary_passed,
        "selected_formal_pass": selected_formal_pass,
        "promotion_eligible": promotion_eligible,
        "promotion_allowed": promotion_eligible,
        "spec_binding_passed": spec_binding_passed,
        "classification": (
            "primary_pass" if primary_passed
            else ("sensitivity_permuted_only" if sensitivity_permuted_only else "primary_fail")
        ),
        "missing_required_fields": missing_required,
        "promotion_blocked_reasons": promotion_blocked_reasons,
        "exact_molecule_id_mapping_expected": expected_map,
        "exact_molecule_id_mapping_actual": actual_map,
        "sensitivity_permuted_only": sensitivity_permuted_only,
        "deg_1536_undecided_step": deg_1536_undecided_step,
        "deg_2048_decided_step": deg_2048_decided_step,
        "checks": all_checks,
    })
