from dataclasses import dataclass, field
import heapq
import math
import time
import numpy as np
import mpmath as mp

from .statistics import Interval, bounded_mean_interval, _IV_LOCK, _iv_float


@dataclass
class WeightRangeCertificate:
    log_v_bounds: np.ndarray
    certificate_id: str
    provenance: str

    def __post_init__(self):
        self.log_v_bounds = np.asarray(self.log_v_bounds, dtype=float)
        if self.log_v_bounds.shape != (2, 2) or not np.isfinite(self.log_v_bounds).all() or np.any(self.log_v_bounds[:, 0] > self.log_v_bounds[:, 1]):
            raise ValueError("范围证书须给每区 log(f_H/q_pre) 的确定全域界")
        if not self.certificate_id or not self.provenance:
            raise ValueError("范围证书必须记录来源，不能由当前样本极差构造")


def _iv(interval):
    return mp.iv.mpf([interval.low, interval.high])


@dataclass
class ValidationSet:
    raw_I: tuple
    raw_K: dict
    base_masses: tuple
    candidate_masses: dict
    quotas: dict
    log_scale: float = 0.0
    certificate_id: str = ""
    status: str = "ok"
    timings: dict = field(default_factory=dict)
    paired_G_upper: dict = field(default_factory=dict)
    paired_factor: float = 0.95

    def _risk(self, name):
        I = [_iv(self.base_masses[R])*_iv(self.raw_I[R]) for R in (0, 1)]
        K = [_iv(self.base_masses[R])*_iv(self.candidate_masses[name][R])*_iv(self.raw_K[name][R]) for R in (0, 1)]
        lam = mp.iv.mpf(float(self.quotas[name]))
        return (I[1]**2*(K[0]-I[0]**2)/lam+I[0]**2*(K[1]-I[1]**2)/(1-lam))/(I[0]+I[1])**4

    def risk_interval(self, name):
        with _IV_LOCK:
            old = mp.iv.prec
            try:
                mp.iv.prec = 128
                result = self._risk(name)
                return Interval(_iv_float(result, False), _iv_float(result, True))
            finally:
                mp.iv.prec = old

    def difference_interval(self, name, comparator, factor=0.95, *, max_boxes=4096):

        with _IV_LOCK:
            old = mp.iv.prec
            try:
                mp.iv.prec = 128
                if name == comparator:
                    result = (1-mp.iv.mpf(float(factor)))*self._risk(name)
                    return Interval(_iv_float(result, False), _iv_float(result, True))


                bounds = tuple((z.low, z.high) for z in (*self.base_masses, *self.raw_I))
                if min(x[0] for x in bounds) <= 0:
                    return Interval(-np.inf, np.inf, "nonpositive_joint_denominator")
                lam_a, lam_b = self.quotas[name], self.quotas[comparator]
                la_iv, lb_iv, factor_iv = (mp.iv.mpf(float(z)) for z in (lam_a, lam_b, factor))
                coefficient = 1/la_iv+1/(1-la_iv)-factor_iv*(1/lb_iv+1/(1-lb_iv))

                def evaluate(box):
                    x, y, u, v = [mp.iv.mpf(pair) for pair in box]
                    base = (x, y)
                    G = []
                    for R in (0, 1):
                        Aa = base[R] if name == "base" else mp.iv.mpf(float(self.candidate_masses[name][R].high))
                        Ab = base[R] if comparator == "base" else mp.iv.mpf(float(self.candidate_masses[comparator][R].low))
                        qa, qb = (lam_a, lam_b) if R == 0 else (1-lam_a, 1-lam_b)
                        unpaired_g = (Aa*mp.iv.mpf(float(self.raw_K[name][R].high))/qa-
                                      mp.iv.mpf(float(factor))*Ab*mp.iv.mpf(float(self.raw_K[comparator][R].low))/qb)
                        if factor == self.paired_factor and (name, comparator) in self.paired_G_upper:
                            pg = self.paired_G_upper[(name, comparator)][R]
                            if math.isfinite(pg):
                                pg_iv = mp.iv.mpf(float(pg))
                                if pg_iv.b < unpaired_g.b:
                                    unpaired_g = mp.iv.mpf([min(unpaired_g.a, pg_iv.a), pg_iv.b])
                        G.append(unpaired_g)
                    return (y*y*v*v*x*G[0]+x*x*u*u*y*G[1]-coefficient*x*x*y*y*u*u*v*v)/(x*u+y*v)**4

                initial = evaluate(bounds)
                initial_low, initial_high = _iv_float(initial, False), _iv_float(initial, True)
                if initial_high < 0 or all(lo == hi for lo, hi in bounds):
                    return Interval(initial_low, initial_high)
                heap, serial = [(-initial_high, 0, bounds)], 0
                best_lower = -np.inf
                scales = np.asarray([max(hi-lo, np.finfo(float).tiny) for lo, hi in bounds])
                for _ in range(max_boxes):
                    upper, _, box = heapq.heappop(heap)
                    upper = -upper
                    midpoint = tuple(((lo+hi)/2, (lo+hi)/2) for lo, hi in box)
                    witness = evaluate(midpoint)
                    best_lower = max(best_lower, _iv_float(witness, False))
                    global_upper = max(upper, -heap[0][0] if heap else -np.inf)
                    if global_upper < 0 or best_lower >= 0:
                        return Interval(min(initial_low, best_lower), global_upper)
                    widths = np.asarray([hi-lo for lo, hi in box])/scales
                    axis = int(np.argmax(widths))
                    lo, hi = box[axis]
                    mid = (lo+hi)/2
                    if mid == lo or mid == hi:
                        return Interval(initial_low, global_upper, "numerically_unresolved_joint_image")
                    for interval in ((lo, mid), (mid, hi)):
                        child = list(box); child[axis] = interval; child = tuple(child)
                        value = evaluate(child)
                        serial += 1
                        heapq.heappush(heap, (-_iv_float(value, True), serial, child))
                return Interval(initial_low, -heap[0][0], "joint_image_budget_exhausted")
            finally:
                mp.iv.prec = old


def build_validation_set(data, dictionary, candidates, mass_intervals, *, range_certificate, delta=1/360, scope_groups=20):
    started = time.perf_counter()
    data.validate()
    if data.role != "validation":
        raise ValueError("独立采用只接受 validation 查询")
    if not {"base", "ss", "delta"}.issubset(candidates):
        raise ValueError("嵌套采用必须有三个已冻结候选")
    if range_certificate is None:
        elapsed = time.perf_counter()-started
        return ValidationSet((), {}, (), {}, {}, status="missing_range_certificate",
                             timings={"common": elapsed, "raw_I": 0.0, "per_candidate": {}, "elapsed": elapsed})
    ranges = range_certificate.log_v_bounds
    shift = float(np.max(ranges[:, 1]))
    log_v = data.log_f-data.log_pre
    delta_component = delta/(scope_groups*14)
    raw_I, raw_K = [], {name: [] for name in ("base", "ss", "delta")}
    raw_i_seconds, per_candidate = 0.0, {name: 0.0 for name in raw_K}
    paired_G_upper = {pair: [math.inf, math.inf] for pair in (("ss", "base"), ("delta", "base"), ("delta", "ss"))}
    blocks = dictionary.blocks(data.y, data.source_u, data.log_pre, data.log_jac, data.region)
    feature_cache = {}
    for name in raw_K:
        before = time.perf_counter()
        c = candidates[name]
        feature_cache[name] = np.zeros((len(data.y), 0)) if name == "base" else dictionary.assemble(
            blocks, c.source, c.beta_index, c.bandwidth_index, c.variant)
        per_candidate[name] += time.perf_counter()-before
    r_cache = {name: float(np.sum(np.abs(candidates[name].alpha))) for name in raw_K}
    for R in (0, 1):
        rows = data.region == R
        actual = log_v[rows]
        if np.any(actual < ranges[R, 0]-1e-12) or np.any(actual > ranges[R, 1]+1e-12):
            raise ValueError("DFT 验证值违反独立全域范围证书")
        values = np.exp(actual-shift)
        low, high = np.exp(ranges[R]-shift)
        if np.any(values == 0) or low == 0:
            raise FloatingPointError("验证原始均值在double范围下溢；不能置零或裁剪")
        before = time.perf_counter()
        raw_I.append(bounded_mean_interval(values, float(np.nextafter(low, 0)), float(np.nextafter(high, np.inf)), delta_component))
        raw_i_seconds += time.perf_counter()-before
        second_cache = {}
        for name in ("base", "ss", "delta"):
            before = time.perf_counter()
            candidate = candidates[name]
            phi = feature_cache[name]
            r = r_cache[name]
            exponent = phi[rows] @ candidate.alpha
            second = np.exp(2*(actual-shift)+exponent)
            bounds = np.exp([2*(ranges[R, 0]-shift)-r, 2*(ranges[R, 1]-shift)+r])
            if np.any(second == 0) or not np.isfinite(second).all() or bounds[0] == 0:
                raise FloatingPointError("验证二阶矩不可表示")
            second_cache[name] = second
            raw_K[name].append(bounded_mean_interval(second, float(np.nextafter(bounds[0], 0)), float(np.nextafter(bounds[1], np.inf)), delta_component))
            per_candidate[name] += time.perf_counter()-before
        for a, b in (("ss", "base"), ("delta", "base"), ("delta", "ss")):
            before = time.perf_counter()
            cand_a, cand_b = candidates[a], candidates[b]
            ma_hi_raw = float(mass_intervals[a][R].high)
            mb_lo_raw = float(mass_intervals[b][R].low)
            if not (math.isfinite(ma_hi_raw) and math.isfinite(mb_lo_raw) and ma_hi_raw > 0 and mb_lo_raw > 0):
                per_candidate[a] += time.perf_counter()-before
                continue
            r_a, r_b = r_cache[a], r_cache[b]
            if b == "base":
                r_diff = r_a
            elif (
                cand_b.variant == "ss"
                and cand_a.variant in ("ss", "delta", "same_family", "cross_family", "energy", "stacking")
                and cand_a.source == cand_b.source
                and cand_a.beta_index == cand_b.beta_index
                and cand_a.bandwidth_index == cand_b.bandwidth_index
                and len(cand_a.alpha) >= len(cand_b.alpha)
            ):
                p_b = len(cand_b.alpha)
                r_diff = float(np.sum(np.abs(cand_a.alpha[:p_b] - cand_b.alpha)) + np.sum(np.abs(cand_a.alpha[p_b:])))
            else:
                r_diff = r_a + r_b
            with _IV_LOCK:
                old = mp.iv.prec
                try:
                    mp.iv.prec = 128
                    qa_iv = mp.iv.mpf(cand_a.k if R == 0 else 8 - cand_a.k) / 8
                    qb_iv = mp.iv.mpf(cand_b.k if R == 0 else 8 - cand_b.k) / 8
                    ca_iv = mp.iv.mpf(ma_hi_raw) / qa_iv
                    cb_iv = mp.iv.mpf(0.95) * mp.iv.mpf(mb_lo_raw) / qb_iv
                    ca_hi = _iv_float(ca_iv, True)
                    cb_lo = _iv_float(cb_iv, False)
                    ra_iv, rb_iv, rd_iv = mp.iv.mpf(r_a), mp.iv.mpf(r_b), mp.iv.mpf(r_diff)
                    c_hi_1 = ca_iv * mp.iv.exp(ra_iv) - cb_iv * mp.iv.exp(-rb_iv)
                    c_lo_1 = ca_iv * mp.iv.exp(-ra_iv) - cb_iv * mp.iv.exp(rb_iv)
                    eb_iv = mp.iv.mpf([_iv_float(mp.iv.exp(-rb_iv), False), _iv_float(mp.iv.exp(rb_iv), True)])
                    c_hi_2 = eb_iv * (ca_iv * mp.iv.exp(rd_iv) - cb_iv)
                    c_lo_2 = eb_iv * (ca_iv * mp.iv.exp(-rd_iv) - cb_iv)
                    coeff_hi = min(_iv_float(c_hi_1, True), _iv_float(c_hi_2, True))
                    coeff_lo = max(_iv_float(c_lo_1, False), _iv_float(c_lo_2, False))
                    e_lo_iv = mp.iv.exp(2 * (mp.iv.mpf(float(ranges[R, 0])) - mp.iv.mpf(shift)))
                    e_hi_iv = mp.iv.exp(2 * (mp.iv.mpf(float(ranges[R, 1])) - mp.iv.mpf(shift)))
                    e_iv = mp.iv.mpf([_iv_float(e_lo_iv, False), _iv_float(e_hi_iv, True)])
                    d_hi_bound = float(np.nextafter(np.nextafter(_iv_float(e_iv * mp.iv.mpf(coeff_hi), True), math.inf), math.inf))
                    d_lo_bound = float(np.nextafter(np.nextafter(_iv_float(e_iv * mp.iv.mpf(coeff_lo), False), -math.inf), -math.inf))
                finally:
                    mp.iv.prec = old
            d_obs = np.nextafter(ca_hi * second_cache[a] - cb_lo * second_cache[b], math.inf)
            if np.isfinite(d_obs).all() and math.isfinite(d_lo_bound) and math.isfinite(d_hi_bound) and d_lo_bound <= d_hi_bound:
                ci_d = bounded_mean_interval(d_obs, d_lo_bound, d_hi_bound, 2.0 * delta_component)
                if ci_d.status == "ok" and math.isfinite(ci_d.high):
                    paired_G_upper[(a, b)][R] = float(ci_d.high)
            per_candidate[a] += time.perf_counter()-before
    elapsed = time.perf_counter()-started
    timings = {"common": max(0.0, elapsed-raw_i_seconds-sum(per_candidate.values())), "raw_I": raw_i_seconds,
               "per_candidate": per_candidate, "elapsed": elapsed}
    return ValidationSet(tuple(raw_I), {k: tuple(v) for k, v in raw_K.items()}, tuple(mass_intervals["base"]),
                         {name: tuple(mass_intervals[name]) for name in ("base", "ss", "delta")},
                         {name: candidates[name].k/8 for name in ("base", "ss", "delta")}, shift,
                         range_certificate.certificate_id, timings=timings,
                         paired_G_upper={pair: tuple(vals) for pair, vals in paired_G_upper.items()},
                         paired_factor=0.95)


def nested_adoption(candidates, joint_set):

    started = time.perf_counter()
    if joint_set is None or joint_set.status != "ok":
        return {"baseline": "base", "delta": "base", "status": "validation_unresolved",
                "baseline_adopted": False, "delta_adopted": False, "comparisons": {},
                "costs_retained": True, "comparison_seconds": {},
                "validation_timings": {} if joint_set is None else joint_set.timings,
                "decision_common_seconds": time.perf_counter()-started}
    comparisons = {}
    comparison_seconds = {}
    baseline = "base"
    if candidates["ss"].status == "ok":
        before = time.perf_counter()
        comparisons["ss_vs_base"] = joint_set.difference_interval("ss", "base").to_dict()
        comparison_seconds["ss_vs_base"] = time.perf_counter()-before
        if comparisons["ss_vs_base"]["high"] < 0:
            baseline = "ss"
    deployed = baseline
    if candidates["delta"].status == "ok":
        before = time.perf_counter()
        comparisons["delta_vs_"+baseline] = joint_set.difference_interval("delta", baseline).to_dict()
        comparison_seconds["delta_vs_"+baseline] = time.perf_counter()-before
        if comparisons["delta_vs_"+baseline]["high"] < 0:
            deployed = "delta"
    return {"baseline": baseline, "delta": deployed, "status": "ok",
            "baseline_adopted": baseline == "ss", "delta_adopted": deployed == "delta",
            "comparisons": comparisons, "costs_retained": True,
            "comparison_seconds": comparison_seconds, "validation_timings": joint_set.timings,
            "decision_common_seconds": max(0.0, time.perf_counter()-started-sum(comparison_seconds.values()))}


def stratified_risk(I, K, quota):
    I, K = np.asarray(I, dtype=float), np.asarray(K, dtype=float)
    if I.shape != (2,) or K.shape != (2,) or np.any(I <= 0) or not 0 < quota < 1:
        raise ValueError("分层风险需要正积分及正配额")
    sigma2 = K-I*I

    return float((I[1]**2*sigma2[0]/quota+I[0]**2*sigma2[1]/(1-quota))/(I.sum()**4))


def stratified_free_energy_risk(I, K, quota, rt=0.59616):

    I, K = np.asarray(I, dtype=float), np.asarray(K, dtype=float)
    if (I.shape != (2,) or K.shape != (2,) or not np.isfinite(I).all() or not np.isfinite(K).all()
            or np.any(I <= 0) or not 0 < quota < 1 or not np.isfinite(rt) or rt <= 0):
        raise ValueError("自由能分层风险需要有限原始矩、正积分、正配额和正RT")

    relative_variance = K/I/I-1
    return float(rt*rt*(relative_variance[0]/quota+relative_variance[1]/(1-quota)))
