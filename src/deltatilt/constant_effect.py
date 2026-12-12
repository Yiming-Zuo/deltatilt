from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import product
import math
import time
from typing import Mapping, Sequence

import mpmath as mp
import numpy as np

from .mechanism.intervals import Interval as I, as_interval, down, up, isum, dot
from .molecules import molecule_id
from .panel import constant_variance_gate
from .physical.estimation import PLAN_Z, REGIONAL_AMPLITUDES
from .physical.statistics import _IV_LOCK


def _positive(value, name):
    value = as_interval(value)
    if value.lo <= 0 or not np.isfinite([value.lo, value.hi]).all():
        raise ValueError(f"{name} 必须有有限且严格正的认证范围")
    return value


def _nonnegative(value):
    value = as_interval(value)
    if value.hi < 0:
        raise ArithmeticError("负的二阶量与输入证书不相容")
    return I(max(0., value.lo), max(0., value.hi))


def _minimum(a, b):
    a, b = as_interval(a), as_interval(b)
    return I(min(a.lo, b.lo), min(a.hi, b.hi))


def _positive_part(a):
    return I(max(0., a.lo), max(0., a.hi))


def _exp_upper(logarithm):

    value = as_interval(logarithm).exp().hi
    return min(1., max(np.nextafter(0., 1.), value))


@dataclass(frozen=True)
class ProposalPartition:
    probability: np.ndarray
    region: np.ndarray
    log_target_over_pre: np.ndarray
    features: Mapping[str, np.ndarray]
    certificate_id: str
    scope: str = "certified_continuous_partition"

    def __post_init__(self):
        mass = np.asarray(self.probability, float)
        region = np.asarray(self.region, int)
        log_v = np.asarray(self.log_target_over_pre, float)
        if not self.certificate_id.strip() or self.scope not in ("certified_continuous_partition", "exact_controlled_measure"):
            raise ValueError("需要完整 q_pre 分区的来源；抽样点不是分区证书")
        if mass.ndim != 2 or mass.shape[1] != 2 or region.shape != (len(mass),) or log_v.shape != mass.shape:
            raise ValueError("分区概率/区域/目标被积函数范围形状不符")
        if not np.isfinite(mass).all() or np.any(mass[:, 0] < 0) or np.any(mass[:, 1] > 1) or np.any(mass[:, 0] > mass[:, 1]):
            raise ValueError("分区概率区间无效")
        total = isum(I(*v) for v in mass)
        if not total.contains(1.) or not np.isin(region, (-1, 0, 1)).all():
            raise ValueError("分区必须覆盖全部 proposal 质量，包括非法点")
        if not np.isfinite(log_v[region >= 0]).all() or np.any(log_v[region >= 0, 0] > log_v[region >= 0, 1]):
            raise ValueError("合法分区的 target/q_pre 必须有有限正范围")
        for name, bounds in self.features.items():
            bounds = np.asarray(bounds, float)
            if bounds.ndim != 3 or bounds.shape[0] != len(mass) or bounds.shape[-1] != 2 or not np.isfinite(bounds).all():
                raise ValueError(f"特征分区范围无效: {name}")
            if np.any(bounds[..., 0] > bounds[..., 1]) or np.max(np.abs(bounds), initial=0.) > 1:
                raise ValueError("分区特征必须满足论文的[-1,1]界")
        object.__setattr__(self, "probability", mass)
        object.__setattr__(self, "region", region)
        object.__setattr__(self, "log_target_over_pre", log_v)

    @classmethod
    def controlled(cls, probability, region, target_over_pre, features, certificate_id):
        mass = np.asarray(probability, float)
        values = np.asarray(target_over_pre, float)
        if np.any(values <= 0):
            raise ValueError("受控目标必须严格正")

        logs = np.asarray([I(float(v), float(v)).log().to_list() for v in values])
        return cls(np.column_stack([mass, mass]), np.asarray(region), logs,
                   {key: np.stack([value, value], axis=-1) for key, value in features.items()},
                   certificate_id, "exact_controlled_measure")


@dataclass(frozen=True)
class DeploymentState:
    name: str
    family: str
    alpha: tuple[float, ...]
    quota_k: int
    n_star: int
    normalizers: tuple[float, float] | None = None
    alpha_radius: float | None = None
    max_proposals: int | None = None
    scalar_failure_fallback: float | None = None

    def __post_init__(self):
        if (not isinstance(self.quota_k,(int,np.integer)) or isinstance(self.quota_k,bool)
            or not isinstance(self.n_star,(int,np.integer)) or isinstance(self.n_star,bool)
            or not 1 <= self.quota_k <= 7 or self.n_star < 8 or self.n_star % 8):
            raise ValueError("状态须保留正的k/8配额及实际n*菜单值")
        if not np.isfinite(self.alpha).all():
            raise ValueError("候选系数必须有限")
        stored_norm=sum((Fraction.from_float(abs(float(value))) for value in self.alpha),Fraction(0))
        if stored_norm>2:
            raise ValueError("候选系数不在论文L1球内")
        if self.alpha_radius is not None and not 0 <= self.alpha_radius <= 2:
            raise ValueError("全候选包络半径无效")
        if self.alpha_radius is not None and stored_norm>Fraction.from_float(float(self.alpha_radius)):
            raise ValueError("alpha半径包络没有覆盖实际存储系数")
        if self.normalizers is not None:
            for value in self.normalizers:
                _positive(value, "实际正值常数点估计")
        if self.max_proposals is not None and (not isinstance(self.max_proposals,(int,np.integer)) or isinstance(self.max_proposals,bool) or self.max_proposals < 1):
            raise ValueError("拒绝采样上限必须为正")
        if self.scalar_failure_fallback is not None and not math.isfinite(self.scalar_failure_fallback):
            raise ValueError("失败分支须有真正定义的有限标量，不能用NaN代替")

    def count(self, region):
        return self.n_star * (self.quota_k if region == 0 else 8-self.quota_k) // 8


@dataclass
class RegionalLaw:
    acceptance: list[I]
    weights: list[I]
    probabilities: list[I]
    normalizer: I
    accepted_mass: I
    mean: I
    second: I
    variance_lower: float
    variance_upper: float
    support: I


def _partition_variance_lower(probabilities,weights,indices):

    by_upper=sorted(indices,key=lambda i:weights[i].hi)
    by_lower=sorted(indices,key=lambda i:weights[i].lo)
    pointer=0
    p0,p1,p2,total=(I(0.,0.) for _ in range(4))
    for i in by_lower:
        lower=weights[i].lo
        while pointer<len(by_upper) and weights[by_upper[pointer]].hi<lower:
            j=by_upper[pointer]
            probability=I(max(0.,probabilities[j].lo),max(0.,probabilities[j].lo))
            upper=I(weights[j].hi,weights[j].hi)
            p0+=probability;p1+=probability*upper;p2+=probability*upper.square()
            pointer+=1
        x=I(lower,lower)
        separation=p0*x.square()-2*x*p1+p2
        contribution=max(0.,separation.lo)*max(0.,probabilities[i].lo)
        total+=I(down(contribution),up(contribution))
    return max(0.,total.lo)


def regional_law(partition: ProposalPartition, state: DeploymentState, region: int):
    if region not in (0, 1):
        raise ValueError("区域必须为C/O")
    if state.alpha_radius is None:
        features = np.asarray(partition.features[state.family], float)
        if features.shape[1] != len(state.alpha):
            raise ValueError("候选特征与alpha维度不一致")
        norm = isum(I(abs(v), abs(v)) for v in state.alpha)
        exponent = [-dot(state.alpha, [I(*v) for v in row]) for row in features]
    else:

        norm = I(0., state.alpha_radius)
        exponent = [I(-state.alpha_radius, state.alpha_radius) for _ in partition.region]
    tilts = [value.exp() for value in exponent]
    masses = [I(*value) for value in partition.probability]
    normalizer = _positive(isum(mass*tilt for mass, tilt, r in zip(masses, tilts, partition.region) if r == region), "真实区域常数")
    used = normalizer if state.normalizers is None else as_interval(state.normalizers[region])
    acceptance, weights = [], []
    for exponent_i, tilt, r, log_v in zip(exponent, tilts, partition.region, partition.log_target_over_pre):
        if r != region:
            acceptance.append(I(0., 0.)); weights.append(I(0., 0.))
        else:
            a = (exponent_i-norm).exp()
            acceptance.append(I(max(0., a.lo), min(1., a.hi)))
            weights.append(used*I(*log_v).exp()/tilt)
    accepted_mass = _positive(isum(p*a for p, a in zip(masses, acceptance)), "区域接受概率")
    probabilities = [p*a/accepted_mass for p, a in zip(masses, acceptance)]
    mean = isum(p*w for p, w in zip(probabilities, weights))
    second = isum(p*w.square() for p, w in zip(probabilities, weights))
    valid = [i for i, r in enumerate(partition.region) if r == region and masses[i].hi > 0]
    support = _positive(I(min(weights[i].lo for i in valid), max(weights[i].hi for i in valid)), "区域权重")

    variance_lower = _partition_variance_lower(probabilities,weights,valid)
    variance_upper = min(_nonnegative(second-mean.square()).hi, ((I(support.hi, support.hi)-support.lo).square()/4).hi)
    return RegionalLaw(acceptance, weights, probabilities, normalizer, accepted_mass, mean, second,
                       variance_lower, up(variance_upper), support)


def _transition_kernels(partition, first, second, active):
    kernels = {(1, 0): [I(0., 0.) for _ in range(6)],
               (0, 1): [I(0., 0.) for _ in range(6)],
               (1, 1): [I(0., 0.) for _ in range(6)]}
    union = I(0., 0.)
    for mass, a, b, wa, wb in zip(partition.probability, first.acceptance, second.acceptance, first.weights, second.weights):
        a = a if active[0] else I(0., 0.)
        b = b if active[1] else I(0., 0.)
        common = _minimum(a, b)
        modes = {(1, 0): _positive_part(a-b), (0, 1): _positive_part(b-a), (1, 1): common}
        union += I(*mass)*I(max(a.lo, b.lo), max(a.hi, b.hi))
        for (ia, ib), probability in modes.items():
            p = I(*mass)*probability
            x, y = wa*ia, wb*ib
            for j, value in enumerate((I(1., 1.), x, y, x.square(), x*y, y.square())):
                kernels[(ia, ib)][j] += p*value
    union = _positive(union, "联合拒绝核的非空接受质量")
    return {mode: [value/union for value in moments] for mode, moments in kernels.items() if any(mode[i] and active[i] for i in (0, 1))}


def _propagate(moment, kernel):
    p, a, b, aa, ab, bb = moment
    k, ka, kb, kaa, kab, kbb = kernel
    return [p*k, a*k+p*ka, b*k+p*kb,
            aa*k+2*a*ka+p*kaa, ab*k+a*kb+b*ka+p*kab, bb*k+2*b*kb+p*kbb]


def _marginal_difference_bound(a, b, na, nb):
    variance = (I(a.variance_upper, a.variance_upper)/na).sqrt() + (I(b.variance_upper, b.variance_upper)/nb).sqrt()
    return _nonnegative(variance.square()+(a.mean-b.mean).square())


def coupled_region_moments(partition, actual, exact, region, *, max_cells=200_000, max_seconds=60.):

    a, b = regional_law(partition, actual, region), regional_law(partition, exact, region)
    na, nb = actual.count(region), exact.count(region)
    fallback = _marginal_difference_bound(a, b, na, nb)
    started = time.process_time()
    zero_tilt_both = (actual.alpha_radius == 0.0 and exact.alpha_radius == 0.0)
    same_proposal = (
        (actual.family == exact.family and actual.alpha == exact.alpha
         and actual.alpha_radius is None and exact.alpha_radius is None)
        or zero_tilt_both
    )
    if same_proposal:

        ca = as_interval(actual.normalizers[region]) / a.normalizer if actual.normalizers else I(1., 1.)
        cb = as_interval(exact.normalizers[region]) / b.normalizer if exact.normalizers else I(1., 1.)
        target = regional_law(partition, DeploymentState(exact.name, exact.family, exact.alpha, exact.quota_k, exact.n_star,
                                                         alpha_radius=exact.alpha_radius), region)
        coefficient = ca.square()/na+cb.square()/nb-2*ca*cb/max(na, nb)
        difference = _nonnegative(coefficient*I(target.variance_lower, target.variance_upper)+(ca-cb).square()*target.mean.square())
        return {"status": "same_stream_prefix_identity", "difference_second": difference,
                "actual": a, "exact": b, "processed_cells": 0, "cpu_seconds": time.process_time()-started}
    if actual.alpha_radius is not None or exact.alpha_radius is not None or (na+1)*(nb+1) > max_cells:
        return {"status": "full_coupling_envelope", "difference_second": fallback, "actual": a, "exact": b,
                "processed_cells": 0, "reason": "all_candidate_coupling_envelope" if actual.alpha_radius is not None or exact.alpha_radius is not None else "joint_kernel_cell_budget", "cpu_seconds": time.process_time()-started}
    kernels = {active: _transition_kernels(partition, a, b, active) for active in ((True, True), (True, False), (False, True))}
    zero = lambda: [I(0., 0.) for _ in range(6)]
    row = [zero() for _ in range(nb+1)]
    row[0][0] = I(1., 1.)
    processed, terminal = 0, None
    for i in range(na+1):
        following = [zero() for _ in range(nb+1)]
        for j in range(nb+1):
            if time.process_time()-started > max_seconds:
                return {"status": "full_coupling_envelope", "difference_second": fallback, "actual": a, "exact": b,
                        "processed_cells": processed, "reason": "joint_kernel_cpu_budget", "cpu_seconds": time.process_time()-started}
            if i == na and j == nb:
                terminal = row[j]; continue
            processed += 1
            for (ia, ib), kernel in kernels[(i < na, j < nb)].items():
                if i+ia > na or j+ib > nb:
                    continue
                contribution = _propagate(row[j], kernel)
                destination = following[j+ib] if ia else row[j+ib]
                for k in range(6):
                    destination[k] += contribution[k]
        row = following
    if terminal is None or not terminal[0].contains(1.):
        raise ArithmeticError("同U核质量不能覆盖1；不能归一化掉丢失的分支")
    distance = _nonnegative(terminal[3]/(na*na)+terminal[5]/(nb*nb)-2*terminal[4]/(na*nb))
    return {"status": "joint_rejection_kernel", "difference_second": I(distance.lo, min(distance.hi, fallback.hi)),
            "actual": a, "exact": b, "terminal_moments": [x.to_list() for x in terminal],
            "processed_cells": processed, "cpu_seconds": time.process_time()-started}


def rejection_failure_upper(n, cap, probability_lower):
    if cap is None:
        return 0.
    if not 0 < probability_lower <= 1 or cap < 1 or n < 1:
        raise ValueError("拒绝尾界需要有效接受概率下界与正上限")
    if probability_lower == 1:
        return float(n > cap)
    margin = I(float(cap), float(cap))*probability_lower-(n-1)
    return 1. if margin.lo <= 0 else _exp_upper(-2*margin.square()/cap)


def _output_range(closed, opened, quantity, rt):
    if quantity == "population":
        low=I(closed.lo,closed.lo)/(I(closed.lo,closed.lo)+opened.hi)
        high=I(closed.hi,closed.hi)/(I(closed.hi,closed.hi)+opened.lo)
        return I(low.lo,high.hi)
    if quantity == "free_energy":
        return rt*(opened.log()-closed.log())
    raise ValueError("常数贡献仅支持布居或自由能")


def coupled_output_bound(partition, actual, exact, *, quantity="population", rt=.59616, max_cells=200_000, max_seconds=60.):
    rows = [coupled_region_moments(partition, actual, exact, region, max_cells=max_cells, max_seconds=max_seconds/2) for region in (0, 1)]
    actual_support = [row["actual"].support for row in rows]
    exact_support = [row["exact"].support for row in rows]
    joint = [I(min(a.lo, b.lo), max(a.hi, b.hi)) for a, b in zip(actual_support, exact_support)]
    if quantity == "population":
        upper = [(I(1.,1.)/(4*I(joint[r].lo,joint[r].lo))).hi for r in (0,1)]
        denominator=(I(exact_support[0].hi,exact_support[0].hi)+exact_support[1].hi).square()
        lower = [(I(exact_support[1-r].lo,exact_support[1-r].lo)/denominator).lo for r in (0,1)]
    elif quantity == "free_energy":
        upper = [(I(rt,rt)/I(joint[r].lo,joint[r].lo)).hi for r in (0,1)]
        lower = [(I(rt,rt)/I(exact_support[r].hi,exact_support[r].hi)).lo for r in (0,1)]
    else:
        raise ValueError("未知输出量")
    d = isum(I(L, L)*row["difference_second"].sqrt() for L, row in zip(upper, rows)).square().hi
    v0 = isum(I(max(0., L), max(0., L)).square()*row["exact"].variance_lower/exact.count(r)
              for r, (L, row) in enumerate(zip(lower, rows))).lo
    range_a = _output_range(*actual_support, quantity, rt)
    range_b = _output_range(*exact_support, quantity, rt)
    global_d = max((range_a-range_b).square().hi, 0.)
    d = min(d, global_d)
    same_state_for_norm = (
        (actual.alpha_radius is None and exact.alpha_radius is None
         and (actual.family, actual.alpha, actual.quota_k, actual.n_star) == (exact.family, exact.alpha, exact.quota_k, exact.n_star))
        or (actual.alpha_radius == 0.0 and exact.alpha_radius == 0.0
            and (actual.quota_k, actual.n_star) == (exact.quota_k, exact.n_star))
    )
    if same_state_for_norm:

        error = []
        for region, row in enumerate(rows):
            estimate = row["actual"].normalizer if actual.normalizers is None else as_interval(actual.normalizers[region])
            error.append((estimate/row["exact"].normalizer).log())
        factor = I(1., 1.)/16 if quantity == "population" else I(rt, rt).square()
        d = min(d, (factor*(error[0]-error[1]).square()).hi)
    failure = []
    for state, label in ((actual, "actual"), (exact, "exact")):
        probability_sum = sum(rejection_failure_upper(state.count(r), state.max_proposals, rows[r][label].accepted_mass.lo) for r in (0, 1))
        chance = 0. if probability_sum == 0 else min(1., up(probability_sum))
        if chance > 0 and state.scalar_failure_fallback is None:
            return {"status": "unresolved", "reason": "finite_cap_has_no_defined_scalar_fallback", "side": label,
                    "failure_probability_upper": chance, "distance_upper": None, "variance_lower": 0.}
        support = range_a if label == "actual" else range_b
        difference = None if state.scalar_failure_fallback is None else I(state.scalar_failure_fallback,state.scalar_failure_fallback)-support
        magnitude = 0. if difference is None else max(abs(difference.lo),abs(difference.hi))
        failure.append((chance, magnitude))
    qa, ba = failure[0]; qb, bb = failure[1]
    d = (I(d, d).sqrt()+ba*I(qa, qa).sqrt()+bb*I(qb, qb).sqrt()).square().hi
    v0 = max(0., (I(max(0., v0), max(0., v0)).sqrt()-bb*I(qb, qb).sqrt()).lo)**2
    return {"status": "bounded", "distance_upper": up(d), "variance_lower": max(0., down(v0)),
            "actual_state": actual.name, "exact_state": exact.name, "quota": [actual.quota_k, exact.quota_k],
            "nstar": [actual.n_star, exact.n_star], "regional_kernel": [row["status"] for row in rows],
            "failure_probability_upper": [qa, qb], "global_output_difference_bound": global_d,
            "output_ranges":[range_a.to_list(),range_b.to_list()]}


def _bank_arithmetic_error_from_spec(support: I, absolute_roundoff: float, n: int) -> float:
    u = np.finfo(float).eps / 2
    operations = 16 * int(n) + 64
    if operations * u >= 1:
        return math.inf
    return up(float(absolute_roundoff) + operations * u / (1 - operations * u) * max(abs(support.lo), abs(support.hi)))


def _bank_uniform_variance_upper_from_spec(true_mean: I, support: I) -> float:
    width = I(support.hi, support.hi) - support.lo
    mean = true_mean.intersect(support)
    if mean is None:
        raise ValueError("bank真值范围与支持区间不相交")
    return min((width.square() / 4).hi, ((support.hi - mean) * (mean - support.lo)).hi)


def _bank_deviation_tail_from_spec(true_mean: I, support: I, n: int, gap) -> float:
    gap = as_interval(gap)
    if gap.lo <= 0:
        return 1.
    width = I(support.hi, support.hi) - support.lo
    if width.hi <= 0:
        return 0.
    variance_hi = _bank_uniform_variance_upper_from_spec(true_mean, support)
    variance = I(variance_hi, variance_hi)
    hoeffding = -2 * int(n) * gap.square() / width.square()
    bernstein = -int(n) * gap.square() / (2 * variance + 2 * width * gap / 3)
    return min(_exp_upper(hoeffding), _exp_upper(bernstein))


def _bank_log_error_tail_from_spec(
    true_mean: I,
    support: I,
    prefixes: tuple[int, ...],
    absolute_roundoff: float,
    covers_all_optimization_controls: bool,
    epsilon: float,
) -> float:
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("多look误差事件需正的固定阈值")
    if not covers_all_optimization_controls:
        return 1.
    arithmetic = _bank_arithmetic_error_from_spec(support, absolute_roundoff, max(prefixes))
    low = I(support.lo, support.lo) - arithmetic
    high = I(support.hi, support.hi) + arithmetic
    worst = (math.inf if low.lo <= 0 else max(abs((low / true_mean).log().lo), abs((high / true_mean).log().hi)))
    if epsilon >= worst:
        return 0.
    width = I(support.hi, support.hi) - support.lo
    if width.hi <= 0:
        return 0.
    mass = I(true_mean.lo, true_mean.lo)
    e = I(epsilon, epsilon)
    upward, downward = mass * (e.exp() - 1), mass * (1 - (-e).exp())
    tails = []
    for n in prefixes:
        for threshold in (upward, downward):
            gap = threshold - _bank_arithmetic_error_from_spec(support, absolute_roundoff, n)
            tails.append(_bank_deviation_tail_from_spec(true_mean, support, n, gap))
    return min(1., up(math.fsum(tails)))


def verify_calibration_contract_run_binding(
    calibration_contract: Mapping,
    phys_cfg: Mapping,
    *,
    molecule: str,
    expected_menu: Sequence[int],
) -> tuple[bool, str | None]:
    """Fail-closed check that Route B calibration_contract covers actual run calibration config (P8-巡检-012).

    Verifies molecule, calibration_n, menu, bank_prefixes, AND requires actual effective `l1_radius`
    and `quota_numerators` to be explicitly present in `phys_cfg` and covered by `calibration_contract`
    (`cert_l1 >= run_l1` and `run_quotas | {4} <= cert_quotas`). Missing fields or narrower certificates
    are strictly rejected.
    """
    if not isinstance(calibration_contract, Mapping) or not isinstance(phys_cfg, Mapping):
        return False, "constant_effect_calibration_contract_mismatch"
    if str(calibration_contract.get("molecule")) != str(molecule):
        return False, "constant_effect_calibration_contract_mismatch"
    try:
        if int(calibration_contract.get("calibration_n", -1)) != int(phys_cfg["calibration"]):
            return False, "constant_effect_calibration_contract_mismatch"
        if [int(x) for x in (calibration_contract.get("menu") or [])] != [int(x) for x in expected_menu]:
            return False, "constant_effect_calibration_contract_mismatch"
        if phys_cfg.get("bank_prefixes") is not None:
            if [int(x) for x in (calibration_contract.get("bank_prefixes") or [])] != [int(x) for x in phys_cfg["bank_prefixes"]]:
                return False, "constant_effect_calibration_contract_mismatch"
    except (KeyError, TypeError, ValueError):
        return False, "constant_effect_calibration_contract_mismatch"

    # Mandatory P8-巡检-012 binding: run config MUST explicitly declare l1_radius & quota_numerators
    if "l1_radius" not in phys_cfg or "quota_numerators" not in phys_cfg:
        return False, "run_calibration_branch_config_missing_l1_or_quotas"
    raw_run_l1 = phys_cfg.get("l1_radius")
    raw_run_quotas = phys_cfg.get("quota_numerators")
    if (raw_run_l1 is None or isinstance(raw_run_l1, bool)
            or not isinstance(raw_run_quotas, (list, tuple)) or len(raw_run_quotas) == 0):
        return False, "run_calibration_branch_config_missing_l1_or_quotas"
    try:
        run_l1 = float(raw_run_l1)
        run_quotas = {int(k) for k in raw_run_quotas}
        cert_l1 = float(calibration_contract["l1_radius"])
        cert_quotas = {int(k) for k in calibration_contract["quota_numerators"]}
    except (KeyError, TypeError, ValueError):
        return False, "constant_effect_calibration_contract_mismatch"
    if (not math.isfinite(run_l1) or not 0.0 <= run_l1 <= 2.0
            or any(k not in range(1, 8) for k in run_quotas)
            or not math.isfinite(cert_l1) or not 0.0 <= cert_l1 <= 2.0
            or any(k not in range(1, 8) for k in cert_quotas)):
        return False, "constant_effect_calibration_contract_mismatch"

    # Certificate MUST cover the full effective radius & all allowed quotas (including base fallback k=4)
    required_quotas = run_quotas | {4}
    if Fraction.from_float(cert_l1) < Fraction.from_float(run_l1) or not required_quotas.issubset(cert_quotas):
        return False, "calibration_contract_narrower_than_run_config"
    return True, None


def verify_equal_precision_totality(
    partition: ProposalPartition,
    calibration_contract: Mapping,
    *,
    menu: Sequence[int],
    rt: float,
) -> dict:
    """Formal Route B totality proof for plan_sample_size across ALL reachable (C, alpha, k) (P8-作者裁决-001).

    Uses 128-bit outward interval arithmetic with Kantorovich's second-moment ratio bound and
    Popoviciu's sample-variance bound over both fold-size (calibration_n//8) and full-region
    (calibration_n//2) calls to verify zero reachable `no_nstar`, `planning_moment_incompatible`,
    or `constant_precision_unresolved` branches.
    """
    if partition.scope != "certified_continuous_partition":
        return {"status": "unresolved", "reason": "totality_requires_certified_continuous_partition"}
    if not isinstance(calibration_contract, Mapping):
        return {"status": "unresolved", "reason": "missing_calibration_contract"}
    required_keys = (
        "molecule", "log_v_bounds", "l1_radius", "quota_numerators",
        "calibration_n", "menu", "bank_prefixes",
        "calibration_point_tolerance", "max_base_log_ratio_error",
    )
    missing_keys = [k for k in required_keys if k not in calibration_contract]
    if missing_keys:
        return {"status": "unresolved", "reason": "calibration_contract_incomplete", "missing_keys": missing_keys}

    try:
        mol = molecule_id(str(calibration_contract["molecule"]))
    except Exception:
        return {"status": "unresolved", "reason": "calibration_contract_unknown_molecule"}
    if mol not in REGIONAL_AMPLITUDES:
        return {"status": "unresolved", "reason": "calibration_contract_unregistered_molecule"}

    contract_menu = tuple(int(x) for x in calibration_contract["menu"])
    expected_menu = tuple(int(x) for x in menu)
    if not contract_menu or contract_menu != expected_menu or any(n < 8 or n % 8 != 0 for n in contract_menu):
        return {"status": "unresolved", "reason": "calibration_contract_menu_mismatch"}

    cal_n = int(calibration_contract["calibration_n"])
    if cal_n < 16 or cal_n % 8 != 0:
        return {"status": "unresolved", "reason": "calibration_contract_invalid_calibration_n"}
    m_fold, m_full = cal_n // 8, cal_n // 2

    bank_prefixes = tuple(int(x) for x in calibration_contract["bank_prefixes"])
    if (not bank_prefixes or len(bank_prefixes) > 5
            or any(n < 8 or n % 2 != 0 for n in bank_prefixes)
            or any(a >= b for a, b in zip(bank_prefixes, bank_prefixes[1:]))):
        return {"status": "unresolved", "reason": "calibration_contract_invalid_bank_prefixes"}

    l1_radius = float(calibration_contract["l1_radius"])
    if not math.isfinite(l1_radius) or not 0.0 <= l1_radius <= 2.0:
        return {"status": "unresolved", "reason": "calibration_contract_invalid_l1_radius"}

    quotas = tuple(sorted({int(k) for k in calibration_contract["quota_numerators"]}))
    if not quotas or any(k not in range(1, 8) for k in quotas) or 4 not in quotas:
        return {"status": "unresolved", "reason": "calibration_contract_invalid_quotas"}
    k_min = min(4, min(quotas), 8 - max(quotas))

    log_v_bounds = np.asarray(calibration_contract["log_v_bounds"], dtype=float)
    if log_v_bounds.shape != (2, 2) or not np.isfinite(log_v_bounds).all() or np.any(log_v_bounds[:, 0] > log_v_bounds[:, 1]):
        return {"status": "unresolved", "reason": "calibration_contract_invalid_log_v_bounds"}

    # Cross-check partition cells against declared log_v_bounds
    for R in (0, 1):
        cells_r = (partition.region == R) & (partition.probability[:, 1] > 0)
        if not np.any(cells_r):
            return {"status": "unresolved", "reason": "calibration_contract_contradicts_partition", "region": R}
        if (np.any(partition.log_target_over_pre[cells_r, 0] < log_v_bounds[R, 0])
                or np.any(partition.log_target_over_pre[cells_r, 1] > log_v_bounds[R, 1])):
            return {"status": "unresolved", "reason": "calibration_contract_contradicts_partition", "region": R}

    cal_tol = float(calibration_contract["calibration_point_tolerance"])
    max_base_err = float(calibration_contract["max_base_log_ratio_error"])
    num_err = float(calibration_contract.get("numerical_error", 0.002))
    if not all(math.isfinite(v) for v in (cal_tol, max_base_err, num_err, rt)) or cal_tol <= 0 or max_base_err < 0 or num_err < 0 or rt <= 0:
        return {"status": "unresolved", "reason": "calibration_contract_invalid_tolerances"}
    if max_base_err > cal_tol:
        return {
            "status": "unresolved",
            "reason": "calibration_constant_precision_unresolved_reachable",
            "max_base_log_ratio_error": max_base_err,
            "calibration_point_tolerance": cal_tol,
        }

    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            r_alpha = mp.iv.mpf(l1_radius)
            t_lo = mp.iv.exp(-r_alpha)
            t_hi = mp.iv.exp(r_alpha)
            fold_exp = mp.iv.exp(2 * r_alpha)
            z_upper = mp.iv.mpf(1) if l1_radius == 0.0 else mp.iv.exp(r_alpha + 2 * mp.iv.mpf(cal_tol))
            plan_z = mp.iv.mpf(float(PLAN_Z))

            kappa_max_iv = []
            for R in (0, 1):
                w_r = mp.iv.mpf(float(log_v_bounds[R, 1])) - mp.iv.mpf(float(log_v_bounds[R, 0]))
                a_iv = mp.iv.exp(-w_r)
                cosh_half = (mp.iv.exp(w_r / 2) + mp.iv.exp(-w_r / 2)) / 2
                r_lo_iv = t_lo
                r_hi_iv = t_hi * cosh_half * cosh_half
                ratio_hi_val = mp.iv.mpf(0)
                for m in (m_fold, m_full):
                    a_bar = (1 + (m - 1) * a_iv) / m
                    u_lo = a_iv
                    u_hi = 1 / a_bar
                    y_hi_1 = t_hi * u_lo * u_lo - 2 * r_lo_iv * u_lo
                    y_hi_2 = t_hi * u_hi * u_hi - 2 * r_lo_iv * u_hi
                    y_hi_b = max(y_hi_1.b, y_hi_2.b)

                    # Minimum of convex quadratic t_lo * u^2 - 2 * r_hi * u on [u_lo, u_hi]
                    y_lo_1 = t_lo * u_lo * u_lo - 2 * r_hi_iv * u_lo
                    y_lo_2 = t_lo * u_hi * u_hi - 2 * r_hi_iv * u_hi
                    u_star = r_hi_iv / t_lo
                    # Conservative clamp of u_star into [u_lo.a, u_hi.b]
                    u_lo_f = float(np.nextafter(float(u_lo.a), -math.inf))
                    u_hi_f = float(np.nextafter(float(u_hi.b), math.inf))
                    us_lo = max(u_lo_f, min(u_hi_f, float(np.nextafter(float(u_star.a), -math.inf))))
                    us_hi = max(u_lo_f, min(u_hi_f, float(np.nextafter(float(u_star.b), math.inf))))
                    u_star_c = mp.iv.mpf([min(us_lo, us_hi), max(us_lo, us_hi)])
                    y_lo_3 = t_lo * u_star_c * u_star_c - 2 * r_hi_iv * u_star_c
                    y_lo_a = min(y_lo_1.a, y_lo_2.a, y_lo_3.a)

                    # Exact outward difference y_hi_b - y_lo_a in 128-bit mp.iv
                    spread_iv = mp.iv.mpf(y_hi_b) - mp.iv.mpf(y_lo_a)
                    spread_hi = mp.iv.mpf([0.0, max(0.0, float(np.nextafter(float(spread_iv.b), math.inf)))])
                    ratio_m = r_hi_iv + plan_z * spread_hi / (2 * mp.iv.sqrt(m - 1))
                    if ratio_m.b > ratio_hi_val.b:
                        ratio_hi_val = ratio_m
                km = z_upper * fold_exp * ratio_hi_val - 1
                kappa_max_iv.append(mp.iv.mpf([0.0, max(0.0, float(np.nextafter(float(km.b), math.inf)))]))

            rt_iv = mp.iv.mpf(float(rt))
            num_iv = mp.iv.mpf(num_err)
            d_z = mp.iv.mpf(0.002)
            amps = [mp.iv.mpf(float(v)) for v in REGIONAL_AMPLITUDES[mol]]
            amp_sq = sum((v * v for v in amps), mp.iv.mpf(0))
            r_m = mp.iv.sqrt(2 * (amp_sq / 3) * mp.iv.log(4 / mp.iv.mpf(0.0225)) / 384)
            h_plan = rt_iv * (2 * r_m + mp.iv.mpf(max_base_err)) + 2 * num_iv
            e2x = mp.iv.exp((d_z + 2 * num_iv / rt_iv) / 2)
            eps_p = (e2x - 1) / (e2x + 1)

            def _eval_at_n(n_val: int):
                denom = mp.iv.mpf(int(n_val) * int(k_min)) / 8
                a_n = kappa_max_iv[0] / denom
                b_n = kappa_max_iv[1] / denom
                var_n = (a_n + b_n) / 16
                ab_hi = mp.iv.mpf([0.0, max(float(np.nextafter(float(a_n.b), math.inf)), float(np.nextafter(float(b_n.b), math.inf)))])
                bp_n = ab_hi * 4 / 27
                mse_n = (mp.iv.sqrt(var_n + (bp_n + mp.iv.mpf(0.001)) ** 2) + eps_p) ** 2
                bf_n = rt_iv * ab_hi / 2 + rt_iv * d_z + 2 * num_iv
                return mse_n, bf_n

            n_max, n_min = max(contract_menu), min(contract_menu)
            mse_max_iv, bf_max_iv = _eval_at_n(n_max)
            mse_min_iv, bf_min_iv = _eval_at_n(n_min)

            h_plan_hi = float(np.nextafter(float(h_plan.b), math.inf))
            mse_nmax_hi = float(np.nextafter(float(mse_max_iv.b), math.inf))
            bf_nmax_hi = float(np.nextafter(float(bf_max_iv.b), math.inf))
            mse_nmin_hi = float(np.nextafter(float(mse_min_iv.b), math.inf))
            bf_nmin_hi = float(np.nextafter(float(bf_min_iv.b), math.inf))
            kappa_max_floats = [float(np.nextafter(float(k.b), math.inf)) for k in kappa_max_iv]
        finally:
            mp.iv.prec = old

    if h_plan_hi > 0.15 or mse_nmax_hi > 4e-4 or bf_nmax_hi > 0.05:
        return {
            "status": "unresolved",
            "reason": "equal_precision_no_nstar_branch_reachable",
            "kappa_max": kappa_max_floats,
            "mse_max_at_n_max": mse_nmax_hi,
            "bias_f_max_at_n_max": bf_nmax_hi,
            "h_plan_max": h_plan_hi,
            "l1_radius": l1_radius,
            "quotas": list(quotas),
        }
    if l1_radius > 0.0:
        return {
            "status": "unresolved",
            "reason": "equal_precision_planning_moment_incompatible_reachable",
            "detail": "nonzero l1_radius permits negative-tilt calibration samples with z_upper*ratio < 1",
            "kappa_max": kappa_max_floats,
            "mse_max_at_n_max": mse_nmax_hi,
            "bias_f_max_at_n_max": bf_nmax_hi,
            "h_plan_max": h_plan_hi,
            "l1_radius": l1_radius,
            "quotas": list(quotas),
        }

    n_star_unique_at_min = bool(mse_nmin_hi <= 4e-4 and bf_nmin_hi <= 0.05)
    state_invariance_proved = bool(quotas == (4,) and (max_base_err == 0.0 or n_star_unique_at_min))
    return {
        "status": "certified",
        "total_domain_proved": True,
        "state_invariance_proved": state_invariance_proved,
        "n_star_unique_at_min": n_star_unique_at_min,
        "molecule": mol,
        "l1_radius": l1_radius,
        "quotas": list(quotas),
        "m_fold": m_fold,
        "m_full": m_full,
        "kappa_max": kappa_max_floats,
        "mse_max_at_n_max": mse_nmax_hi,
        "bias_f_max_at_n_max": bf_nmax_hi,
        "mse_max_at_n_min": mse_nmin_hi,
        "bias_f_max_at_n_min": bf_nmin_hi,
        "h_plan_max": h_plan_hi,
    }


@dataclass(frozen=True)
class BankNode:
    name: str
    values: np.ndarray
    true_mean: I
    support: I
    prefixes: tuple[int, ...]
    certificate_id: str
    covers_all_optimization_controls: bool = True
    absolute_roundoff: float = 0.

    def __post_init__(self):
        x = np.asarray(self.values, float)
        mean = _positive(self.true_mean, "bank真实积分范围")
        support = _positive(self.support, "bank全路径支持")
        if not self.certificate_id or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("bank节点需要真实独立pair行及来源")
        if np.any(x < support.lo) or np.any(x > support.hi) or mean.intersect(support) is None:
            raise ValueError("bank行或真值集合违反原始被积函数范围")
        if (not self.prefixes or any(not isinstance(n,(int,np.integer)) or isinstance(n,bool) or n < 2 for n in self.prefixes)
            or tuple(sorted(set(self.prefixes))) != self.prefixes or len(x)<self.prefixes[0]):
            raise ValueError("bank look须为预定递增的独立T行数，至少保存已执行第一前缀")
        object.__setattr__(self, "values", x)
        if not isinstance(self.covers_all_optimization_controls,bool):
            raise ValueError("控制范围的覆盖声明必须是布尔值")
        if not math.isfinite(self.absolute_roundoff) or self.absolute_roundoff < 0:
            raise ValueError("bank算术误差必须是事前有限非负界")

    def arithmetic_error(self, n):
        u = np.finfo(float).eps/2
        operations=16*n+64
        if operations*u >= 1:
            return math.inf
        return up(self.absolute_roundoff+operations*u/(1-operations*u)*max(abs(self.support.lo),abs(self.support.hi)))

    def uniform_variance_upper(self):

        width=I(self.support.hi,self.support.hi)-self.support.lo
        mean=self.true_mean.intersect(self.support)
        return min((width.square()/4).hi,((self.support.hi-mean)*(mean-self.support.lo)).hi)

    def _deviation_tail(self,n,gap):
        gap=as_interval(gap)
        if gap.lo<=0:
            return 1.
        width=I(self.support.hi,self.support.hi)-self.support.lo
        if width.hi<=0:
            return 0.
        variance=I(self.uniform_variance_upper(),self.uniform_variance_upper())
        hoeffding=-2*n*gap.square()/width.square()
        bernstein=-n*gap.square()/(2*variance+2*width*gap/3)
        return min(_exp_upper(hoeffding),_exp_upper(bernstein))

    def squared_log_error_upper(self,n):


        error=self.arithmetic_error(n)
        if self.support.lo<=error:
            return math.inf
        mass=I(self.true_mean.lo,self.true_mean.lo)
        variance=I(self.uniform_variance_upper(),self.uniform_variance_upper())
        mse=((variance/n).sqrt()+error).square()
        support=((I(self.support.hi,self.support.hi)+error)/(I(self.support.lo,self.support.lo)-error)).log().square()
        tail=self._deviation_tail(n,mass/2-error)
        bound=4*mse/mass.square()+support*tail
        return min(support.hi,bound.hi)

    def observed_errors(self):
        result = []
        for n in self.prefixes:
            if n>len(self.values):
                continue
            average = math.fsum(self.values[:n].tolist())/n
            error = (I(average, average)/self.true_mean).log()
            even = n-n % 2
            adjacent = (self.values[1:even:2]-self.values[:even:2])**2/2
            result.append({"pairs": n, "estimate": average, "log_error": error.to_list(),
                           "adjacent_variance_point": float(np.mean(adjacent)),
                           "uniform_variance_upper":self.uniform_variance_upper(),
                           "squared_log_error_upper":self.squared_log_error_upper(n),
                           "tail_method":"minimum_of_Hoeffding_and_Bernstein_with_uniform_Bhatia_Davis_bound"})
        return result

    def stopped_squared_log_error_upper(self):

        bounds=[self.squared_log_error_upper(n) for n in self.prefixes]
        return math.inf if not np.isfinite(bounds).all() else isum(I(v,v) for v in bounds).hi

    def log_error_tail(self, epsilon):
        return _bank_log_error_tail_from_spec(
            self.true_mean, self.support, self.prefixes,
            self.absolute_roundoff, self.covers_all_optimization_controls, epsilon,
        )


@dataclass(frozen=True)
class UniformTiltBank:


    name: str
    pairs: int
    dimension: int
    families: int
    radius: float = 2.
    include_derivatives: bool = True

    def absolute_error_tail(self, epsilon):
        if self.pairs < 1 or self.dimension < 0 or self.families < 1 or epsilon <= 0:
            raise ValueError("全函数类bank规格无效")
        if self.dimension == 0 and self.radius == 0:

            return min(1., up(4*self.families*_exp_upper(-2*self.pairs*I(epsilon, epsilon).square())))
        L = I(self.radius, self.radius).exp()
        eta = I(epsilon, epsilon)/(4*L)
        log_count = self.dimension*(1+2*I(self.radius,self.radius)*self.dimension/eta).log()
        components = 1+self.dimension+self.dimension*(self.dimension+1)//2 if self.include_derivatives else 1

        log_tail = I(float(4*self.families*components), float(4*self.families*components)).log()+log_count-self.pairs*I(epsilon, epsilon).square()/(8*L.square())
        return _exp_upper(log_tail)


@dataclass(frozen=True)
class NormalizerDecision:

    name: str
    coefficients: Mapping[str, float]
    threshold: float
    when_below: str
    when_above: str


@dataclass
class DecisionGraph:
    nodes: Mapping[str, NormalizerDecision]
    terminals: Mapping[str, DeploymentState]
    root: str
    coverage: str
    covered_stages: tuple[str, ...] = ()
    certificate_id: str = ""

    def validate_full_scope(self):
        required = {"optimization", "solver", "selection", "quota", "planning", "validation", "production", "failure"}
        if self.coverage not in ("complete_controlled_program", "verified_full_program"):
            raise ValueError("计算图必须覆盖完整常数估计流程")
        if not required.issubset(self.covered_stages) or not self.certificate_id:
            raise ValueError("完整图必须覆盖优化、求解、选择、配额、n*、采用、生产及失败")
        if any(name != state.name for name, state in self.terminals.items()):
            raise ValueError("终端键必须与真实状态名称一致")
        if any(state.normalizers is not None for state in self.terminals.values()):
            raise ValueError("H0程序模板不能携带估计常数；真实积分由同一primitive集合计算")
        visiting, visited = set(), set()
        def visit(name):
            if name in self.terminals or name in visited:
                return
            if name in visiting or name not in self.nodes:
                raise ValueError("有限计算图存在环或未定义分支")
            visiting.add(name)
            node = self.nodes[name]
            if not np.isfinite([node.threshold, *node.coefficients.values()]).all():
                raise ValueError("比较节点必须是明确的有限运算")
            visit(node.when_below); visit(node.when_above)
            visiting.remove(name); visited.add(name)
        visit(self.root)

    def reachable(self, log_constants: Mapping[str, I], *, max_nodes=10000):
        frontier, found, visited = [self.root], set(), 0
        while frontier:
            name = frontier.pop()
            visited += 1
            if visited > max_nodes:
                return list(self.terminals.values()), {"status": "all_terminal_envelope", "reason": "decision_graph_budget"}
            if name in self.terminals:
                found.add(name); continue
            if name not in self.nodes:
                raise ValueError(f"计算图缺少分支节点 {name}")
            node = self.nodes[name]
            value = isum(coefficient*log_constants[key] for key, coefficient in node.coefficients.items())-node.threshold
            if value.lo < 0:
                frontier.append(node.when_below)
            if value.hi >= 0:
                frontier.append(node.when_above)
        return [self.terminals[name] for name in sorted(found)], {"status": "covered", "visited_nodes": visited}

    def point_state(self, constants: Mapping[str, float]):

        self.validate_full_scope()
        name = self.root
        while name not in self.terminals:
            node = self.nodes[name]
            value = math.fsum(coefficient*math.log(constants[key]) for key, coefficient in node.coefficients.items())
            name = node.when_below if value < node.threshold else node.when_above
        return self.terminals[name]


def paper_all_state_envelope(menu=(128,192,256,384,512,768,1024,1536,2048,3072,4096), *, max_proposals=None, scalar_failure_fallback=None):


    return [DeploymentState(f"all-source-k{k}-n{n}", "all-admissible", (), k, n,
                            alpha_radius=2., max_proposals=max_proposals, scalar_failure_fallback=scalar_failure_fallback)
            for k, n in product(range(1,8), menu)]


def all_state_effect_bound(partition, actual, exact_states, *, quantity="population", rt=.59616, kernel_budget=200_000):
    results = [coupled_output_bound(partition, actual, state, quantity=quantity, rt=rt, max_cells=kernel_budget) for state in exact_states]
    if not results or any(row["status"] != "bounded" for row in results):
        return {"status": "unresolved", "reason": "uncovered_or_undefined_reachable_state", "states": results}
    return {"status": "bounded", "distance_upper": max(r["distance_upper"] for r in results),
            "variance_lower": min(r["variance_lower"] for r in results), "states": results,
            "exact_state_count": len(results)}


@dataclass
class ConstantEffectGroup:
    partition: ProposalPartition
    actual: DeploymentState
    exact_states: Sequence[DeploymentState]
    bank_nodes: Sequence[BankNode]

    nested_state_sets: Sequence[Sequence[DeploymentState]] = ()
    log_error_thresholds: Sequence[float] = ()
    optimization_banks: Sequence[UniformTiltBank] = ()
    optimization_error_thresholds: Sequence[float] = ()
    graph_scope: str = "full_finite_program"
    coupling_scheme: str = "independent_region_streams_v1"
    group_id: str = ""
    random_stream_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProgramFailureCertificate:

    certificate_id: str
    maximum_hf_queries: int
    per_query_hf_failure_upper: float
    numerical_failure_upper: float
    scalar_failure_fallback: float | None = None

    def probability_upper(self):
        if (not self.certificate_id or not isinstance(self.maximum_hf_queries,(int,np.integer))
            or isinstance(self.maximum_hf_queries,bool) or self.maximum_hf_queries < 0):
            raise ValueError("故障证书须标明来源及完整图HF次数上界")
        if not all(math.isfinite(p) and 0 <= p <= 1 for p in (self.per_query_hf_failure_upper,self.numerical_failure_upper)):
            raise ValueError("故障概率界无效")
        if self.per_query_hf_failure_upper==0 and self.numerical_failure_upper==0:
            return 0.
        value=I(float(self.maximum_hf_queries),float(self.maximum_hf_queries))*self.per_query_hf_failure_upper+self.numerical_failure_upper
        return min(1.,value.hi)


@dataclass
class UniformProgramEnvelope:


    partition: ProposalPartition
    graph: DecisionGraph | None = None
    bank_nodes: Sequence[BankNode] = ()
    normalizer_keys: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    thresholds: tuple[float, ...] = ()
    optimization_banks: Sequence[UniformTiltBank] = ()
    optimization_thresholds: tuple[float, ...] = ()
    menu: tuple[int, ...] = (128,192,256,384,512,768,1024,1536,2048,3072,4096)
    max_proposals: int | None = None
    scalar_failure_fallback: float | None = None
    failure_certificate: ProgramFailureCertificate | None = None
    hf_queries_before_production: int = 768
    endpoint: str = "equal_budget"
    maximum_production_queries: int = 4096
    reachability_run_dir: str | None = None
    reachability_uniform_tree: dict | None = None
    calibration_contract: dict | None = None
    bound_run_calibration_config: dict | None = None
    layered_bank_thresholds: tuple[float, ...] | None = None
    layered_bank_specs: tuple[dict, ...] | None = None
    _reachability_report: dict | None = field(default=None, init=False, repr=False)

    @classmethod
    def paper(cls, partition, *, menu=(128,192,256,384,512,768,1024,1536,2048,3072,4096),
              max_proposals=None, scalar_failure_fallback=None, failure_certificate=None,
              endpoint="equal_budget",maximum_production_queries=4096,hf_queries_before_production=768,
              reachability_run_dir=None,reachability_uniform_tree=None,
              calibration_contract=None, bound_run_calibration_config=None,
              layered_bank_thresholds=None, layered_bank_specs=None):
        return cls(partition=partition, menu=tuple(menu), max_proposals=max_proposals,
                   scalar_failure_fallback=scalar_failure_fallback, failure_certificate=failure_certificate,
                   endpoint=endpoint,maximum_production_queries=maximum_production_queries,
                   hf_queries_before_production=hf_queries_before_production,
                   reachability_run_dir=reachability_run_dir,reachability_uniform_tree=reachability_uniform_tree,
                   calibration_contract=calibration_contract,
                   bound_run_calibration_config=bound_run_calibration_config,
                   layered_bank_thresholds=None if layered_bank_thresholds is None else tuple(float(x) for x in layered_bank_thresholds),
                   layered_bank_specs=None if layered_bank_specs is None else tuple(layered_bank_specs))

    def _normalizer_fields(self):
        self.graph.validate_full_scope()
        nodes = {node.name: node for node in self.bank_nodes}
        if len(nodes) != len(self.bank_nodes):
            raise ValueError("bank随机节点标识必须唯一")
        fields = {}
        for name, state in self.graph.terminals.items():
            if name not in self.normalizer_keys:
                raise ValueError("完整图每个终端都须绑定原始常数被积函数")
            for r, key in enumerate(self.normalizer_keys[name]):
                if key not in nodes:
                    raise ValueError(f"缺少完整图bank节点 {key}")
                computed = regional_law(self.partition, replace(state, normalizers=None), r).normalizer
                mean = computed.intersect(nodes[key].true_mean)
                if mean is None:
                    raise ValueError("原始分区积分与共同normalizer集合矛盾")
                fields[key] = mean if key not in fields else fields[key].intersect(mean)
                if fields[key] is None:
                    raise ValueError("同一normalizer不能在不同分支取不同真值")
        return nodes, fields

    def exact_states(self):
        if self.graph is None:
            return paper_all_state_envelope(self.menu, max_proposals=self.max_proposals,
                                           scalar_failure_fallback=self.scalar_failure_fallback)
        _, fields = self._normalizer_fields()
        return self.graph.reachable({key:value.log() for key,value in fields.items()})[0]

    def _graph_bound(self, epsilon, quantity, rt, kernel_budget):
        nodes, fields = self._normalizer_fields()
        actual_values, logs = {}, {}
        for key, value in fields.items():
            permitted = nodes[key].support
            if epsilon is not None:
                permitted = permitted.intersect(value*I(-epsilon, epsilon).exp())
            if permitted is None:
                raise ValueError("正常数误差事件与结构支持不相容")
            actual_values[key] = permitted
            logs[key] = permitted.log()
        actual_states, trace = self.graph.reachable(logs)
        exact_states = self.exact_states()
        results = []
        for actual in actual_states:
            keys = self.normalizer_keys[actual.name]
            state = replace(actual, normalizers=tuple(actual_values[key] for key in keys))
            results.append(all_state_effect_bound(self.partition, state, exact_states, quantity=quantity, rt=rt, kernel_budget=kernel_budget))
        if not results or any(result["status"] != "bounded" for result in results):
            return {"status":"unresolved", "reason":"uniform_graph_contains_undefined_branch", "states":results}
        return {"status":"bounded", "distance_upper":max(result["distance_upper"] for result in results),
                "actual_terminal_count":len(actual_states), "exact_terminal_count":len(exact_states),
                "actual_terminals":[state.name for state in actual_states], "trace":trace}

    def compile(self, *, quantity="population", rt=.59616, kernel_budget=200_000):
        if self.endpoint not in ("equal_budget","equal_precision"):
            raise ValueError("常数贡献终点必须明确为固定预算或n*")
        totality_report = None
        if self.graph is None and self.calibration_contract is not None and self.bound_run_calibration_config is not None:
            bind_mol = str(self.bound_run_calibration_config.get("molecule", ""))
            bind_phys = self.bound_run_calibration_config.get("physical") or {}
            ok_bind, bind_reason = verify_calibration_contract_run_binding(
                self.calibration_contract, bind_phys, molecule=bind_mol, expected_menu=self.menu,
            )
            if not ok_bind:
                return {
                    "status": "unresolved",
                    "reason": bind_reason,
                    "reason_category": "calibration_contract_run_binding_insufficient",
                    "domain_status": "unresolved",
                    "program_coverage": "defined_outputs_only",
                    "inference_eligible": False,
                }
        if self.graph is None and self.endpoint=="equal_precision":
            if self.calibration_contract is not None:
                totality_report = verify_equal_precision_totality(
                    self.partition, self.calibration_contract, menu=self.menu, rt=rt,
                )
                if totality_report.get("status") != "certified":
                    return {
                        "status": "unresolved",
                        "reason": totality_report.get("reason", "equal_precision_domain_unresolved"),
                        "reason_category": "calibration_contract_insufficient",
                        "comparison_scope": "calibration_contract_enclosure",
                        "domain_status": "unresolved",
                        "failure_reachability": "not_established",
                        "program_coverage": "defined_outputs_only",
                        "inference_eligible": False,
                        "totality_report": totality_report,
                    }
            else:
                if self._reachability_report is None:
                    if self.reachability_run_dir is None:
                        self._reachability_report={"status":"unresolved", "reason":"missing_native_run_binding",
                            "estimator_domain":{"status":"unresolved"}, "inference_eligible":False}
                    else:
                        from .reachability import verify_run_reachability
                        try:
                            self._reachability_report=verify_run_reachability(self.reachability_run_dir,
                                uniform_tree=self.reachability_uniform_tree)
                        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
                            self._reachability_report={"status":"unresolved", "reason":"native_inputs_unavailable_or_changed",
                                "detail":str(error), "estimator_domain":{"status":"unresolved"}, "inference_eligible":False}
                reachability=self._reachability_report
                if reachability.get("estimator_domain",{}).get("status")!="certified" or not reachability.get("inference_eligible"):
                    executed=reachability.get("producer")=="corrective_fusion.reachability.workflow.verify_run_reachability"
                    planning=reachability.get("stage_results",{}).get("calibration_and_exact_integral_planning",{})
                    conditional_refutation=(reachability.get("estimator_domain",{}).get("status")=="refuted_on_verified_conditional_X")
                    return {"status":"unresolved",
                            "reason":"equal_precision_domain_unresolved",
                            "reason_category":("verified_undefined_output_branch" if conditional_refutation
                                else "domain_unresolved" if executed else "native_inputs_insufficient"),
                            "comparison_scope":("conditional_enclosure"
                                if planning.get("exact_integral_planning_enclosures_completed",0)>0 else "input_unavailable"),
                            "domain_status":("refuted_on_verified_conditional_X" if conditional_refutation else "unresolved"),
                            "failure_reachability":"see_stage_witnesses" if reachability.get("failure_witnesses") else "not_established",
                            "program_coverage":"defined_outputs_only",
                            "inference_eligible":False, "reachability":reachability,
                            "required_scope":["all_X_and_bank_randomness", "actual_and_exact_integral_algorithms",
                                              "optimization_selection_quota_planning_and_all_stopping_looks"],
                            }
        failure = 0.
        if self.partition.scope != "exact_controlled_measure" or self.failure_certificate is not None:
            if self.failure_certificate is None:
                return {"status":"unresolved", "reason":"missing_full_program_HF_and_numerical_failure_definition"}
            failure = self.failure_certificate.probability_upper()
            maximum_production = max(self.menu) if self.graph is None else max(state.n_star for state in self.graph.terminals.values())
            required = self.hf_queries_before_production+max(self.maximum_production_queries,512,maximum_production)
            if self.hf_queries_before_production < 0 or self.failure_certificate.maximum_hf_queries < required:
                return {"status":"unresolved", "reason":"oracle_failure_certificate_does_not_cover_full_query_graph",
                        "required_query_bound":required}
            if failure > 0 and self.failure_certificate.scalar_failure_fallback is None:
                return {"status":"unresolved", "reason":"legal_HF_or_numerical_failure_leaves_output_undefined"}
            if failure > 0:

                return {"status":"unresolved", "reason":"nonzero_oracle_failure_needs_explicit_joint_fallback_kernel",
                        "failure_probability_upper":failure}
        if self.graph is None:

            if quantity != "population":
                return {"status":"unresolved", "reason":"free_energy_needs_uniform_positive_weight_and_failure_ranges"}
            if self.max_proposals is not None and self.scalar_failure_fallback is None:
                return {"status":"unresolved", "reason":"finite_cap_has_no_defined_scalar_fallback"}
            if self.scalar_failure_fallback is not None and not 0 <= self.scalar_failure_fallback <= 1:
                return {"status":"unresolved", "reason":"fallback_outside_population_support"}
            if self.layered_bank_thresholds is not None or self.layered_bank_specs is not None:
                if self.partition.scope != "certified_continuous_partition":
                    return {"status": "unresolved", "reason": "layered_raw_bank_requires_certified_continuous_partition"}
                if self.calibration_contract is None or not self.layered_bank_thresholds or not self.layered_bank_specs:
                    return {"status": "unresolved", "reason": "layered_raw_bank_certificate_incomplete"}
                if self.endpoint == "equal_budget":
                    totality_report = verify_equal_precision_totality(
                        self.partition, self.calibration_contract, menu=self.menu, rt=rt,
                    )
                    state_inv = bool(
                        float(self.calibration_contract.get("l1_radius", 2.0)) == 0.0
                        and tuple(sorted({int(k) for k in self.calibration_contract.get("quota_numerators", ())})) == (4,)
                        and totality_report.get("reason") not in (
                            "calibration_contract_contradicts_partition",
                            "calibration_contract_incomplete",
                            "calibration_contract_invalid_log_v_bounds",
                            "calibration_contract_invalid_quotas",
                            "calibration_contract_invalid_l1_radius",
                        )
                    )
                else:
                    state_inv = bool(totality_report and totality_report.get("state_invariance_proved"))
                if not state_inv:
                    return {
                        "status": "unresolved",
                        "reason": "layered_raw_bank_requires_proved_state_invariance",
                        "totality_report": totality_report,
                    }
                thresholds = tuple(float(x) for x in self.layered_bank_thresholds)
                if (not thresholds or any(not math.isfinite(x) or x <= 0 for x in thresholds)
                        or any(a >= b for a, b in zip(thresholds, thresholds[1:]))):
                    return {"status": "unresolved", "reason": "layered_raw_bank_invalid_thresholds"}
                specs_by_region = {}
                for spec in self.layered_bank_specs:
                    if not isinstance(spec, Mapping) or int(spec.get("region", -1)) not in (0, 1):
                        return {"status": "unresolved", "reason": "layered_raw_bank_invalid_region_specs"}
                    r_key = int(spec["region"])
                    if r_key in specs_by_region:
                        return {"status": "unresolved", "reason": "layered_raw_bank_duplicate_region_spec"}
                    if spec.get("covers_all_optimization_controls") is not True or not str(spec.get("certificate_id", "")).strip():
                        return {"status": "unresolved", "reason": "bank_range_only_conditional_on_observed_optimization_controls"}
                    sup = _positive(I(float(spec["support"][0]), float(spec["support"][1])), "layered_bank_support")
                    prf = tuple(int(p) for p in spec["prefixes"])
                    rnd = float(spec.get("absolute_roundoff", 0.0))
                    if (not prf or any(p < 2 for p in prf) or tuple(sorted(set(prf))) != prf
                            or not math.isfinite(rnd) or rnd < 0):
                        return {"status": "unresolved", "reason": "layered_raw_bank_invalid_prefixes_or_roundoff"}
                    specs_by_region[r_key] = {"support": sup, "prefixes": prf, "absolute_roundoff": rnd, "certificate_id": str(spec["certificate_id"])}
                if set(specs_by_region) != {0, 1}:
                    return {"status": "unresolved", "reason": "layered_raw_bank_missing_region_spec"}

                # Compute exact regional normalizers & global output range PURELY from bound ProposalPartition!
                ref_state = DeploymentState("route-b-base-ref", "base", (), 4, min(self.menu), alpha_radius=0.0)
                laws = [regional_law(self.partition, ref_state, r) for r in (0, 1)]
                for r in (0, 1):
                    if laws[r].normalizer.intersect(specs_by_region[r]["support"]) is None:
                        return {"status": "unresolved", "reason": "layered_raw_bank_support_contradicts_partition", "region": r}
                out_range = _output_range(laws[0].support, laws[1].support, quantity, rt)
                global_d = min(1.0, max((out_range - out_range).square().hi, 0.0))
                d_layers = [min(global_d, up((I(eps, eps).square() / 4).hi)) for eps in thresholds]
                d_layers.append(max(global_d, d_layers[-1]))
                q_layers = []
                for eps in thresholds:
                    terms = [
                        _bank_log_error_tail_from_spec(
                            laws[r].normalizer,
                            specs_by_region[r]["support"],
                            specs_by_region[r]["prefixes"],
                            specs_by_region[r]["absolute_roundoff"],
                            True,
                            eps,
                        )
                        for r in (0, 1)
                    ]
                    tot_q = math.fsum(terms)
                    q_layers.append(0.0 if tot_q == 0.0 else min(1.0, up(tot_q)))
                tail_corr = max(0.0, isum(_positive_part(I(b, b) - a) * q for a, b, q in zip(d_layers[:-1], d_layers[1:], q_layers)).hi)
                bd = min(global_d, (I(d_layers[0], d_layers[0]) + tail_corr).hi)
                if not math.isfinite(bd) or bd <= 0:
                    return {"status": "unresolved", "reason": "layered_raw_bank_nonpositive_B_D"}
                return {
                    "status": "bounded",
                    "B_D": bd,
                    "truncate_at": d_layers[0],
                    "tail_correction": tail_corr,
                    "distance_layers": d_layers,
                    "tail_probability_layers": q_layers,
                    "global_output_difference_bound": global_d,
                    "thresholds": list(thresholds),
                    "layered_bank_specs": [
                        {
                            "region": r,
                            "support": specs_by_region[r]["support"].to_list(),
                            "prefixes": list(specs_by_region[r]["prefixes"]),
                            "absolute_roundoff": specs_by_region[r]["absolute_roundoff"],
                            "certificate_id": specs_by_region[r]["certificate_id"],
                            "partition_normalizer": laws[r].normalizer.to_list(),
                        }
                        for r in (0, 1)
                    ],
                    "totality_report": totality_report,
                    "state_invariance_proved": True,
                    "scope": "paper_layered_raw_bank_total_contract",
                    "proof": "proved total domain & state invariance + pre-fixed layered BankNode.log_error_tail over continuous partition",
                    "quota_values": [4],
                    "nstar_values": list(self.menu),
                    "program_coverage": "verified_layered_total_contract",
                    "inference_eligible": True,
                }
            return {"status":"bounded", "B_D":1., "truncate_at":None, "tail_correction":0.,
                    "scope":"paper_full_l1_all_sources_all_quotas_all_nstar_and_branches",
                    "proof":"0≤p≤1 on every defined path; full source/solver/search changes retained",
                    "quota_values":list(range(1,8)), "nstar_values":list(self.menu),
                    "program_coverage":"verified_structural_superset", "inference_eligible":True}
        self.graph.validate_full_scope()
        if not self.thresholds or tuple(sorted(set(self.thresholds))) != self.thresholds:
            raise ValueError("精细全图界须预先给出递增的原始bank误差事件阈值")
        if self.optimization_banks and len(self.optimization_thresholds) != len(self.thresholds):
            raise ValueError("优化half-bank必须进入每层事件，不能被悄悄条件掉")
        if any(not node.covers_all_optimization_controls for node in self.bank_nodes):
            return {"status":"unresolved", "reason":"bank_range_only_conditional_on_observed_optimization_controls"}
        entire = self._graph_bound(None, quantity, rt, kernel_budget)
        if entire["status"] != "bounded":
            return entire
        layers, tails = [], []
        for j, epsilon in enumerate(self.thresholds):
            layer = self._graph_bound(epsilon, quantity, rt, kernel_budget)
            if layer["status"] != "bounded":
                return layer
            layers.append(layer)
            terms = [node.log_error_tail(epsilon) for node in self.bank_nodes]
            terms += [node.absolute_error_tail(self.optimization_thresholds[j]) for node in self.optimization_banks]
            total = math.fsum(terms)
            tails.append(0. if total == 0 else min(1., up(total)))
        values = list(np.maximum.accumulate([layer["distance_upper"] for layer in layers]))
        values.append(max(entire["distance_upper"], values[-1]))
        tail = isum(_positive_part(I(b,b)-a)*q for a,b,q in zip(values[:-1], values[1:], tails)).hi
        tail = max(0., tail)
        bd = (I(values[0], values[0])+tail).hi
        return {"status":"bounded", "B_D":bd, "truncate_at":values[0], "tail_correction":tail,
                "scope":self.graph.coverage, "program_certificate_id":self.graph.certificate_id,
                "distance_layers":values, "tail_probability_layers":tails, "layers":layers,
                "full_graph":entire, "proof":"nested full-program events; unprocessed tail pays all-state difference bound",
                "program_coverage":"external_graph", "inference_eligible":False,
                "uniform_bound_requirement":"fixed_outside_five_groups_and_valid_for_all_X_and_B; data_selected_B_D_needs_joint_inversion",
                "required_evidence":["complete_program_coverage","uniform_range_validity_and_pre_group_fixing"]}


def group_from_raw_banks(partition, graph, banks, normalizer_keys, *, selected_prefix=None,
                         group_id="", random_stream_ids=()):

    graph.validate_full_scope()
    means = {}
    for node in banks:
        prefix = max(n for n in node.prefixes if n<=len(node.values)) if selected_prefix is None else selected_prefix[node.name]
        if prefix not in node.prefixes or prefix>len(node.values):
            raise ValueError("随机停止只能选择预定且实际存在的look")
        means[node.name] = math.fsum(node.values[:prefix].tolist())/prefix
    actual = graph.point_state(means)
    actual = replace(actual, normalizers=tuple(means[key] for key in normalizer_keys[actual.name]))
    envelope = UniformProgramEnvelope(partition, graph, banks, normalizer_keys, thresholds=(.001,))
    exact = envelope.exact_states()
    return ConstantEffectGroup(partition, actual, exact, banks,
                               graph_scope="full_finite_program",group_id=group_id,
                               random_stream_ids=tuple(random_stream_ids))


def certify_constant_effect(groups: Sequence[ConstantEffectGroup], *, uniform_program: UniformProgramEnvelope | None = None,
                            quantity="population", rt=.59616, delta=Fraction(1,360), kernel_budget=200_000):

    if len(groups) != 5:
        return {"status": "undecided", "reason": "requires_five_complete_independent_groups"}
    identifiers=[group.group_id for group in groups]
    streams=[stream for group in groups for stream in set(group.random_stream_ids)]
    if (not all(identifiers) or len(set(identifiers))!=5 or any(not group.random_stream_ids for group in groups)
        or not all(streams) or len(streams)!=len(set(streams))):
        return {"status":"undecided", "reason":"group_or_random_stream_independence_not_established"}
    if uniform_program is None:
        uniform_program = UniformProgramEnvelope.paper(groups[0].partition,
            max_proposals=groups[0].actual.max_proposals,
            scalar_failure_fallback=groups[0].actual.scalar_failure_fallback)
    uniform = uniform_program.compile(quantity=quantity, rt=rt, kernel_budget=kernel_budget)
    if uniform["status"] != "bounded":
        result = {**uniform, "status":"undecided", "uniform_program":uniform}
        if uniform_program.endpoint == "equal_precision":
            result.update(observed_nstar_status="all_frozen",
                          observed_nstar=[group.actual.n_star for group in groups])
        return result
    distances, variances, reports = [], [], []
    for group in groups:
        if group.graph_scope not in ("full_finite_program", "paper_all_admissible"):
            return {"status": "undecided", "reason": "optimization_or_selection_constant_nodes_not_covered"}
        if group.coupling_scheme != "independent_region_streams_v1":
            return {"status":"undecided", "reason":"actual_production_stream_does_not_match_joint_kernel"}
        outer = uniform_program.partition
        if (group.partition.region.shape != outer.region.shape or not np.array_equal(group.partition.region, outer.region)
            or np.any(group.partition.probability[:,0] < outer.probability[:,0])
            or np.any(group.partition.probability[:,1] > outer.probability[:,1])
            or np.any(group.partition.log_target_over_pre[:,0] < outer.log_target_over_pre[:,0])
            or np.any(group.partition.log_target_over_pre[:,1] > outer.log_target_over_pre[:,1])):
            return {"status":"undecided", "reason":"uniform_primitive_partition_does_not_cover_group"}
        if uniform_program.graph is not None:
            for family, values in group.partition.features.items():
                if family not in outer.features:
                    return {"status":"undecided", "reason":"uniform_feature_partition_does_not_cover_group"}
                registered_features=np.asarray(outer.features[family])
                values=np.asarray(values)
                if (values.shape!=registered_features.shape or np.any(values[...,0]<registered_features[...,0])
                    or np.any(values[...,1]>registered_features[...,1])):
                    return {"status":"undecided", "reason":"uniform_feature_partition_does_not_cover_group"}
        if quantity == "population" and group.actual.scalar_failure_fallback is not None and not 0 <= group.actual.scalar_failure_fallback <= 1:
            return {"status":"undecided", "reason":"fallback_outside_uniform_population_support"}
        if uniform_program.graph is not None:
            templates = uniform_program.graph.terminals
            actual = group.actual
            if actual.name not in templates:
                return {"status":"undecided", "reason":"actual_state_not_in_uniform_computation_graph"}
            template = templates[actual.name]
            fields = ("family","alpha","quota_k","n_star","alpha_radius","max_proposals","scalar_failure_fallback")
            if any(getattr(actual,name)!=getattr(template,name) for name in fields):
                return {"status":"undecided", "reason":"actual_state_changed_outside_uniform_computation_graph"}
            registered = {node.name:node for node in uniform_program.bank_nodes}
            local = {node.name:node for node in group.bank_nodes}
            if set(local)!=set(registered):
                return {"status":"undecided", "reason":"group_bank_nodes_do_not_match_uniform_program"}
            for key,node in local.items():
                permitted = registered[key]
                if (not node.support.subset(permitted.support) or not node.true_mean.subset(permitted.true_mean)
                    or node.prefixes!=permitted.prefixes or node.absolute_roundoff>permitted.absolute_roundoff
                    or not node.covers_all_optimization_controls):
                    return {"status":"undecided", "reason":"uniform_bank_process_does_not_cover_group", "node":key}
            if actual.normalizers is None:
                return {"status":"undecided", "reason":"actual_constants_missing_from_raw_bank_run"}
            for r,key in enumerate(uniform_program.normalizer_keys[actual.name]):
                node=local[key]
                if not any(abs(float(actual.normalizers[r])-math.fsum(node.values[:n].tolist())/n)<=node.arithmetic_error(n) for n in node.prefixes if n<=len(node.values)):
                    return {"status":"undecided", "reason":"actual_constant_not_computed_from_registered_raw_prefix"}
        else:
            if group.actual.n_star not in uniform_program.menu:
                return {"status":"undecided", "reason":"actual_nstar_outside_uniform_paper_menu"}
            if (group.actual.max_proposals!=uniform_program.max_proposals or
                group.actual.scalar_failure_fallback!=uniform_program.scalar_failure_fallback):
                return {"status":"undecided", "reason":"exact_integral_state_changed_failure_or_sampling_protocol"}
            if uniform.get("program_coverage") == "verified_layered_total_contract":
                contract = uniform_program.calibration_contract or {}
                allowed_quotas = {int(k) for k in contract.get("quota_numerators", ())}
                alpha_l1 = sum((Fraction.from_float(abs(float(v))) for v in group.actual.alpha), Fraction(0))
                if alpha_l1 > Fraction.from_float(float(contract.get("l1_radius", 0.0))) or group.actual.quota_k not in allowed_quotas:
                    return {"status": "undecided", "reason": "actual_state_violates_calibration_contract"}
                if len(group.bank_nodes) != 2 or group.actual.normalizers is None:
                    return {"status": "undecided", "reason": "layered_total_contract_requires_two_regional_raw_banks"}
                layered_specs = {int(s["region"]): s for s in uniform["layered_bank_specs"]}
                for r in (0, 1):
                    node = group.bank_nodes[r]
                    spec = layered_specs[r]
                    perm_sup = I(*spec["support"])
                    part_norm = I(*spec["partition_normalizer"])
                    if (not node.support.subset(perm_sup)
                            or node.prefixes != tuple(int(p) for p in spec["prefixes"])
                            or node.absolute_roundoff > float(spec["absolute_roundoff"])
                            or not node.covers_all_optimization_controls
                            or node.true_mean.intersect(part_norm) is None):
                        return {"status": "undecided", "reason": "uniform_bank_process_does_not_cover_group", "region": r}
                    if not any(abs(float(group.actual.normalizers[r]) - math.fsum(node.values[:n].tolist()) / n) <= node.arithmetic_error(n)
                               for n in node.prefixes if n <= len(node.values)):
                        return {"status": "undecided", "reason": "actual_constant_not_computed_from_registered_raw_prefix", "region": r}

        states = (
            [replace(group.actual, normalizers=None)]
            if uniform.get("program_coverage") == "verified_layered_total_contract"
            else uniform_program.exact_states()
        )
        global_bound = all_state_effect_bound(group.partition, group.actual, states,
                                             quantity=quantity, rt=rt, kernel_budget=kernel_budget)
        if global_bound["status"] != "bounded":
            return {"status": "undecided", "reason": global_bound["reason"], "groups": reports+[global_bound]}

        d, v = global_bound["distance_upper"], global_bound["variance_lower"]
        report = {"raw_conditional_distance_upper": d, "conditional_variance_lower": v,
                  "actual_state": group.actual.name, "all_reachable": global_bound,
                  "banks": {node.name: node.observed_errors() for node in group.bank_nodes},
                  "stopped_bank_log_error_upper":{node.name:node.stopped_squared_log_error_upper() for node in group.bank_nodes}}
        if group.nested_state_sets:
            raise ValueError("不接受调用者自行枚举good-event状态；须由统一完整图传播生成")
        truncated = d if uniform["truncate_at"] is None else min(d, uniform["truncate_at"])+uniform["tail_correction"]

        distance = min(up(truncated), uniform["B_D"])
        report.update(branch_change_tail=uniform["tail_correction"], truncated_distance_upper=distance)
        distances.append(distance)
        variances.append(max(0., down(v)))
        reports.append(report)
    if not all(value > 0 for value in variances):
        gate = {"status":"undecided", "reason":"primitive_partition_does_not_separate_positive_V0"}
    else:
        gate = constant_variance_gate(distances, variances, uniform["B_D"], delta)
    statistical_status=gate["status"]
    controlled=(any(g.partition.scope=="exact_controlled_measure" for g in groups)
                or (uniform_program.graph is not None and uniform_program.graph.coverage=="complete_controlled_program"))
    if statistical_status=="pass" and not uniform.get("inference_eligible",False) and not controlled:
        gate={**gate,"status":"conditional_pass","reason":"graph_coverage_unresolved"}
    return {**gate, "statistical_status":statistical_status,
            "inference_eligible":bool(uniform.get("inference_eligible",False) and not controlled),
            "program_coverage":uniform["program_coverage"],
            "computed_group_distances_upper":distances, "computed_group_variances_lower":variances,
            "B_D":uniform["B_D"], "groups":reports, "uniform_program":uniform,
            "uses_exported_summary_arrays":False,
            "scope":"controlled_verification" if controlled else "formal_primitive_certificates"}


def load_constant_effect_request(path):

    import json
    from pathlib import Path

    path=Path(path).resolve()
    request=json.loads(path.read_text(encoding="utf-8"))
    if request.get("schema")!="corrective_fusion.constant-effect.v2":
        raise ValueError("常数贡献请求schema不匹配")
    forbidden={"distances_upper","variances_lower","B_D","distance_bound","variance_lower"}
    if forbidden.intersection(request):
        raise ValueError("不能把待计算统计结论作为常数贡献输入")
    bound_run_cal_cfg = None
    if request.get("binding",{}).get("run_dir"):
        bound_run=Path(request["binding"]["run_dir"])
        run_ctx = json.loads((bound_run/"run.json").read_text(encoding="utf-8"))["config"]
        original=run_ctx["config"]
        if request.get("primitive_input_identity")!=constant_effect_input_identity(bound_run):
            raise ValueError("primitive分区绑定的domain/flow/target与当前run不一致")
        cap=original["limits"]["max_rejection_proposals"]
        if request["uniform_program"].get("max_proposals")!=cap or request["uniform_program"].get("scalar_failure_fallback") is not None:
            raise ValueError("请求不能改变实际运行的采样上限或新增标量失败fallback")
        if any(entry["actual"].get("max_proposals")!=cap or entry["actual"].get("scalar_failure_fallback") is not None for entry in request["groups"]):
            raise ValueError("实际状态的失败协议与原运行不一致")
        bound_run_cal_cfg = {"molecule": run_ctx.get("molecule"), "physical": original.get("physical", {})}
        for entry in request["groups"]:
            if entry.get("feature_binding"):
                binding=entry["feature_binding"]
                if binding["identity"]!=constant_effect_feature_identity(bound_run,binding["group"],binding["candidate"]):
                    raise ValueError("primitive特征分区的字典或来源身份发生变化")

    def array(value):
        if isinstance(value,dict) and "paths" in value:
            arrays=[]
            for name in value["paths"]:
                entry={"path":name}
                if "column" in value:
                    entry["column"]=value["column"]
                arrays.append(array(entry))
            if not arrays:
                raise ValueError("原始T分块列表不能为空")
            return np.concatenate(arrays)
        if isinstance(value,dict) and "path" in value:
            source=(path.parent/value["path"]).resolve()
            if source.suffix==".npz":
                with np.load(source,allow_pickle=False) as archive:
                    if "key" not in value:
                        raise ValueError("npz原始数组须指定key")
                    result=archive[value["key"]].copy()
            else:
                result=np.load(source,allow_pickle=False)
            if "column" in value:
                result=result[:,int(value["column"])]
            return result
        return np.asarray(value)

    def partition(record):
        return ProposalPartition(array(record["probability"]),array(record["region"]),array(record["log_target_over_pre"]),
            {key:array(value) for key,value in record["features"].items()},record["certificate_id"],record["scope"])

    def bank(record):
        if forbidden.intersection(record):
            raise ValueError("bank输入只能是原始T行和独立原始范围")
        coverage=record.get("covers_all_optimization_controls",False)
        if not isinstance(coverage,bool):
            raise ValueError("不能把字符串当作已认证的控制范围")
        return BankNode(record["name"],array(record["values"]),I(*record["true_mean"]),I(*record["support"]),
                        tuple(record["prefixes"]),record["certificate_id"],
                        coverage,float(record.get("absolute_roundoff",0.)))

    base=partition(request["partition"])
    mode=request["uniform_program"]["mode"]
    configuration=request["uniform_program"]
    groups=[]
    for entry in request["groups"]:
        if forbidden.intersection(entry) or "normalizers" in entry["actual"]:
            raise ValueError("实际normalizer须由原始bank前缀重算，不能输入统计汇总")
        banks=[bank(item) for item in entry["banks"]]
        lookup={item.name:item for item in banks}
        means={}
        for key in entry["normalizer_keys"]:
            selected=int(entry["selected_prefixes"][key])
            if selected not in lookup[key].prefixes or selected>len(lookup[key].values):
                raise ValueError("请求的停止前缀未登记")
            means[key]=math.fsum(lookup[key].values[:selected].tolist())/selected
        if entry.get("actual_constant_record"):
            binding=entry["actual_constant_record"]
            stored=json.loads((path.parent/binding["path"]).resolve().read_text(encoding="utf-8"))
            stored_certificate=stored["certificates"][binding["candidate"]]
            if binding.get("stage_path"):
                stage=json.loads((path.parent/binding["stage_path"]).resolve().read_text(encoding="utf-8"))
                stop=stage["method_stops"][binding["method"]]
                expected_look=len(stage["looks"])-1 if stop is None else stop
                if expected_look!=binding["stopping_look"]:
                    raise ValueError("实际生产常数的停止记录发生变化")
                stage_certificate=(stage["certificates"][binding["candidate"]] if stop is None
                                   else stage["looks"][stop]["certificates"][binding["candidate"]])
                if stage_certificate!=stored_certificate:
                    raise ValueError("生产stage常数与原始bank look发生漂移")
            points=stored_certificate["estimates"]
            for key,point in zip(entry["normalizer_keys"],points):
                if abs(float(point)-means[key])>lookup[key].arithmetic_error(int(entry["selected_prefixes"][key])):
                    raise ValueError("实际常数记录与原始T前缀不一致")
                means[key]=float(point)
        actual_record=dict(entry["actual"])
        actual_record["alpha"]=tuple(actual_record["alpha"])
        actual=DeploymentState(**actual_record,normalizers=tuple(means[key] for key in entry["normalizer_keys"]))
        groups.append(ConstantEffectGroup(base,actual,(),banks,graph_scope="paper_all_admissible" if mode=="paper_all_admissible" else "full_finite_program",
            group_id=entry["group_id"],random_stream_ids=tuple(entry["random_stream_ids"]),coupling_scheme=entry["coupling_scheme"]))
    failure=ProgramFailureCertificate(**configuration["failure_certificate"]) if configuration.get("failure_certificate") else None
    if mode=="paper_all_admissible":
        layered_cert = configuration.get("layered_raw_bank_certificate") or {}
        uniform=UniformProgramEnvelope.paper(base,menu=tuple(configuration.get("menu",UniformProgramEnvelope.__dataclass_fields__["menu"].default)),
            max_proposals=configuration.get("max_proposals"),scalar_failure_fallback=configuration.get("scalar_failure_fallback"),failure_certificate=failure,
            endpoint=configuration.get("endpoint","equal_budget"),maximum_production_queries=int(configuration.get("maximum_production_queries",4096)),
            hf_queries_before_production=int(configuration.get("hf_queries_before_production",768)),
            reachability_run_dir=request.get("binding",{}).get("run_dir"),
            reachability_uniform_tree=configuration.get("reachability_uniform_tree"),
            calibration_contract=configuration.get("calibration_contract"),
            bound_run_calibration_config=bound_run_cal_cfg,
            layered_bank_thresholds=layered_cert.get("thresholds") if isinstance(layered_cert, Mapping) else None,
            layered_bank_specs=layered_cert.get("bank_specs") if isinstance(layered_cert, Mapping) else None)
    elif mode=="declared_complete_graph":
        graph_record=configuration["graph"]
        graph=DecisionGraph({name:NormalizerDecision(**node) for name,node in graph_record["nodes"].items()},
            {name:DeploymentState(**{**state,"alpha":tuple(state["alpha"])}) for name,state in graph_record["terminals"].items()},
            graph_record["root"],graph_record["coverage"],tuple(graph_record["covered_stages"]),graph_record["certificate_id"])
        uniform=UniformProgramEnvelope(base,graph,[bank(node) for node in configuration["uniform_bank_nodes"]],
            {name:tuple(keys) for name,keys in configuration["normalizer_keys"].items()},tuple(configuration["thresholds"]),
            tuple(UniformTiltBank(**node) for node in configuration.get("optimization_banks",())),
            tuple(configuration.get("optimization_thresholds",())),failure_certificate=failure)
    else:
        raise ValueError("未知常数贡献全图模式")
    return groups,uniform,{"quantity":request.get("quantity","population"),"rt":float(request.get("rt",.59616)),
                          "kernel_budget":int(request.get("kernel_budget",200_000))}


def run_constant_effect_request(path,output_path=None):
    import json
    from pathlib import Path
    from .runtime import atomic_json
    source=Path(path).resolve()
    calculation_inputs=constant_effect_artifact_identity(source)
    request=json.loads(source.read_text(encoding="utf-8"))
    groups,program,options=load_constant_effect_request(source)
    binding=request.get("binding")
    identity=(constant_effect_input_identity(binding["run_dir"])
              if isinstance(binding,dict) and binding.get("run_dir") else None)
    result=certify_constant_effect(groups,uniform_program=program,**options)
    if json.loads(source.read_text(encoding="utf-8"))!=request:
        raise ValueError("常数贡献计算期间请求发生变化，不能发布旧输入的结果")
    if identity is not None and constant_effect_input_identity(binding["run_dir"])!=identity:
        raise ValueError("常数贡献计算期间run输入身份发生变化，不能发布错绑结果")
    if constant_effect_artifact_identity(source)!=calculation_inputs:
        raise ValueError("常数贡献计算期间原始bank或冻结状态发生变化，不能发布错绑结果")
    result.update(schema="corrective_fusion.constant-effect.result.v2",
                  producer="corrective_fusion.constant_effect.run_constant_effect_request",
                  request_path=str(source),group_ids=[group.group_id for group in groups],
                  quantity=options["quantity"],rt=options["rt"])
    result["calculation_input_identity"]=calculation_inputs
    if isinstance(binding,dict):
        result["binding"]=binding
    if identity is not None:
        result["input_identity"]=identity
    try:
        distances=np.asarray(result["computed_group_distances_upper"],float)
        variances=np.asarray(result["computed_group_variances_lower"],float)
        bound=float(result["B_D"])
        rows=result["groups"]
        complete=(distances.shape==(5,) and variances.shape==(5,) and len(rows)==5
                  and np.isfinite(distances).all() and np.isfinite(variances).all()
                  and math.isfinite(bound) and bound>0 and np.all((distances>=0)&(distances<=bound))
                  and np.all(variances>=0)
                  and all("raw_conditional_distance_upper" in row and "conditional_variance_lower" in row for row in rows))
    except (KeyError,TypeError,ValueError):
        complete=False
    valid_binding=(identity is not None and binding.get("method") in ("ss","mv")
                   and binding.get("endpoint") in ("equal_budget","equal_precision"))
    formal_inputs=(all(group.partition.scope=="certified_continuous_partition" for group in groups)
                   and not (program.graph is not None and program.graph.coverage=="complete_controlled_program"))
    eligible=bool(result.get("inference_eligible",False) and complete and valid_binding and formal_inputs
                  and result.get("scope")=="formal_primitive_certificates"
                  and result.get("uses_exported_summary_arrays") is False)
    result["complete_raw_calculation"]=bool(complete)
    result["inference_eligible"]=eligible
    result["panel_consumable"]=eligible
    if output_path is not None:
        atomic_json(output_path,result)
    return result


def constant_effect_artifact_identity(path):

    import hashlib
    import json
    from pathlib import Path

    source=Path(path).resolve()
    request=json.loads(source.read_text(encoding="utf-8"))
    paths={source}
    def visit(value):
        if isinstance(value,dict):
            if "path" in value and isinstance(value["path"],str):
                paths.add((source.parent/value["path"]).resolve())
            for name in value.get("paths",[]):
                paths.add((source.parent/name).resolve())
            for child in value.values():
                visit(child)
        elif isinstance(value,list):
            for child in value:
                visit(child)
    visit(request)
    binding=request.get("binding",{})
    runtime_config=None
    if binding.get("run_dir"):
        run=Path(binding["run_dir"]).resolve()
        runtime_config=json.loads((run/"run.json").read_text(encoding="utf-8"))["config"]
        for group in range(len(request.get("groups",[]))):
            paths.update(run/"stages"/f"g{group}-{name}.json" for name in
                         ("freeze","adoption","production-protocol","production-constants"))
            paths.add(run/f"g{group}"/"banks"/"context.json")
            paths.update(run/f"g{group}"/"banks"/"production_bank-0"/name for name in
                         ("candidates.json","controls.json"))
            if request.get("uniform_program",{}).get("endpoint")=="equal_precision":
                for name in ("calibration.npz","dictionary.json","interior_boxes.json",
                             "banks/calibration-partition.json"):
                    artifact=run/f"g{group}"/name
                    if artifact.is_file():
                        paths.add(artifact)
    artifacts={}
    if runtime_config is not None:
        artifacts[str(run/"run.json")+"#config"]=hashlib.sha256(
            json.dumps(runtime_config,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")).hexdigest()
    for item in sorted(paths):
        digest=hashlib.sha256()
        with item.open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):
                digest.update(block)
        artifacts[str(item)]=digest.hexdigest()
    return artifacts


def constant_effect_input_identity(run_dir):

    import json
    from pathlib import Path
    folder=Path(run_dir).resolve()
    context=json.loads((folder/"run.json").read_text(encoding="utf-8"))["config"]
    anchor=folder/"queries"/"energy_anchor.json"
    return {"molecule":context.get("molecule"),"domain":context.get("domain"),"flow":context.get("flow"),
            "target_identity":context.get("target_identity"),
            "energy_anchor":json.loads(anchor.read_text(encoding="utf-8")) if anchor.is_file() else None}


def constant_effect_feature_identity(run_dir,group,candidate):
    import json
    from pathlib import Path
    folder=Path(run_dir).resolve()
    dictionary=folder/f"g{int(group)}"/"dictionary.json"
    sources_path=folder/"queries"/"sources.json"
    sources=json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.is_file() else None
    if sources is not None:
        sources=[{**item,"files":[{key:value for key,value in file.items() if key not in ("bytes","mtime_ns")}
                                 for file in item.get("files",[])]} for item in sources]
    state=json.loads((folder/"stages"/f"g{int(group)}-freeze.json").read_text(encoding="utf-8"))["candidates"][candidate]
    return {"dictionary":json.loads(dictionary.read_text(encoding="utf-8")) if dictionary.is_file() else None,
            "sources":sources,"candidate_features":{key:state[key] for key in ("source","beta_index","bandwidth_index","variant")}}


def prepare_constant_effect_request(run_dir,partition_file,method,endpoint="equal_budget",output=None):


    import json
    import re
    from pathlib import Path
    from .runtime import atomic_json

    run_dir,partition_file=Path(run_dir).resolve(),Path(partition_file).resolve()
    if method not in ("ss","mv") or endpoint not in ("equal_budget","equal_precision"):
        raise ValueError("常数贡献适配只接受ss/mv及固定512或n*终点")
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    manifest=read(run_dir/"run.json")
    context=manifest["config"]
    configuration=context["config"]
    settings=configuration["physical"]
    if settings.get("groups")!=5:
        return {"status":"undecided","reason":"requires_five_complete_independent_groups",
                "configured_groups":settings.get("groups")}
    primitive=read(partition_file)
    if {"B_D","distances_upper","variances_lower","distance_bound"}&set(primitive):
        raise ValueError("primitive文件不能包含待输出的常数贡献统计量")
    source_partition=primitive.get("partition",primitive)
    source_partition=json.loads(json.dumps(source_partition))
    expected_identity=constant_effect_input_identity(run_dir)
    if primitive.get("input_identity")!=expected_identity:
        return {"status":"undecided","reason":"primitive_partition_input_identity_missing_or_mismatched",
                "expected_input_identity":expected_identity}
    if source_partition.get("scope")!="exact_controlled_measure" and any(expected_identity[key] is None for key in ("domain","flow","target_identity")):
        return {"status":"undecided","reason":"run_scientific_identity_incomplete"}
    def bind_array(value):
        if isinstance(value,dict):
            value=dict(value)
            if "path" in value:
                value["path"]=str((partition_file.parent/value["path"]).resolve())
            if "paths" in value:
                value["paths"]=[str((partition_file.parent/name).resolve()) for name in value["paths"]]
        return value
    for field_name in ("probability","region","log_target_over_pre"):
        source_partition[field_name]=bind_array(source_partition[field_name])
    source_partition["features"]={name:bind_array(value) for name,value in source_partition.get("features",{}).items()}
    response_map=primitive.get("response_family_map",{})
    groups=[]
    for group in range(5):
        stage=run_dir/"stages"
        paths={name:stage/f"g{group}-{name}.json" for name in ("freeze","adoption","production-constants","production-protocol")}
        missing=[str(path) for path in paths.values() if not path.is_file()]
        if missing:
            return {"status":"undecided","reason":"missing_complete_raw_group_state","group":group,"missing":missing}
        protocol=read(paths["production-protocol"])
        if (protocol.get("scheme")!="independent_region_streams_v1" or protocol.get("region_channels")!=[0,1]
            or not protocol.get("paired_methods_share_within_region")):
            return {"status":"undecided","reason":"actual_production_stream_does_not_match_joint_kernel","group":group}
        frozen,adoption,production=read(paths["freeze"]),read(paths["adoption"]),read(paths["production-constants"])
        chosen=adoption["baseline" if method=="ss" else "multiview"]
        candidate=frozen["candidates"][chosen]
        if not frozen.get("frozen_before_validation") or candidate.get("status")!="ok":
            return {"status":"undecided","reason":"candidate_not_frozen_before_validation","group":group}
        count=settings["production"] if endpoint=="equal_budget" else candidate.get("n_star")
        exact_norm=sum((Fraction.from_float(abs(float(value))) for value in candidate["alpha"]),Fraction(0))
        if exact_norm>2:
            return {"status":"undecided","reason":"stored_alpha_outside_exact_L1_ball","group":group,
                    "action":"在校准阶段处理数值投影，保持冻结系数不变"}
        if count is None:
            return {"status":"undecided","reason":"no_nstar_frozen_on_calibration","group":group,
                    "reason_category":"observed_algorithm_outcome","observed_nstar_status":"missing"}
        bank_dir=run_dir/f"g{group}"/"banks"
        required_bank=[bank_dir/"context.json",bank_dir/"production_bank-0"/"candidates.json",bank_dir/"production_bank-0"/"controls.json"]
        if any(not item.is_file() for item in required_bank):
            return {"status":"undecided","reason":"raw_bank_metadata_missing","group":group,
                    "missing":[str(item) for item in required_bank if not item.is_file()]}
        bank_context=read(bank_dir/"context.json")
        if (bank_context.get("group")!=group or bank_context.get("seed")!=configuration["seed"]
            or protocol.get("seed")!=configuration["seed"] or protocol.get("group")!=group
            or protocol.get("molecule_code")!=bank_context.get("molecule")):
            return {"status":"undecided","reason":"raw_group_random_stream_identity_mismatch","group":group}
        role=bank_dir/"production_bank-0"
        candidates=read(role/"candidates.json")
        binding=next((value for value in candidates if value["name"]==chosen),None)
        if binding is None or any(binding[key]!=candidate[key] for key in ("alpha","source","beta_index","bandwidth_index","variant")):
            return {"status":"undecided","reason":"production_bank_candidate_binding_changed","group":group}
        stopped=production.get("method_stops",{}).get(method)
        look=len(production["looks"])-1 if stopped is None else stopped
        if not 0<=look<len(production["looks"]):
            return {"status":"undecided","reason":"invalid_recorded_bank_stopping_look","group":group}
        record=production["looks"][look]
        if not (role/f"look-{look}.json").is_file():
            return {"status":"undecided","reason":"recorded_stopping_look_artifact_missing","group":group}
        certificate=record["certificates"][chosen]
        bank_look=read(role/f"look-{look}.json")
        if certificate!=bank_look["certificates"][chosen] or (stopped is None and production["certificates"][chosen]!=certificate):
            return {"status":"undecided","reason":"production_stage_and_raw_bank_look_drift","group":group}
        if certificate.get("status")!="ok":
            return {"status":"undecided","reason":"normalizer_joint_set_flagged_incompatible","group":group}
        selected_count=int(record["certificate_pairs"])
        first_proposals=int(bank_context["settings"]["looks"][0])
        cert_start=first_proposals//4
        prefixes=[int(value)//2-cert_start for value in bank_context["settings"]["looks"]]
        if selected_count!=prefixes[look]:
            return {"status":"undecided","reason":"T_pair_count_does_not_match_frozen_bank_partition","group":group}
        chunks=[]
        for path in (role/"certificate").glob(f"{chosen}-*.npy"):
            match=re.fullmatch(re.escape(chosen)+r"-(\d+)-(\d+)\.npy",path.name)
            if match:
                chunks.append((int(match[1]),int(match[2]),path))
        chunks.sort()
        expected=cert_start
        raw_paths=[]
        for start,stop,path in chunks:
            if start!=expected or stop<=start:
                return {"status":"undecided","reason":"raw_T_chunks_overlap_or_have_gaps","group":group}
            try:
                values=np.load(path,allow_pickle=False,mmap_mode="r")
            except (OSError,ValueError):
                return {"status":"undecided","reason":"raw_T_chunk_unreadable","group":group,"path":str(path)}
            if values.shape!=(stop-start,2):
                return {"status":"undecided","reason":"raw_T_chunk_shape_mismatch","group":group}
            raw_paths.append(str(path));expected=stop
        if expected-cert_start<selected_count:
            return {"status":"undecided","reason":"raw_T_prefix_missing","group":group}
        controls=read(role/"controls.json")["controls"][chosen]
        support=np.asarray(certificate["structural_support"],float)
        numerical=np.asarray(controls["floor_error"],float)
        names=[f"g{group}/production/{chosen}/R{region}" for region in (0,1)]
        banks=[]
        for region,name in enumerate(names):
            bounds=certificate["intervals"][region]
            if float(bounds["low"])<=0:
                return {"status":"undecided","reason":"normalizer_joint_set_has_no_positive_lower_bound","group":group}
            banks.append({"name":name,"values":{"paths":raw_paths,"column":region},
                "true_mean":[float(bounds["low"]),float(bounds["high"])],
                "support":[float(np.nextafter(support[0,region]-numerical[region],0.)),float(np.nextafter(support[1,region]+numerical[region],np.inf))],
                "prefixes":prefixes,"certificate_id":f"{role}/controls.json:uniform_control_support",
                "covers_all_optimization_controls":True,"absolute_roundoff":float(numerical[region])})
        family=response_map.get(f"g{group}/{chosen}",f"g{group}/{chosen}")
        feature_binding=None
        if family in source_partition["features"]:
            identity=constant_effect_feature_identity(run_dir,group,chosen)
            if primitive.get("feature_input_identity",{}).get(f"g{group}/{chosen}")!=identity:
                return {"status":"undecided","reason":"primitive_feature_partition_input_identity_missing_or_mismatched",
                        "group":group,"candidate":chosen,"expected_feature_input_identity":identity}
            if source_partition.get("scope")!="exact_controlled_measure" and (identity["dictionary"] is None or identity["sources"] is None):
                return {"status":"undecided","reason":"feature_partition_owning_sources_missing","group":group}
            feature_binding={"group":group,"candidate":chosen,"identity":identity}
        actual={"name":f"g{group}/{chosen}","family":family,"alpha":candidate["alpha"],
                "quota_k":candidate["k"],"n_star":count,
                "max_proposals":configuration["limits"]["max_rejection_proposals"],"scalar_failure_fallback":None}
        if family not in source_partition["features"]:
            radius=float(exact_norm)
            if Fraction.from_float(radius)<exact_norm:
                radius=float(np.nextafter(radius,np.inf))
            actual["alpha_radius"]=radius
        streams=[f"PCG64DXSM/{configuration['seed']}/{bank_context['molecule']}/{group}/{role_name}/0"
                 for role_name in ("dictionary","calibration_bank","validation_bank","production_bank","calibration","validation")]
        groups.append({"group_id":f"{context['molecule']}/g{group}","random_stream_ids":streams,
            "coupling_scheme":protocol["scheme"],"actual":actual,"banks":banks,"normalizer_keys":names,
            "selected_prefixes":{name:selected_count for name in names},
            "actual_constant_record":{"path":str(role/f"look-{look}.json"),"candidate":chosen,
                                      "stage_path":str(paths["production-constants"]),"method":method,"stopping_look":look},
            "feature_binding":feature_binding})
    menu=[settings["production"]] if endpoint=="equal_budget" else settings["n_star_menu"]
    if primitive.get("calibration_contract") is not None:
        ok_bind, bind_reason = verify_calibration_contract_run_binding(
            primitive["calibration_contract"], settings,
            molecule=str(context.get("molecule", "")), expected_menu=menu,
        )
        if not ok_bind:
            return {"status": "undecided", "reason": bind_reason, "endpoint": endpoint}
    failure=primitive.get("program_failure_certificate")
    if failure and failure.get("scalar_failure_fallback") is not None:
        raise ValueError("原程序没有标量失败fallback，primitive请求不能新增")
    uniform_cfg = {
        "mode":"paper_all_admissible","menu":menu,
        "max_proposals":configuration["limits"]["max_rejection_proposals"],"scalar_failure_fallback":None,
        "failure_certificate":failure,"endpoint":endpoint,
        "reachability_uniform_tree":primitive.get("reachability_uniform_tree"),
        "maximum_production_queries":max(settings["production"],*settings["n_star_menu"]),
        "hf_queries_before_production":settings["calibration"]+settings["validation"],
    }
    if primitive.get("calibration_contract") is not None:
        uniform_cfg["calibration_contract"] = primitive["calibration_contract"]
    if primitive.get("layered_raw_bank_certificate") is not None:
        uniform_cfg["layered_raw_bank_certificate"] = primitive["layered_raw_bank_certificate"]
    request={"schema":"corrective_fusion.constant-effect.v2","quantity":"population","rt":configuration["rt_kcal_mol"],
             "partition":source_partition,"groups":groups,
             "primitive_input_identity":expected_identity,
             "uniform_program":uniform_cfg,
             "binding":{"run_dir":str(run_dir),"method":method,"endpoint":endpoint,
                 "source":"actual_frozen_states_and_raw_T_chunks","full_program_source_changes":"covered_by_full_L1_superset"}}
    destination=Path(output).resolve() if output else run_dir/f"constant-effect-{method}-{endpoint}.request.json"
    if destination.exists() and read(destination)!=request:
        raise FileExistsError("已有常数贡献请求绑定不同运行，不覆盖")
    if not destination.exists():
        atomic_json(destination,request)
    return {"status":"prepared","request_path":str(destination),"groups":5,"method":method,"endpoint":endpoint,
            "program_coverage":("defined_outputs_only" if endpoint=="equal_precision"
                                   else "verified_structural_superset"),"scalar_failure_fallback":None}
