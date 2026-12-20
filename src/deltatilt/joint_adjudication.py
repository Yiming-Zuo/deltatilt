from __future__ import annotations

import heapq
import math
from typing import Callable

import mpmath as mp
import numpy as np

from .physical.inference import stratified_risk
from .physical.statistics import _IV_LOCK
from .runtime import json_value

PAPER_MOLECULES = ("F1", "F2", "F3", "F4")
METHODS = ("ss", "delta")

FROZEN_THRESHOLDS = {
    "risk_ratio": 0.8,
    "mse512_ratio": 1.0,
    "equal_precision_cost": 1.0,
    "population_mse_star": 0.0004,
    "free_energy_bias_star": 0.05,
    "expected_halfwidth": 0.15,
}

FROZEN_ERROR_ALLOCATION = {
    "constants": 1.0 / 360.0,
    "reference": 1.0 / 360.0,
    "final_AND_gates": 1.0 / 360.0,
    "physical_primary_family": 1.0 / 120.0,
}

REFERENCE_CLAIMS = (
    "risk_ratio",
    "mse512_ratio",
    "population_mse_star_ss",
    "population_mse_star_delta",
    "free_energy_bias_star_ss",
    "free_energy_bias_star_delta",
)

CLAIM_ATTRIBUTION_SCALES = {
    "risk_ratio": 0.8 * 512.0 * 0.0004,
    "mse512_ratio": 0.0004,
    "population_mse_star_ss": 0.0004,
    "population_mse_star_delta": 0.0004,
    "free_energy_bias_star_ss": 0.05,
    "free_energy_bias_star_delta": 0.05,
}

U_DIRECTION_UNDECIDED = "direction_undecided"
U_TOTAL_DFT_FRACTION_UNIDENTIFIABLE = "total_dft_fraction_unidentifiable"
U_VALIDATION_FALLBACK = "validation_fallback"
U_REFERENCE_OR_PANEL_UNDECIDED = "reference_or_panel_undecided"

U_TAXONOMY = (
    U_DIRECTION_UNDECIDED,
    U_TOTAL_DFT_FRACTION_UNIDENTIFIABLE,
    U_VALIDATION_FALLBACK,
    U_REFERENCE_OR_PANEL_UNDECIDED,
)

U_TAXONOMY_DESCRIPTIONS = {
    U_DIRECTION_UNDECIDED: "预测方向未决（冻结零DFT预测区间跨过机制分区边界）",
    U_TOTAL_DFT_FRACTION_UNIDENTIFIABLE: "总误差比例不可识别（方向已判，但总目标误差比例无有效识别区间）",
    U_VALIDATION_FALLBACK: "验证回退（独立验证V未确认增益，回退继承已冻结配额与n*，已付费用照计）",
    U_REFERENCE_OR_PANEL_UNDECIDED: "参考/面板未能裁决（参考不确定性、缺证书、控制/DFT失败或精度未证实）",
}


def validate_u_category(category: str | None) -> str | None:
    if category is None:
        return None
    if category not in U_TAXONOMY:
        raise ValueError(f"未知 U 状态类别 {category!r}；仅允许 {U_TAXONOMY}")
    return category


def _num(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _pair(value) -> tuple[float, float] | None:
    if hasattr(value, "low") and hasattr(value, "high"):
        lo, hi = _num(value.low), _num(value.high)
        status = getattr(value, "status", "ok")
    elif isinstance(value, dict):
        lo, hi = _num(value.get("low")), _num(value.get("high"))
        status = value.get("status", "ok")
    elif isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2:
        lo, hi = _num(value[0]), _num(value[1])
        status = "ok"
    else:
        return None
    if lo is None or hi is None or lo > hi or status not in ("ok", "numerically_unresolved_outer_bound"):
        return None
    return (lo, hi)


def _out_lo(val) -> float:
    return float(np.nextafter(float(val.a), -math.inf))


def _out_hi(val) -> float:
    return float(np.nextafter(float(val.b), math.inf))


def _iv_nonneg(iv_val):
    lo = max(0.0, float(iv_val.a))
    hi = max(0.0, float(iv_val.b))
    return mp.iv.mpf([lo, hi])


def _extract_reference_box(reference: dict, rt: float) -> dict:
    if not isinstance(reference, dict):
        return {"status": "undecided", "reason": "missing_reference"}
    if reference.get("main_control_failure") is not None:
        return {"status": "undecided", "reason": "main_control_failed"}
    if (reference.get("precision") or {}).get("status") == "incompatible":
        return {"status": "incompatible", "reason": "incompatible_reference_precision"}

    labels = list(reference.get("labels") or [])
    estimates = reference.get("integral_estimates")
    raw_intervals = reference.get("integral_intervals")
    index = {label: idx for idx, label in enumerate(labels)}

    if "I/0" not in index or "I/1" not in index or raw_intervals is None:
        return {"status": "undecided", "reason": "missing_reference_integral_intervals"}

    i_c = _pair(raw_intervals[index["I/0"]])
    i_o = _pair(raw_intervals[index["I/1"]])
    if i_c is None or i_o is None or i_c[0] <= 0.0 or i_o[0] <= 0.0:
        return {"status": "undecided", "reason": "nonpositive_or_invalid_region_integrals"}

    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            ic_iv = mp.iv.mpf([i_c[0], i_c[1]])
            io_iv = mp.iv.mpf([i_o[0], i_o[1]])
            p_lo = max(0.0, _out_lo(ic_iv.a / (ic_iv.a + io_iv.b)))
            p_hi = min(1.0, _out_hi(ic_iv.b / (ic_iv.b + io_iv.a)))
            f_iv = -mp.iv.mpf(float(rt)) * mp.iv.log(ic_iv / io_iv)
            f_lo, f_hi = _out_lo(f_iv), _out_hi(f_iv)
        finally:
            mp.iv.prec = old

    p_point = _num(reference.get("population"))
    f_point = _num(reference.get("free_energy"))
    if estimates is not None and len(estimates) > max(index["I/0"], index["I/1"]):
        ec, eo = _num(estimates[index["I/0"]]), _num(estimates[index["I/1"]])
        if ec is not None and eo is not None and ec > 0 and eo > 0:
            if p_point is None:
                p_point = ec / (ec + eo)
            if f_point is None:
                f_point = -float(rt) * math.log(ec / eo)

    return {
        "status": "ok",
        "I_C": i_c,
        "I_O": i_o,
        "p_interval": (p_lo, p_hi),
        "F_interval": (f_lo, f_hi),
        "p_point": p_point,
        "F_point": f_point,
        "label_index": index,
        "estimates": estimates,
        "raw_intervals": raw_intervals,
    }


def _bb_extrema_2d(
    box: tuple[tuple[float, float], tuple[float, float]],
    eval_box: Callable,
    *,
    maximize: bool,
    max_boxes: int = 64,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-11,
) -> tuple[float, float]:
    init_iv = eval_box(mp.iv.mpf(list(box[0])), mp.iv.mpf(list(box[1])))
    init_lo, init_hi = _out_lo(init_iv), _out_hi(init_iv)
    if box[0][0] == box[0][1] and box[1][0] == box[1][1]:
        return (init_hi, init_lo) if maximize else (init_lo, init_hi)

    scales = (
        max(box[0][1] - box[0][0], np.finfo(float).tiny),
        max(box[1][1] - box[1][0], np.finfo(float).tiny),
    )
    serial = 0
    if maximize:
        heap = [(-init_hi, serial, box)]
        best_witness = -math.inf
    else:
        heap = [(init_lo, serial, box)]
        best_witness = math.inf

    for _ in range(max_boxes):
        priority, _, cur = heapq.heappop(heap)
        mid_c = 0.5 * (cur[0][0] + cur[0][1])
        mid_o = 0.5 * (cur[1][0] + cur[1][1])
        w_iv = eval_box(mp.iv.mpf(mid_c), mp.iv.mpf(mid_o))
        if maximize:
            best_witness = max(best_witness, _out_lo(w_iv))
            cur_bound = -priority
            global_outer = max(cur_bound, -heap[0][0] if heap else -math.inf)
            if global_outer - best_witness <= max(abs_tol, rel_tol * max(1.0, abs(best_witness))):
                return global_outer, best_witness
        else:
            best_witness = min(best_witness, _out_hi(w_iv))
            cur_bound = priority
            global_outer = min(cur_bound, heap[0][0] if heap else math.inf)
            if best_witness - global_outer <= max(abs_tol, rel_tol * max(1.0, abs(best_witness))):
                return global_outer, best_witness

        widths = ((cur[0][1] - cur[0][0]) / scales[0], (cur[1][1] - cur[1][0]) / scales[1])
        axis = 0 if widths[0] >= widths[1] else 1
        lo, hi = cur[axis]
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            heapq.heappush(heap, (priority, serial, cur))
            break
        for sub in ((lo, mid), (mid, hi)):
            child = (sub, cur[1]) if axis == 0 else (cur[0], sub)
            c_iv = eval_box(mp.iv.mpf(list(child[0])), mp.iv.mpf(list(child[1])))
            serial += 1
            if maximize:
                heapq.heappush(heap, (-_out_hi(c_iv), serial, child))
            else:
                heapq.heappush(heap, (_out_lo(c_iv), serial, child))

    if maximize:
        return -heap[0][0], best_witness
    return heap[0][0], best_witness


def paired_risk_contrast_bounds(
    reference: dict,
    group_specs: list[dict],
    *,
    ratio_threshold: float = 0.8,
    max_boxes: int = 64,
    rt: float = 0.59616,
    include_per_group: bool = True,
) -> dict:
    box_info = _extract_reference_box(reference, rt)
    if box_info["status"] != "ok":
        return {"status": box_info["status"], "reason": box_info.get("reason")}

    index = box_info["label_index"]
    raw_intervals = box_info["raw_intervals"]
    estimates = box_info["estimates"]
    i_c, i_o = box_info["I_C"], box_info["I_O"]

    parsed_groups = []
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            ic_eff_hi = i_c[1]
            io_eff_hi = i_o[1]
            for spec in group_specs:
                g = int(spec["group"])
                ss_id = spec.get("ss_id", f"g{g}/ss")
                delta_id = spec.get("delta_id", f"g{g}/delta")
                k_ss = int(spec["k_ss"])
                k_delta = int(spec["k_delta"])
                if k_ss not in range(1, 8) or k_delta not in range(1, 8):
                    return {"status": "undecided", "reason": f"invalid_quota:g{g}"}
                keys = (f"K/{ss_id}/0", f"K/{ss_id}/1", f"K/{delta_id}/0", f"K/{delta_id}/1")
                if any(k not in index for k in keys):
                    return {"status": "undecided", "reason": f"missing_reference_K:g{g}"}
                k_bounds = [_pair(raw_intervals[index[k]]) for k in keys]
                if any(b is None for b in k_bounds):
                    return {"status": "undecided", "reason": f"invalid_reference_K:g{g}"}
                k_ss_c, k_ss_o, k_delta_c, k_delta_o = k_bounds
                ic_lo_sq = mp.iv.mpf(i_c[0]) ** 2
                io_lo_sq = mp.iv.mpf(i_o[0]) ** 2
                if (mp.iv.mpf(k_ss_c[1]).b < ic_lo_sq.a or mp.iv.mpf(k_delta_c[1]).b < ic_lo_sq.a
                        or mp.iv.mpf(k_ss_o[1]).b < io_lo_sq.a or mp.iv.mpf(k_delta_o[1]).b < io_lo_sq.a):
                    return {
                        "status": "incompatible",
                        "reason": f"incompatible_reference_second_moment:g{g}",
                    }
                for kc in (k_ss_c[1], k_delta_c[1]):
                    ic_eff_hi = min(ic_eff_hi, _out_hi(mp.iv.sqrt(mp.iv.mpf(kc))))
                for ko in (k_ss_o[1], k_delta_o[1]):
                    io_eff_hi = min(io_eff_hi, _out_hi(mp.iv.sqrt(mp.iv.mpf(ko))))

                same_state = bool(spec.get("same_state", False)) and (k_ss == k_delta)
                v_ss_pt = v_delta_pt = None
                if estimates is not None:
                    ec, eo = _num(estimates[index["I/0"]]), _num(estimates[index["I/1"]])
                    k_pts = [_num(estimates[index[k]]) for k in keys]
                    if ec is not None and eo is not None and ec > 0 and eo > 0 and all(v is not None for v in k_pts):
                        v_ss_pt = stratified_risk((ec, eo), (k_pts[0], k_pts[1]), k_ss / 8.0)
                        v_delta_pt = v_ss_pt if same_state else stratified_risk((ec, eo), (k_pts[2], k_pts[3]), k_delta / 8.0)

                parsed_groups.append({
                    "group": g,
                    "lam_ss": mp.iv.mpf(k_ss) / 8,
                    "lam_delta": mp.iv.mpf(k_delta) / 8,
                    "k_ss_c": k_ss_c,
                    "k_ss_o": k_ss_o,
                    "k_delta_c": k_delta_c,
                    "k_delta_o": k_delta_o,
                    "same_state": same_state,
                    "v_ss_point": v_ss_pt,
                    "v_delta_point": v_delta_pt,
                })

            if i_c[0] > ic_eff_hi or i_o[0] > io_eff_hi:
                return {"status": "incompatible", "reason": "incompatible_reference_second_moment:joint_box_empty"}

            joint_box = ((i_c[0], ic_eff_hi), (i_o[0], io_eff_hi))
            r_iv = mp.iv.mpf(float(ratio_threshold))
            n_groups = len(parsed_groups)

            def _group_contrast_iv(pg, ic_iv, io_iv, r_val, *, for_upper: bool):
                c2, o2 = ic_iv * ic_iv, io_iv * io_iv
                denom = (ic_iv + io_iv) ** 4
                if pg["same_state"]:
                    coeff = mp.iv.mpf(1) - r_val
                    pick_hi = (coeff.a >= 0) if for_upper else (coeff.b < 0)
                    kc_val = mp.iv.mpf(pg["k_ss_c"][1] if pick_hi else pg["k_ss_c"][0])
                    ko_val = mp.iv.mpf(pg["k_ss_o"][1] if pick_hi else pg["k_ss_o"][0])
                    vc = _iv_nonneg(kc_val - c2)
                    vo = _iv_nonneg(ko_val - o2)
                    return coeff * (o2 * vc / pg["lam_ss"] + c2 * vo / (1 - pg["lam_ss"])) / denom
                if for_upper:
                    vc_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_c"][1]) - c2)
                    vo_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_o"][1]) - o2)
                    vc_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_c"][0]) - c2)
                    vo_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_o"][0]) - o2)
                else:
                    vc_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_c"][0]) - c2)
                    vo_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_o"][0]) - o2)
                    vc_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_c"][1]) - c2)
                    vo_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_o"][1]) - o2)
                term_c = vc_delta / pg["lam_delta"] - r_val * vc_ss / pg["lam_ss"]
                term_o = vo_delta / (1 - pg["lam_delta"]) - r_val * vo_ss / (1 - pg["lam_ss"])
                return (o2 * term_c + c2 * term_o) / denom

            def _group_ss_iv(pg, ic_iv, io_iv, *, for_upper: bool):
                c2, o2 = ic_iv * ic_iv, io_iv * io_iv
                denom = (ic_iv + io_iv) ** 4
                idx_end = 1 if for_upper else 0
                vc = _iv_nonneg(mp.iv.mpf(pg["k_ss_c"][idx_end]) - c2)
                vo = _iv_nonneg(mp.iv.mpf(pg["k_ss_o"][idx_end]) - o2)
                return (o2 * vc / pg["lam_ss"] + c2 * vo / (1 - pg["lam_ss"])) / denom

            def _eval_mol_contrast(r_val):
                rv = mp.iv.mpf(float(r_val))
                upper, _ = _bb_extrema_2d(
                    joint_box,
                    lambda ic_iv, io_iv: sum(
                        (_group_contrast_iv(pg, ic_iv, io_iv, rv, for_upper=True) for pg in parsed_groups),
                        mp.iv.mpf(0),
                    ) / n_groups,
                    maximize=True,
                    max_boxes=max_boxes,
                )
                lower, _ = _bb_extrema_2d(
                    joint_box,
                    lambda ic_iv, io_iv: sum(
                        (_group_contrast_iv(pg, ic_iv, io_iv, rv, for_upper=False) for pg in parsed_groups),
                        mp.iv.mpf(0),
                    ) / n_groups,
                    maximize=False,
                    max_boxes=max_boxes,
                )
                return lower, upper

            mol_lo, mol_hi = _eval_mol_contrast(ratio_threshold)
            ss_lo, _ = _bb_extrema_2d(
                joint_box,
                lambda ic_iv, io_iv: sum(
                    (_group_ss_iv(pg, ic_iv, io_iv, for_upper=False) for pg in parsed_groups),
                    mp.iv.mpf(0),
                ) / n_groups,
                maximize=False,
                max_boxes=max_boxes,
            )
            ss_hi, _ = _bb_extrema_2d(
                joint_box,
                lambda ic_iv, io_iv: sum(
                    (_group_ss_iv(pg, ic_iv, io_iv, for_upper=True) for pg in parsed_groups),
                    mp.iv.mpf(0),
                ) / n_groups,
                maximize=True,
                max_boxes=max_boxes,
            )
            ss_lo = max(0.0, ss_lo)

            per_group = {}
            if include_per_group:
                for pg in parsed_groups:
                    g_hi, _ = _bb_extrema_2d(
                        joint_box,
                        lambda ic_iv, io_iv, p=pg: _group_contrast_iv(p, ic_iv, io_iv, r_iv, for_upper=True),
                        maximize=True,
                        max_boxes=max(24, max_boxes // 2),
                    )
                    g_lo, _ = _bb_extrema_2d(
                        joint_box,
                        lambda ic_iv, io_iv, p=pg: _group_contrast_iv(p, ic_iv, io_iv, r_iv, for_upper=False),
                        maximize=False,
                        max_boxes=max(24, max_boxes // 2),
                    )
                    per_group[pg["group"]] = [g_lo, g_hi]

            v_ss_pts = [pg["v_ss_point"] for pg in parsed_groups]
            v_delta_pts = [pg["v_delta_point"] for pg in parsed_groups]
            point_ss = float(np.mean(v_ss_pts)) if all(v is not None for v in v_ss_pts) else None
            point_delta = float(np.mean(v_delta_pts)) if all(v is not None for v in v_delta_pts) else None
            point_contrast = (point_delta - ratio_threshold * point_ss) if (point_ss is not None and point_delta is not None) else None

            return {
                "status": "ok",
                "ratio_threshold": float(ratio_threshold),
                "contrast_interval": [mol_lo, mol_hi],
                "contrast_point": point_contrast,
                "ss_interval": [ss_lo, ss_hi],
                "ss_point": point_ss,
                "delta_point": point_delta,
                "per_group_contrast": per_group,
                "effective_I_box": [list(joint_box[0]), list(joint_box[1])],
                "_parsed_groups": parsed_groups,
                "_joint_box": joint_box,
            }
        finally:
            mp.iv.prec = old


def _eval_molecule_risk_contrast_at_r(mol_risk_info: dict, r_val: float, *, maximize: bool, max_boxes: int = 24) -> float:
    parsed_groups = mol_risk_info["_parsed_groups"]
    joint_box = mol_risk_info["_joint_box"]
    n_groups = len(parsed_groups)
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            rv = mp.iv.mpf(float(r_val))

            def _eval(ic_iv, io_iv):
                c2, o2 = ic_iv * ic_iv, io_iv * io_iv
                denom = (ic_iv + io_iv) ** 4
                acc = mp.iv.mpf(0)
                for pg in parsed_groups:
                    if pg["same_state"]:
                        coeff = mp.iv.mpf(1) - rv
                        pick_hi = (coeff.a >= 0) if maximize else (coeff.b < 0)
                        vc = _iv_nonneg(mp.iv.mpf(pg["k_ss_c"][1 if pick_hi else 0]) - c2)
                        vo = _iv_nonneg(mp.iv.mpf(pg["k_ss_o"][1 if pick_hi else 0]) - o2)
                        acc += coeff * (o2 * vc / pg["lam_ss"] + c2 * vo / (1 - pg["lam_ss"])) / denom
                    else:
                        if maximize:
                            vc_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_c"][1]) - c2)
                            vo_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_o"][1]) - o2)
                            vc_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_c"][0]) - c2)
                            vo_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_o"][0]) - o2)
                        else:
                            vc_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_c"][0]) - c2)
                            vo_delta = _iv_nonneg(mp.iv.mpf(pg["k_delta_o"][0]) - o2)
                            vc_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_c"][1]) - c2)
                            vo_ss = _iv_nonneg(mp.iv.mpf(pg["k_ss_o"][1]) - o2)
                        term_c = vc_delta / pg["lam_delta"] - rv * vc_ss / pg["lam_ss"]
                        term_o = vo_delta / (1 - pg["lam_delta"]) - rv * vo_ss / (1 - pg["lam_ss"])
                        acc += (o2 * term_c + c2 * term_o) / denom
                return acc / n_groups

            outer, _ = _bb_extrema_2d(joint_box, _eval, maximize=maximize, max_boxes=max_boxes, rel_tol=1e-5)
            return outer
        finally:
            mp.iv.prec = old


def paired_mse512_contrast_bounds(
    ss_p512,
    delta_p512,
    p_interval: tuple[float, float],
    *,
    ratio: float = 1.0,
) -> dict:
    ss = np.asarray(ss_p512, dtype=float).ravel()
    delta_arm = np.asarray(delta_p512, dtype=float).ravel()
    if len(ss) == 0 or len(ss) != len(delta_arm) or not np.isfinite(ss).all() or not np.isfinite(delta_arm).all():
        raise ValueError("MSE_512 配对对比需要非空、等长的有限布居估计数组")
    p_lo, p_hi = float(p_interval[0]), float(p_interval[1])
    if not (0.0 <= p_lo <= p_hi <= 1.0):
        raise ValueError("参考布居区间必须位于 [0, 1] 且下界不大于上界")

    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            n = len(ss)
            ss_iv = [mp.iv.mpf(float(v)) for v in ss]
            delta_iv = [mp.iv.mpf(float(v)) for v in delta_arm]
            mean_ss = sum(ss_iv, mp.iv.mpf(0)) / n
            mean_delta = sum(delta_iv, mp.iv.mpf(0)) / n
            sq_ss = sum((v * v for v in ss_iv), mp.iv.mpf(0)) / n
            sq_delta = sum((v * v for v in delta_iv), mp.iv.mpf(0)) / n
            var_ss = sum(((v - mean_ss) ** 2 for v in ss_iv), mp.iv.mpf(0)) / n

            mean_ss_f = float(np.mean(ss))
            ss_hi_iv_lo = var_ss + (mean_ss - mp.iv.mpf(p_lo)) ** 2
            ss_hi_iv_hi = var_ss + (mean_ss - mp.iv.mpf(p_hi)) ** 2
            if float(mean_ss.a) <= p_hi and float(mean_ss.b) >= p_lo:
                denom_lo = max(0.0, _out_lo(var_ss))
            else:
                denom_lo = max(0.0, min(_out_lo(ss_hi_iv_lo), _out_lo(ss_hi_iv_hi)))
            denom_hi = max(_out_hi(ss_hi_iv_lo), _out_hi(ss_hi_iv_hi))

            r_iv = mp.iv.mpf(float(ratio))
            if ratio == 1.0:
                const_term = sq_delta - sq_ss
                slope_term = -2 * (mean_delta - mean_ss)
                v_lo = const_term + slope_term * mp.iv.mpf(p_lo)
                v_hi = const_term + slope_term * mp.iv.mpf(p_hi)
                c_lo = min(_out_lo(v_lo), _out_lo(v_hi))
                c_hi = max(_out_hi(v_lo), _out_hi(v_hi))
                algebraic_cancellation = True
            else:
                def _quad(p_val):
                    p_iv = mp.iv.mpf(float(p_val))
                    return (1 - r_iv) * p_iv * p_iv - 2 * (mean_delta - r_iv * mean_ss) * p_iv + (sq_delta - r_iv * sq_ss)

                pts = [p_lo, p_hi]
                crit = (float(np.mean(delta_arm)) - float(ratio) * mean_ss_f) / (1.0 - float(ratio))
                if p_lo < crit < p_hi:
                    pts.append(float(crit))
                evals = [_quad(pt) for pt in pts]
                c_lo = min(_out_lo(ev) for ev in evals)
                c_hi = max(_out_hi(ev) for ev in evals)
                algebraic_cancellation = False

            return {
                "contrast_interval": [c_lo, c_hi],
                "denominator_interval": [denom_lo, denom_hi],
                "affine_p_squared_cancelled": algebraic_cancellation,
                "mean_diff_delta_minus_ss": float(np.mean(delta_arm) - mean_ss_f),
            }
        finally:
            mp.iv.prec = old


def nstar_precision_bounds(
    p_star,
    f_star,
    p_interval: tuple[float, float],
    f_interval: tuple[float, float],
) -> dict:
    p_arr = np.asarray(p_star, dtype=float).ravel()
    f_arr = np.asarray(f_star, dtype=float).ravel()
    if len(p_arr) == 0 or len(p_arr) != len(f_arr) or not np.isfinite(p_arr).all() or not np.isfinite(f_arr).all():
        raise ValueError("n* 精度界需要非空、等长的有限布居与自由能估计数组")
    p_lo, p_hi = float(p_interval[0]), float(p_interval[1])
    f_lo, f_hi = float(f_interval[0]), float(f_interval[1])
    if p_lo > p_hi or f_lo > f_hi:
        raise ValueError("参考区间上下界颠倒")

    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            n = len(p_arr)
            p_iv = [mp.iv.mpf(float(v)) for v in p_arr]
            mean_p = sum(p_iv, mp.iv.mpf(0)) / n
            var_p = sum(((v - mean_p) ** 2 for v in p_iv), mp.iv.mpf(0)) / n

            mse_at_lo = var_p + (mean_p - mp.iv.mpf(p_lo)) ** 2
            mse_at_hi = var_p + (mean_p - mp.iv.mpf(p_hi)) ** 2
            if float(mean_p.a) <= p_hi and float(mean_p.b) >= p_lo:
                mse_lo = max(0.0, _out_lo(var_p))
            else:
                mse_lo = max(0.0, min(_out_lo(mse_at_lo), _out_lo(mse_at_hi)))
            mse_hi = min(1.0, max(_out_hi(mse_at_lo), _out_hi(mse_at_hi)))

            mean_f = sum((mp.iv.mpf(float(v)) for v in f_arr), mp.iv.mpf(0)) / n
            d_lo = abs(mean_f - mp.iv.mpf(f_lo))
            d_hi = abs(mean_f - mp.iv.mpf(f_hi))
            bias_hi = max(_out_hi(d_lo), _out_hi(d_hi))
            if float(mean_f.a) <= f_hi and float(mean_f.b) >= f_lo:
                bias_lo = 0.0
            else:
                bias_lo = max(0.0, min(_out_lo(d_lo), _out_lo(d_hi)))

            return {
                "population_mse_interval": [mse_lo, mse_hi],
                "abs_free_energy_bias_interval": [bias_lo, bias_hi],
            }
        finally:
            mp.iv.prec = old


def _invert_ratio_bounds(
    eval_contrast_upper: Callable[[float], float],
    eval_contrast_lower: Callable[[float], float],
    denom_lower: float,
    *,
    max_r: float = 1e4,
    iters: int = 26,
) -> list[float] | None:
    if denom_lower <= 0.0 or not math.isfinite(denom_lower):
        return None
    lo, hi = 0.0, 1.0
    while eval_contrast_upper(hi) > 0.0 and hi < max_r:
        hi *= 2.0
    if eval_contrast_upper(hi) > 0.0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if eval_contrast_upper(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    r_hi = float(np.nextafter(hi, math.inf))

    lo, hi = 0.0, max(r_hi, 1.0)
    while eval_contrast_lower(hi) > 0.0 and hi < max_r:
        hi *= 2.0
    if eval_contrast_lower(hi) > 0.0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if eval_contrast_lower(mid) >= 0.0:
            lo = mid
        else:
            hi = mid
    r_lo = max(0.0, float(np.nextafter(lo, -math.inf)))
    return [r_lo, r_hi]


def per_group_reference_envelopes(
    results: dict,
    records: list[dict],
    group_index: dict,
    config: dict,
    *,
    max_risk_boxes: int = 64,
) -> dict:
    settings = config.get("physical", {})
    rt = float(config.get("rt_kcal_mol", 0.59616))
    molecules = tuple(item["id"] if isinstance(item, dict) else item for item in config.get("molecules", PAPER_MOLECULES))
    groups = int(settings.get("groups", 5))
    batches = int(settings.get("production_batches", 4))

    by_key = {(r["molecule"], r["group"], r["batch"], r["method"]): r for r in records}
    risk_rows = []
    mse512_diff_rows = []
    mse512_ss_rows = []
    mse_star_rows = {"ss": [], "delta": []}
    bias_star_rows = {"ss": [], "delta": []}
    risk_ok = mse512_ok = True
    star_ok = {"ss": True, "delta": True}
    incompatible = False

    for m in molecules:
        ref = (results.get(m) or {}).get("reference") or {}
        box = _extract_reference_box(ref, rt)
        if box["status"] == "incompatible":
            incompatible = True
        if box["status"] != "ok":
            risk_ok = False
            mse512_ok = False
            star_ok["ss"] = star_ok["delta"] = False
            continue
        p_iv = box["p_interval"]
        f_iv = box["F_interval"]

        specs = []
        valid_specs = True
        for g in range(groups):
            grp = group_index.get((m, g))
            if grp is None or "decision" not in grp or "candidates" not in grp:
                valid_specs = False
                break
            b_name, delta_name = grp["decision"].get("baseline"), grp["decision"].get("delta")
            if b_name not in grp["candidates"] or delta_name not in grp["candidates"]:
                valid_specs = False
                break
            specs.append({
                "group": g,
                "k_ss": int(grp["candidates"][b_name]["k"]),
                "k_delta": int(grp["candidates"][delta_name]["k"]),
                "same_state": (b_name == delta_name),
                "ss_id": f"g{g}/ss",
                "delta_id": f"g{g}/delta",
            })
        if valid_specs:
            mol_pr = paired_risk_contrast_bounds(
                ref, specs, ratio_threshold=FROZEN_THRESHOLDS["risk_ratio"],
                max_boxes=max_risk_boxes, rt=rt, include_per_group=True,
            )
            if mol_pr["status"] == "incompatible":
                incompatible = True
                risk_ok = False
            elif mol_pr["status"] == "ok":
                risk_rows.append([mol_pr["per_group_contrast"][g] for g in range(groups)])
            else:
                risk_ok = False
        else:
            risk_ok = False

        m_diff_g, m_ss_g = [], []
        for g in range(groups):
            ss_vals = [_num((by_key.get((m, g, b, "ss")) or {}).get("p512")) for b in range(batches)]
            delta_vals = [_num((by_key.get((m, g, b, "delta")) or {}).get("p512")) for b in range(batches)]
            if any(v is None for v in ss_vals + delta_vals):
                mse512_ok = False
                break
            res_g = paired_mse512_contrast_bounds(ss_vals, delta_vals, p_iv, ratio=1.0)
            m_diff_g.append(res_g["contrast_interval"])
            m_ss_g.append(res_g["denominator_interval"])
        if len(m_diff_g) == groups:
            mse512_diff_rows.append(m_diff_g)
            mse512_ss_rows.append(m_ss_g)

        for method in METHODS:
            g_mse, g_bias = [], []
            for g in range(groups):
                p_vals = [_num((by_key.get((m, g, b, method)) or {}).get("pstar")) for b in range(batches)]
                f_vals = [_num((by_key.get((m, g, b, method)) or {}).get("fstar")) for b in range(batches)]
                if any(v is None for v in p_vals + f_vals):
                    star_ok[method] = False
                    break
                nb = nstar_precision_bounds(p_vals, f_vals, p_iv, f_iv)
                g_mse.append(nb["population_mse_interval"])
                with _IV_LOCK:
                    old = mp.iv.prec
                    try:
                        mp.iv.prec = 128
                        mf = sum((mp.iv.mpf(float(v)) for v in f_vals), mp.iv.mpf(0)) / len(f_vals)
                        signed_iv = mf - mp.iv.mpf([f_iv[0], f_iv[1]])
                        g_bias.append([_out_lo(signed_iv), _out_hi(signed_iv)])
                    finally:
                        mp.iv.prec = old
            if len(g_mse) == groups:
                mse_star_rows[method].append(g_mse)
                bias_star_rows[method].append(g_bias)

    return {
        "incompatible": incompatible,
        "paired_risk_contrast": np.asarray(risk_rows, dtype=float) if risk_ok and len(risk_rows) == len(molecules) else None,
        "paired_mse512_contrast": np.asarray(mse512_diff_rows, dtype=float) if mse512_ok and len(mse512_diff_rows) == len(molecules) else None,
        "ss_mse512": np.asarray(mse512_ss_rows, dtype=float) if mse512_ok and len(mse512_ss_rows) == len(molecules) else None,
        "mse_star": {
            method: (np.asarray(mse_star_rows[method], dtype=float)
                     if star_ok[method] and len(mse_star_rows[method]) == len(molecules) else None)
            for method in METHODS
        },
        "signed_bias_star": {
            method: (np.asarray(bias_star_rows[method], dtype=float)
                     if star_ok[method] and len(bias_star_rows[method]) == len(molecules) else None)
            for method in METHODS
        },
    }


def _claim_attribution_dict(molecules, per_mol_intervals: dict, scale: float) -> tuple[dict, dict]:
    n_m = len(molecules)
    delta_w = {}
    std_attr = {}
    for m in molecules:
        pair = per_mol_intervals.get(m)
        if pair is None:
            dw = 0.0
        else:
            dw = max(0.0, float(pair[1]) - float(pair[0])) / n_m
        delta_w[m] = dw
        std_attr[m] = dw / float(scale)
    return delta_w, std_attr


def project_joint_reference_claims(
    results: dict,
    records: list[dict],
    group_index: dict,
    config: dict,
    *,
    halfwidth_gates: dict | None = None,
    cost_gate: dict | None = None,
    max_risk_boxes: int = 64,
    compute_ratio_intervals: bool = True,
) -> dict:
    settings = config.get("physical", {})
    rt = float(config.get("rt_kcal_mol", 0.59616))
    molecules = tuple(item["id"] if isinstance(item, dict) else item for item in config.get("molecules", PAPER_MOLECULES))
    groups = int(settings.get("groups", 5))
    batches = int(settings.get("production_batches", 4))
    n_mol = len(molecules)
    expected_rows = groups * batches

    mol_boxes = {}
    mol_status = {}
    mol_n_dft = {}
    for m in molecules:
        ref = (results.get(m) or {}).get("reference") or {}
        mol_n_dft[m] = int(ref.get("n_dft") or 0)
        box = _extract_reference_box(ref, rt)
        mol_boxes[m] = box
        mol_status[m] = box["status"]

    def _gather_endpoint(molecule, method, endpoint_key, field):
        vals = [
            _num(r.get(field))
            for r in records
            if r["molecule"] == molecule
            and r["method"] == method
            and (r.get("endpoint_status") or {}).get(endpoint_key) == "complete"
        ]
        if len(vals) != expected_rows or any(v is None for v in vals):
            return None
        return np.asarray(vals, dtype=float)

    claims = {}

    mol_risk_infos = {}
    risk_incompat = False
    risk_missing = []
    for m in molecules:
        ref = (results.get(m) or {}).get("reference") or {}
        specs = []
        valid_specs = True
        for g in range(groups):
            grp = group_index.get((m, g))
            if grp is None or "decision" not in grp or "candidates" not in grp:
                valid_specs = False
                break
            dec = grp["decision"]
            cands = grp["candidates"]
            b_name, delta_name = dec.get("baseline"), dec.get("delta")
            if b_name not in cands or delta_name not in cands:
                valid_specs = False
                break
            specs.append({
                "group": g,
                "k_ss": int(cands[b_name]["k"]),
                "k_delta": int(cands[delta_name]["k"]),
                "same_state": (b_name == delta_name),
                "ss_id": f"g{g}/ss",
                "delta_id": f"g{g}/delta",
            })
        if not valid_specs:
            risk_missing.append(m)
            continue
        info = paired_risk_contrast_bounds(
            ref, specs, ratio_threshold=FROZEN_THRESHOLDS["risk_ratio"],
            max_boxes=max_risk_boxes, rt=rt, include_per_group=False,
        )
        mol_risk_infos[m] = info
        if info["status"] == "incompatible":
            risk_incompat = True
            mol_status[m] = "incompatible"
        elif info["status"] != "ok":
            risk_missing.append(m)

    if risk_incompat:
        claims["risk_ratio"] = {
            "status": "incompatible",
            "reason": "incompatible_reference_second_moment",
            "threshold": FROZEN_THRESHOLDS["risk_ratio"],
            "scale": CLAIM_ATTRIBUTION_SCALES["risk_ratio"],
            "u_category": U_REFERENCE_OR_PANEL_UNDECIDED,
            "per_molecule_width_attribution": {m: 0.0 for m in molecules},
            "standardized_attribution": {m: 0.0 for m in molecules},
        }
    elif risk_missing or len(mol_risk_infos) != n_mol:
        claims["risk_ratio"] = {
            "status": "undecided",
            "reason": "missing_or_unresolved_reference_risk_components",
            "missing_molecules": risk_missing,
            "threshold": FROZEN_THRESHOLDS["risk_ratio"],
            "scale": CLAIM_ATTRIBUTION_SCALES["risk_ratio"],
            "u_category": U_REFERENCE_OR_PANEL_UNDECIDED,
            "per_molecule_width_attribution": {m: 0.0 for m in molecules},
            "standardized_attribution": {m: 0.0 for m in molecules},
        }
    else:
        per_mol_c = {m: mol_risk_infos[m]["contrast_interval"] for m in molecules}
        per_mol_ss = {m: mol_risk_infos[m]["ss_interval"] for m in molecules}
        c_lo = float(np.mean([per_mol_c[m][0] for m in molecules]))
        c_hi = float(np.mean([per_mol_c[m][1] for m in molecules]))
        d_lo = float(np.mean([per_mol_ss[m][0] for m in molecules]))
        d_hi = float(np.mean([per_mol_ss[m][1] for m in molecules]))
        pts_ss = [mol_risk_infos[m]["ss_point"] for m in molecules]
        pts_delta = [mol_risk_infos[m]["delta_point"] for m in molecules]
        pt_ss = float(np.mean(pts_ss)) if all(v is not None for v in pts_ss) else None
        pt_delta = float(np.mean(pts_delta)) if all(v is not None for v in pts_delta) else None
        pt_ratio = (pt_delta / pt_ss) if (pt_delta is not None and pt_ss is not None and pt_ss > 0) else None
        pt_contrast = (pt_delta - FROZEN_THRESHOLDS["risk_ratio"] * pt_ss) if (pt_delta is not None and pt_ss is not None) else None
        ratio_ci = (
            _invert_ratio_bounds(
                lambda r: float(np.mean([_eval_molecule_risk_contrast_at_r(mol_risk_infos[m], r, maximize=True) for m in molecules])),
                lambda r: float(np.mean([_eval_molecule_risk_contrast_at_r(mol_risk_infos[m], r, maximize=False) for m in molecules])),
                d_lo,
            )
            if compute_ratio_intervals
            else None
        )
        pos_denom = d_lo > 0.0
        if c_hi < 0.0 and pos_denom:
            st = "pass"
        elif c_lo > 0.0 and pos_denom:
            st = "refuted"
        else:
            st = "undecided"
        attr_source = per_mol_ss if (st == "undecided" and not pos_denom and (c_hi < 0.0 or c_lo > 0.0)) else per_mol_c
        dw, sa = _claim_attribution_dict(molecules, attr_source, CLAIM_ATTRIBUTION_SCALES["risk_ratio"])
        claims["risk_ratio"] = {
            "status": st,
            "contrast": "mean_m mean_g (V_delta - 0.8 * V_ss) over shared (I_C, I_O)",
            "lower": c_lo,
            "upper": c_hi,
            "point": pt_contrast,
            "width": max(0.0, c_hi - c_lo),
            "threshold": FROZEN_THRESHOLDS["risk_ratio"],
            "contrast_threshold": 0.0,
            "ratio_point": pt_ratio,
            "ratio_interval": ratio_ci,
            "denominator_lower": d_lo,
            "denominator_upper": d_hi,
            "positive_denominator": pos_denom,
            "scale": CLAIM_ATTRIBUTION_SCALES["risk_ratio"],
            "per_molecule_interval": per_mol_c,
            "per_molecule_denominator": per_mol_ss,
            "per_molecule_width_attribution": dw,
            "standardized_attribution": sa,
            "u_category": U_REFERENCE_OR_PANEL_UNDECIDED if st == "undecided" else None,
        }

    mse512_per_mol = {}
    mse512_arrays = {}
    mse512_missing = []
    for m in molecules:
        box = mol_boxes[m]
        ss_arr = _gather_endpoint(m, "ss", "equal_budget", "p512")
        delta_arr = _gather_endpoint(m, "delta", "equal_budget", "p512")
        if box["status"] != "ok" or ss_arr is None or delta_arr is None:
            mse512_missing.append(m)
            continue
        mse512_arrays[m] = (ss_arr, delta_arr, box["p_interval"], box["p_point"])
        mse512_per_mol[m] = paired_mse512_contrast_bounds(ss_arr, delta_arr, box["p_interval"], ratio=1.0)

    if any(mol_status[m] == "incompatible" for m in molecules) and len(mse512_per_mol) != n_mol:
        claims["mse512_ratio"] = {
            "status": "incompatible",
            "reason": "incompatible_reference_set",
            "threshold": FROZEN_THRESHOLDS["mse512_ratio"],
            "scale": CLAIM_ATTRIBUTION_SCALES["mse512_ratio"],
            "u_category": U_REFERENCE_OR_PANEL_UNDECIDED,
            "per_molecule_width_attribution": {m: 0.0 for m in molecules},
            "standardized_attribution": {m: 0.0 for m in molecules},
        }
    elif mse512_missing:
        claims["mse512_ratio"] = {
            "status": "undecided",
            "reason": "missing_reference_or_equal_budget_production",
            "missing_molecules": mse512_missing,
            "threshold": FROZEN_THRESHOLDS["mse512_ratio"],
            "scale": CLAIM_ATTRIBUTION_SCALES["mse512_ratio"],
            "u_category": U_REFERENCE_OR_PANEL_UNDECIDED,
            "per_molecule_width_attribution": {m: 0.0 for m in molecules},
            "standardized_attribution": {m: 0.0 for m in molecules},
        }
    else:
        per_mol_c = {m: mse512_per_mol[m]["contrast_interval"] for m in molecules}
        per_mol_d = {m: mse512_per_mol[m]["denominator_interval"] for m in molecules}
        c_lo = float(np.mean([per_mol_c[m][0] for m in molecules]))
        c_hi = float(np.mean([per_mol_c[m][1] for m in molecules]))
        d_lo = float(np.mean([per_mol_d[m][0] for m in molecules]))
        d_hi = float(np.mean([per_mol_d[m][1] for m in molecules]))
        pt_ss = float(np.mean([np.mean((mse512_arrays[m][0] - mse512_arrays[m][3]) ** 2) for m in molecules])) if all(
            mse512_arrays[m][3] is not None for m in molecules
        ) else None
        pt_delta = float(np.mean([np.mean((mse512_arrays[m][1] - mse512_arrays[m][3]) ** 2) for m in molecules])) if all(
            mse512_arrays[m][3] is not None for m in molecules
        ) else None
        pt_ratio = (pt_delta / pt_ss) if (pt_delta is not None and pt_ss is not None and pt_ss > 0) else None
        pt_contrast = (pt_delta - pt_ss) if (pt_delta is not None and pt_ss is not None) else None

        ratio_ci = (
            _invert_ratio_bounds(
                lambda r: float(np.mean([
                    paired_mse512_contrast_bounds(mse512_arrays[m][0], mse512_arrays[m][1], mse512_arrays[m][2], ratio=r)["contrast_interval"][1]
                    for m in molecules
                ])),
                lambda r: float(np.mean([
                    paired_mse512_contrast_bounds(mse512_arrays[m][0], mse512_arrays[m][1], mse512_arrays[m][2], ratio=r)["contrast_interval"][0]
                    for m in molecules
                ])),
                d_lo,
            )
            if compute_ratio_intervals
            else None
        )
        pos_denom = d_lo > 0.0
        if c_hi < 0.0 and pos_denom:
            st = "pass"
        elif c_lo > 0.0 and pos_denom:
            st = "refuted"
        else:
            st = "undecided"
        attr_source = per_mol_d if (st == "undecided" and not pos_denom and (c_hi < 0.0 or c_lo > 0.0)) else per_mol_c
        dw, sa = _claim_attribution_dict(molecules, attr_source, CLAIM_ATTRIBUTION_SCALES["mse512_ratio"])
        claims["mse512_ratio"] = {
            "status": st,
            "contrast": "mean_m (MSE_512_delta - MSE_512_ss) with exact affine +p_m^2 cancellation",
            "affine_p_squared_cancelled": True,
            "lower": c_lo,
            "upper": c_hi,
            "point": pt_contrast,
            "width": max(0.0, c_hi - c_lo),
            "threshold": FROZEN_THRESHOLDS["mse512_ratio"],
            "contrast_threshold": 0.0,
            "ratio_point": pt_ratio,
            "ratio_interval": ratio_ci,
            "denominator_lower": d_lo,
            "denominator_upper": d_hi,
            "positive_denominator": pos_denom,
            "scale": CLAIM_ATTRIBUTION_SCALES["mse512_ratio"],
            "per_molecule_interval": per_mol_c,
            "per_molecule_denominator": per_mol_d,
            "per_molecule_width_attribution": dw,
            "standardized_attribution": sa,
            "u_category": U_REFERENCE_OR_PANEL_UNDECIDED if st == "undecided" else None,
        }

    for method in METHODS:
        mse_key = f"population_mse_star_{method}"
        bias_key = f"free_energy_bias_star_{method}"
        mse_mol = {}
        bias_mol = {}
        mse_pts = []
        bias_pts = []
        missing_star = []
        for m in molecules:
            box = mol_boxes[m]
            p_arr = _gather_endpoint(m, method, "equal_precision", "pstar")
            f_arr = _gather_endpoint(m, method, "equal_precision", "fstar")
            if box["status"] != "ok" or p_arr is None or f_arr is None:
                missing_star.append(m)
                continue
            nb = nstar_precision_bounds(p_arr, f_arr, box["p_interval"], box["F_interval"])
            mse_mol[m] = nb["population_mse_interval"]
            bias_mol[m] = nb["abs_free_energy_bias_interval"]
            if box["p_point"] is not None:
                mse_pts.append(float(np.mean((p_arr - box["p_point"]) ** 2)))
            if box["F_point"] is not None:
                bias_pts.append(abs(float(np.mean(f_arr)) - box["F_point"]))

        if missing_star:
            for c_key, thresh in (
                (mse_key, FROZEN_THRESHOLDS["population_mse_star"]),
                (bias_key, FROZEN_THRESHOLDS["free_energy_bias_star"]),
            ):
                claims[c_key] = {
                    "status": "undecided",
                    "reason": "missing_reference_or_equal_precision_production",
                    "missing_molecules": missing_star,
                    "threshold": thresh,
                    "scale": CLAIM_ATTRIBUTION_SCALES[c_key],
                    "u_category": U_REFERENCE_OR_PANEL_UNDECIDED,
                    "per_molecule_width_attribution": {m: 0.0 for m in molecules},
                    "standardized_attribution": {m: 0.0 for m in molecules},
                }
        else:
            m_lo = float(np.mean([mse_mol[m][0] for m in molecules]))
            m_hi = float(np.mean([mse_mol[m][1] for m in molecules]))
            m_thresh = FROZEN_THRESHOLDS["population_mse_star"]
            m_st = "pass" if m_hi <= m_thresh else ("refuted" if m_lo > m_thresh else "undecided")
            m_dw, m_sa = _claim_attribution_dict(molecules, mse_mol, CLAIM_ATTRIBUTION_SCALES[mse_key])
            claims[mse_key] = {
                "status": m_st,
                "method": method,
                "lower": m_lo,
                "upper": m_hi,
                "point": float(np.mean(mse_pts)) if len(mse_pts) == n_mol else None,
                "width": max(0.0, m_hi - m_lo),
                "threshold": m_thresh,
                "scale": CLAIM_ATTRIBUTION_SCALES[mse_key],
                "per_molecule_interval": mse_mol,
                "per_molecule_width_attribution": m_dw,
                "standardized_attribution": m_sa,
                "u_category": U_REFERENCE_OR_PANEL_UNDECIDED if m_st == "undecided" else None,
            }

            b_lo = float(np.mean([bias_mol[m][0] for m in molecules]))
            b_hi = float(np.mean([bias_mol[m][1] for m in molecules]))
            b_thresh = FROZEN_THRESHOLDS["free_energy_bias_star"]
            b_st = "pass" if b_hi <= b_thresh else ("refuted" if b_lo > b_thresh else "undecided")
            b_dw, b_sa = _claim_attribution_dict(molecules, bias_mol, CLAIM_ATTRIBUTION_SCALES[bias_key])
            claims[bias_key] = {
                "status": b_st,
                "method": method,
                "lower": b_lo,
                "upper": b_hi,
                "point": float(np.mean(bias_pts)) if len(bias_pts) == n_mol else None,
                "width": max(0.0, b_hi - b_lo),
                "threshold": b_thresh,
                "scale": CLAIM_ATTRIBUTION_SCALES[bias_key],
                "per_molecule_interval": bias_mol,
                "per_molecule_width_attribution": b_dw,
                "standardized_attribution": b_sa,
                "u_category": U_REFERENCE_OR_PANEL_UNDECIDED if b_st == "undecided" else None,
            }

    hw_summary = {}
    hw_all_pass = True
    for m in molecules:
        hw_summary[m] = {}
        for method in METHODS:
            if halfwidth_gates and m in halfwidth_gates and method in halfwidth_gates[m]:
                gate = dict(halfwidth_gates[m][method])
                hw_summary[m][method] = gate
                if gate.get("status") != "pass":
                    hw_all_pass = False
            else:
                vals = _gather_endpoint(m, method, "equal_precision", "halfwidth")
                if vals is None:
                    hw_summary[m][method] = {"status": "undecided", "reason": "missing_halfwidth"}
                    hw_all_pass = False
                else:
                    pt = float(np.mean(vals))
                    st = "pass" if pt <= FROZEN_THRESHOLDS["expected_halfwidth"] else "refuted"
                    hw_summary[m][method] = {
                        "status": st,
                        "point_kcal_mol": pt,
                        "threshold": FROZEN_THRESHOLDS["expected_halfwidth"],
                        "scope": "realized_panel_mean_halfwidth",
                    }
                    if st != "pass":
                        hw_all_pass = False

    reference_compatible = all(mol_status[m] != "incompatible" for m in molecules)
    precision_confirmed_on_cref = bool(
        reference_compatible
        and all(
            claims[k]["status"] == "pass"
            for k in (
                "population_mse_star_ss",
                "population_mse_star_delta",
                "free_energy_bias_star_ss",
                "free_energy_bias_star_delta",
            )
        )
        and hw_all_pass
    )

    cost_status = None
    if cost_gate is not None:
        cost_status = dict(cost_gate)
        if not precision_confirmed_on_cref and cost_status.get("status") == "pass":
            cost_status["status"] = "undecided"
            cost_status["precision_confirmed"] = False
            cost_status["reason"] = "共同参考联合集合上的两法精度尚未证实"

    ref_statuses = [claims[k]["status"] for k in REFERENCE_CLAIMS]
    if any(s == "incompatible" for s in ref_statuses) or not reference_compatible:
        ref_overall = "incompatible"
    elif all(s == "pass" for s in ref_statuses):
        ref_overall = "pass"
    elif all(s in ("pass", "refuted") for s in ref_statuses):
        ref_overall = "refuted"
    else:
        ref_overall = "undecided"

    return json_value({
        "scope": "reference_projection_and_stopping_only",
        "substitutes_for_formal_panel_adjudication": False,
        "formal_panel_status": "requires_formal_panel_gates",
        "molecules": list(molecules),
        "n_dft": mol_n_dft,
        "molecule_reference_status": mol_status,
        "reference_compatible": reference_compatible,
        "reference_intervals": {
            m: (
                {
                    "I_C": list(mol_boxes[m]["I_C"]),
                    "I_O": list(mol_boxes[m]["I_O"]),
                    "population": list(mol_boxes[m]["p_interval"]),
                    "population_point": mol_boxes[m]["p_point"],
                    "population_halfwidth": 0.5 * (mol_boxes[m]["p_interval"][1] - mol_boxes[m]["p_interval"][0]),
                    "free_energy": list(mol_boxes[m]["F_interval"]),
                    "free_energy_point": mol_boxes[m]["F_point"],
                    "free_energy_halfwidth": 0.5 * (mol_boxes[m]["F_interval"][1] - mol_boxes[m]["F_interval"][0]),
                }
                if mol_boxes[m]["status"] == "ok"
                else {"status": mol_boxes[m]["status"], "reason": mol_boxes[m].get("reason")}
            )
            for m in molecules
        },
        "claims": claims,
        "expected_halfwidth": hw_summary,
        "equal_precision_cost": cost_status,
        "precision_confirmed_on_C_ref": precision_confirmed_on_cref,
        "reference_claims_status": ref_overall,
        "reference_projection_status": (
            "incompatible" if ref_overall == "incompatible"
            else "reference_resolved_favorable" if ref_overall == "pass"
            else "reference_resolved_unfavorable" if ref_overall == "refuted"
            else "reference_undecided"
        ),
        "u_category": U_REFERENCE_OR_PANEL_UNDECIDED if ref_overall == "undecided" else None,
        "thresholds": dict(FROZEN_THRESHOLDS),
        "error_allocation": dict(FROZEN_ERROR_ALLOCATION),
        "attribution_scales": dict(CLAIM_ATTRIBUTION_SCALES),
        "u_taxonomy": list(U_TAXONOMY),
    })


def _molecule_fatal_reason(ref: dict | None, mol_proj_status: str | None) -> str | None:
    if not isinstance(ref, dict):
        return "missing_reference"
    if ref.get("main_control_failure") is not None:
        return "main_control_failed"
    if (ref.get("precision") or {}).get("status") == "incompatible" or mol_proj_status == "incompatible":
        return "incompatible_reference_set"
    issues = ref.get("issues") or []
    for issue in issues:
        if (
            issue == "missing_reference_range_certificate"
            or str(issue).startswith("reference_range_identity_mismatch")
            or issue in ("reference_target_identity_missing", "unallocated_reference_range_coverage_error")
        ):
            return str(issue)
    return None


def select_next_reference_extension(
    results: dict,
    projection: dict,
    config: dict,
) -> dict:
    settings = config.get("physical", {})
    raw_prefixes = settings.get("reference_dft_prefixes")
    prefixes = [int(x) for x in raw_prefixes] if raw_prefixes is not None else [int(settings.get("reference_dft", 512))]
    if not prefixes or any(b <= a for a, b in zip(prefixes, prefixes[1:])):
        raise ValueError("reference_dft_prefixes 必须为严格递增正整数序列")
    max_prefix = prefixes[-1]

    molecules = tuple(
        item["id"] if isinstance(item, dict) else item
        for item in config.get("molecules", projection.get("molecules", PAPER_MOLECULES))
    )
    canonical_rank = {m: idx for idx, m in enumerate(molecules)}

    claims = projection.get("claims") or {}
    mol_proj_status = projection.get("molecule_reference_status") or {}
    current_n = {m: int(((results.get(m) or {}).get("reference") or {}).get("n_dft") or 0) for m in molecules}
    fatal_reasons = {
        m: _molecule_fatal_reason((results.get(m) or {}).get("reference"), mol_proj_status.get(m))
        for m in molecules
    }
    extendable = [
        m for m in molecules
        if fatal_reasons[m] is None and current_n[m] < max_prefix and any(p > current_n[m] for p in prefixes)
    ]

    undecided_claims = [c for c in REFERENCE_CLAIMS if (claims.get(c) or {}).get("status") == "undecided"]
    refuted_claims = [c for c in REFERENCE_CLAIMS if (claims.get(c) or {}).get("status") == "refuted"]
    incompatible_claims = [c for c in REFERENCE_CLAIMS if (claims.get(c) or {}).get("status") == "incompatible"]
    passed_claims = [c for c in REFERENCE_CLAIMS if (claims.get(c) or {}).get("status") == "pass"]

    attribution_by_claim = {}
    molecule_scores = {m: 0.0 for m in molecules}
    for c in undecided_claims:
        sa = (claims.get(c) or {}).get("standardized_attribution") or {}
        row = {m: max(0.0, float(sa.get(m, 0.0))) for m in molecules}
        attribution_by_claim[c] = row
        for m in molecules:
            molecule_scores[m] += row[m]

    base_record = {
        "scope": "reference_stopping_allocation_only",
        "substitutes_for_formal_panel_adjudication": False,
        "current_n": current_n,
        "prefixes": prefixes,
        "passed_claims": passed_claims,
        "refuted_claims": refuted_claims,
        "undecided_claims": undecided_claims,
        "incompatible_claims": incompatible_claims,
        "attribution_by_claim": attribution_by_claim,
        "molecule_scores": molecule_scores,
        "fatal_reasons": fatal_reasons,
        "extendable_molecules": extendable,
    }

    if not undecided_claims:
        if incompatible_claims or any(v == "incompatible_reference_set" for v in fatal_reasons.values()):
            return json_value({
                **base_record,
                "action": "stop",
                "selected_molecule": None,
                "next_n": None,
                "decision_status": "incompatible",
                "stop_reason": "incompatible_reference_set",
                "u_category": U_REFERENCE_OR_PANEL_UNDECIDED,
            })
        if refuted_claims:
            return json_value({
                **base_record,
                "action": "stop",
                "selected_molecule": None,
                "next_n": None,
                "decision_status": "refuted",
                "stop_reason": "all_reference_claims_decided_with_refutation",
                "u_category": None,
            })
        return json_value({
            **base_record,
            "action": "stop",
            "selected_molecule": None,
            "next_n": None,
            "decision_status": "pass",
            "stop_reason": "all_reference_claims_decided_pass",
            "u_category": None,
        })

    positive_extendable = [m for m in extendable if molecule_scores[m] > 0.0]
    if not positive_extendable:
        any_positive_at_cap = any(
            molecule_scores[m] > 0.0 and current_n[m] >= max_prefix for m in molecules
        )
        if any(fatal_reasons[m] is not None for m in molecules) and not any_positive_at_cap:
            reason = "fatal_reference_certificate_or_control_failure"
        elif any_positive_at_cap:
            reason = "max_planned_looks_exhausted"
        else:
            reason = "no_extendable_positive_attribution"
        return json_value({
            **base_record,
            "action": "stop",
            "selected_molecule": None,
            "next_n": None,
            "decision_status": "undecided",
            "stop_reason": reason,
            "u_category": U_REFERENCE_OR_PANEL_UNDECIDED,
        })

    selected = max(positive_extendable, key=lambda m: (molecule_scores[m], -canonical_rank[m]))
    next_n = next(p for p in prefixes if p > current_n[selected])
    return json_value({
        **base_record,
        "action": "extend",
        "selected_molecule": selected,
        "next_n": int(next_n),
        "decision_status": "continuing",
        "stop_reason": None,
        "u_category": None,
    })


def run_adaptive_reference_stopping(
    base_results: dict,
    records: list[dict],
    group_index: dict,
    config: dict,
    reference_loader: Callable[[str, int], dict],
    *,
    halfwidth_gates: dict | None = None,
    cost_gate: dict | None = None,
    max_risk_boxes: int = 64,
) -> dict:
    settings = config.get("physical", {})
    raw_prefixes = settings.get("reference_dft_prefixes", [512, 1024, 1536, 2048])
    prefixes = [int(x) for x in raw_prefixes]
    molecules = tuple(
        item["id"] if isinstance(item, dict) else item
        for item in config.get("molecules", PAPER_MOLECULES)
    )
    current_n = {m: prefixes[0] for m in molecules}
    working_results = {m: dict(base_results[m]) for m in molecules}
    for m in molecules:
        working_results[m]["reference"] = reference_loader(m, current_n[m])

    trace = []
    max_steps = len(molecules) * len(prefixes) + 1
    for step in range(max_steps):
        projection = project_joint_reference_claims(
            working_results,
            records,
            group_index,
            config,
            halfwidth_gates=halfwidth_gates,
            cost_gate=cost_gate,
            max_risk_boxes=max_risk_boxes,
            compute_ratio_intervals=False,
        )
        decision = select_next_reference_extension(working_results, projection, config)
        if decision["action"] == "stop":
            projection = project_joint_reference_claims(
                working_results,
                records,
                group_index,
                config,
                halfwidth_gates=halfwidth_gates,
                cost_gate=cost_gate,
                max_risk_boxes=max_risk_boxes,
                compute_ratio_intervals=True,
            )
        trace.append({
            "step": step,
            "n_dft": dict(current_n),
            "reference_claims_status": projection["reference_claims_status"],
            "precision_confirmed_on_C_ref": projection["precision_confirmed_on_C_ref"],
            "reference_intervals": projection["reference_intervals"],
            "claims_summary": {
                c: {
                    "status": projection["claims"][c].get("status"),
                    "lower": projection["claims"][c].get("lower"),
                    "upper": projection["claims"][c].get("upper"),
                    "point": projection["claims"][c].get("point"),
                    "ratio_interval": projection["claims"][c].get("ratio_interval"),
                    "denominator_lower": projection["claims"][c].get("denominator_lower"),
                }
                for c in REFERENCE_CLAIMS
            },
            "decision": decision,
        })
        if decision["action"] == "stop":
            return json_value({
                "scope": "reference_stopping_allocation_only",
                "substitutes_for_formal_panel_adjudication": False,
                "final_n_dft": dict(current_n),
                "total_formal_reference_points": int(sum(current_n.values())),
                "steps": len(trace),
                "decision_status": decision["decision_status"],
                "reference_projection_status": projection["reference_projection_status"],
                "stop_reason": decision["stop_reason"],
                "u_category": decision["u_category"],
                "final_projection": projection,
                "trace": trace,
                "final_results": working_results,
            })
        selected = decision["selected_molecule"]
        next_n = int(decision["next_n"])
        current_n[selected] = next_n
        working_results[selected]["reference"] = reference_loader(selected, next_n)

    raise RuntimeError("自适应停档循环超过最大步数上限")
