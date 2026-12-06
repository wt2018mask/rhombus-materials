"""Exact Clopper-Pearson & Kish-cluster sample-size planner + pre-release readiness gate (0227)."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
from typing import Any, Mapping, Sequence
from rhombus.validation.universal_cascade import clopper_pearson_upper_bound

SAMPLE_SIZE_PLAN_SCHEMA = "rhombus-0227-finite-sample-release-plan-v1"
RELEASE_READINESS_SCHEMA = "rhombus-0227-public-release-readiness-gate-v1"

def _sha(o: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")).hexdigest()

def _pr(v: Any, nm: str, lo0: bool = False, hi1: bool = False) -> float:
    if type(v) not in (int, float) or isinstance(v, bool) or not math.isfinite(v): raise ValueError(f"FINITE_FLOAT_REQUIRED:{nm}")
    f = float(v)
    if not ((f >= 0.0 if lo0 else f > 0.0) and (f <= 1.0 if hi1 else f < 1.0)): raise ValueError(f"PROBABILITY_OUT_OF_BOUNDS:{nm}")
    return f

def min_accepted_samples_for_cp_bound(max_errors_k: int, target_risk_alpha: float = 0.10, confidence_delta: float = 0.05) -> int:
    if type(max_errors_k) is not int or isinstance(max_errors_k, bool) or max_errors_k < 0: raise ValueError("NONNEGATIVE_INT_ERRORS_REQUIRED")
    a = _pr(target_risk_alpha, "alpha"); d = _pr(confidence_delta, "delta")
    lo = max(1, max_errors_k + 1) if max_errors_k > 0 else max(1, int(math.ceil(math.log(d) / math.log1p(-a))) - 1)
    if clopper_pearson_upper_bound(max_errors_k, lo, d) <= a: return lo
    hi = max(lo * 2, int(math.ceil((max_errors_k + 1) / a)) * 2)
    while clopper_pearson_upper_bound(max_errors_k, hi, d) > a:
        hi *= 2
        if hi > 1000000: raise ValueError("EXCEEDS_MAX_SEARCH_N")
    while lo < hi:
        mid = (lo + hi) // 2
        if clopper_pearson_upper_bound(max_errors_k, mid, d) <= a: hi = mid
        else: lo = mid + 1
    return lo

def plan_prospective_cohort_sample_size(*, target_risk_alpha: float = 0.10, confidence_delta: float = 0.05, expected_coverage: float = 0.80, mean_items_per_cluster: float = 1.452055, intraclass_correlation_rho: float = 0.25, error_budgets_k: Sequence[int] = (0, 1, 2, 4, 8)) -> dict[str, Any]:
    a = _pr(target_risk_alpha, "alpha"); d = _pr(confidence_delta, "delta"); cov = _pr(expected_coverage, "cov", hi1=True); rho = _pr(intraclass_correlation_rho, "rho", lo0=True, hi1=True)
    if type(mean_items_per_cluster) not in (int, float) or isinstance(mean_items_per_cluster, bool) or not math.isfinite(mean_items_per_cluster) or mean_items_per_cluster < 1.0 or not error_budgets_k: raise ValueError("INVALID_PARAMS")
    m = float(mean_items_per_cluster); deff = 1.0 + (m - 1.0) * rho; rows = []
    for k in error_budgets_k:
        ni = min_accepted_samples_for_cp_bound(k, a, d); nc = int(math.ceil(ni * deff)); nev = int(math.ceil(nc / cov)); gev = int(math.ceil(nev / m))
        rows.append({"max_severe_errors_k": k, "min_accepted_iid_n": ni, "achieved_iid_cp_upper_risk": round(clopper_pearson_upper_bound(k, ni, d), 6), "max_empirical_risk_at_iid_n": round(k / ni, 6), "cluster_adjusted_accepted_n": nc, "required_eval_split_items": nev, "required_eval_disjoint_groups": gev, "required_total_two_split_items_50_50": nev * 2, "required_total_disjoint_groups_50_50": gev * 2, "conservative_independent_cluster_min_groups": ni})
    doc: dict[str, Any] = {"schema_version": SAMPLE_SIZE_PLAN_SCHEMA, "parameters": {"target_risk_alpha": a, "confidence_delta": d, "expected_coverage": cov, "mean_items_per_cluster": round(m, 6), "intraclass_correlation_rho": rho, "kish_cluster_design_effect": round(deff, 6)}, "scenarios": rows, "methodology_disclosure": "KISH_DESIGN_EFFECT_IS_APPROXIMATE_PLANNING_ONLY_NOT_EXACT_CLUSTER_FINITE_SAMPLE_BOUND", "claim_authorized": False, "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN"}
    doc["plan_canonical_sha256"] = _sha(doc); return doc

def audit_cohort_sample_size_readiness(*, cohort_id: str, observed_total_n: int, observed_accepted_n: int, observed_severe_errors_k: int, observed_disjoint_groups: int, target_risk_alpha: float = 0.10, confidence_delta: float = 0.05, min_coverage: float = 0.30, min_disjoint_groups: int = 75, observed_error_clusters: int | None = None, sample_cluster_records: Sequence[Mapping[str, Any]] | None = None, dataset_manifest_sha256: str | None = None) -> dict[str, Any]:
    if not isinstance(cohort_id, str) or not cohort_id.strip(): raise ValueError("NONEMPTY_COHORT_ID")
    for v in (observed_total_n, observed_accepted_n, observed_severe_errors_k, observed_disjoint_groups, min_disjoint_groups):
        if type(v) is not int or isinstance(v, bool) or v < 0: raise ValueError("NONNEG_INT_REQUIRED")
    if observed_total_n < 1 or not (0 <= observed_severe_errors_k <= observed_accepted_n <= observed_total_n) or observed_disjoint_groups > observed_total_n or min_disjoint_groups < 1: raise ValueError("INVALID_COUNTS")
    a = _pr(target_risk_alpha, "alpha"); d = _pr(confidence_delta, "delta"); mc = _pr(min_coverage, "mcov", lo0=True, hi1=True)
    cov = observed_accepted_n / observed_total_n; emp = (observed_severe_errors_k / observed_accepted_n) if observed_accepted_n > 0 else None
    cp_hi = clopper_pearson_upper_bound(observed_severe_errors_k, observed_accepted_n, d) if observed_accepted_n > 0 else 1.0
    if dataset_manifest_sha256 is not None and (not isinstance(dataset_manifest_sha256, str) or len(dataset_manifest_sha256) != 64 or any(c not in "0123456789abcdef" for c in dataset_manifest_sha256)): raise ValueError("INVALID_DATASET_MANIFEST_SHA256")
    cm_sha = None; cm_mode = "CONSERVATIVE_WORST_CASE_UNATTESTED"
    if sample_cluster_records is not None:
        if len(sample_cluster_records) != observed_accepted_n: raise ValueError("SAMPLE_CLUSTER_RECORDS_COUNT_MISMATCH")
        seen_s: set[str] = set(); err_c: set[str] = set(); all_c: set[str] = set(); n_err = 0
        for rec in sample_cluster_records:
            sid, cid, is_e = rec.get("sample_id"), rec.get("cluster_id"), rec.get("is_error")
            if not isinstance(sid, str) or not sid.strip() or sid in seen_s or not isinstance(cid, str) or not cid.strip() or type(is_e) is not bool: raise ValueError("INVALID_SAMPLE_CLUSTER_RECORD")
            seen_s.add(sid); all_c.add(cid)
            if is_e: n_err += 1; err_c.add(cid)
        if n_err != observed_severe_errors_k or len(all_c) != observed_disjoint_groups: raise ValueError("SAMPLE_CLUSTER_SUMMARY_MISMATCH")
        k_cl = len(err_c); cm_mode = "CALLER_SUPPLIED_SAMPLE_CLUSTER_MAPPING_HASHED"; cm_sha = _sha({"records": sorted((r["sample_id"], r["cluster_id"], r["is_error"]) for r in sample_cluster_records)})
    else:
        if observed_error_clusters is not None:
            if type(observed_error_clusters) is not int or isinstance(observed_error_clusters, bool) or observed_error_clusters < 0 or observed_error_clusters > min(observed_severe_errors_k, observed_disjoint_groups): raise ValueError("INVALID_OBSERVED_ERROR_CLUSTERS")
            if observed_severe_errors_k > 0 and observed_error_clusters == 0: raise ValueError("NONZERO_ERRORS_CANNOT_HAVE_ZERO_ERROR_CLUSTERS")
        k_cl = min(observed_severe_errors_k, observed_disjoint_groups)
    cl_cp = clopper_pearson_upper_bound(int(k_cl), observed_disjoint_groups, d) if observed_disjoint_groups > 0 else 1.0
    req = min_accepted_samples_for_cp_bound(observed_severe_errors_k, a, d); ad = max(0, req - observed_accepted_n); gd = max(0, min_disjoint_groups - observed_disjoint_groups)
    blk = [c for ok_f, c in ((observed_accepted_n > 0, "ALL_ABSTAIN_ZERO_ACCEPTED_UNDEFINED_RISK"), (cov >= mc, "COVERAGE_BELOW_MINIMUM_FLOOR"), (cp_hi <= a, "CLOPPER_PEARSON_UPPER_BOUND_EXCEEDS_ALPHA_INSUFFICIENT_SAMPLE_SIZE"), (gd == 0, "INDEPENDENT_CLUSTER_COUNT_BELOW_TARGET"), (cl_cp <= a, "CLUSTER_LEVEL_CLOPPER_PEARSON_UPPER_BOUND_EXCEEDS_ALPHA")) if not ok_f]
    out: dict[str, Any] = {"schema_version": RELEASE_READINESS_SCHEMA, "cohort_id": cohort_id, "observed_total_n": observed_total_n, "observed_accepted_n": observed_accepted_n, "observed_severe_errors_k": observed_severe_errors_k, "observed_disjoint_groups": observed_disjoint_groups, "observed_coverage": round(cov, 6), "observed_empirical_risk": round(emp, 6) if emp is not None else None, "observed_clopper_pearson_upper_risk": round(cp_hi, 6), "conservative_cluster_level_cp_upper_risk": round(cl_cp, 6), "cluster_cp_error_clusters_used": int(k_cl), "cluster_gate_mode": cm_mode, "cluster_mapping_sha256": cm_sha, "dataset_manifest_sha256": dataset_manifest_sha256, "target_risk_alpha": a, "confidence_delta": d, "required_min_accepted_n_at_observed_k": req, "accepted_sample_deficit": ad, "required_min_disjoint_groups": min_disjoint_groups, "disjoint_group_deficit": gd, "release_sample_size_gate": "READY_FOR_FINITE_SAMPLE_DISCLOSURE" if not blk else "HOLD_PUBLIC_RELEASE_INSUFFICIENT_SAMPLE_SIZE", "blockers": blk, "claim_authorized": False, "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN"}
    out["readiness_canonical_sha256"] = _sha(out); return out

def audit_fp_deerr_0212_release_readiness(gate2_evaluation_path: Path, *, min_disjoint_groups: int = 75) -> dict[str, Any]:
    from rhombus._safe_io import loads_strict_json, read_regular_nofollow
    doc = loads_strict_json(read_regular_nofollow(Path(gate2_evaluation_path), max_bytes=1048576, label="0212 receipt"), context="0212 receipt")
    pid = doc["frozen_calibration_policy"]["policy_id"]; h = doc["heldout_eval_one_shot_summaries"][pid]; na = int(h["accepted_pathways"])
    return audit_cohort_sample_size_readiness(cohort_id=f"FP_DEERR_0212_HELDOUT:{pid}", observed_total_n=int(h["planned_pathways"]), observed_accepted_n=na, observed_severe_errors_k=int(round(float(h["false_accept_risk"]) * na)), observed_disjoint_groups=int(h["disjoint_groups"]), min_disjoint_groups=min_disjoint_groups)


def audit_wbm_0228_release_readiness(eval_0228_path: Path, *, min_disjoint_groups: int = 1000) -> dict[str, Any]:
    from rhombus._safe_io import loads_strict_json, read_regular_nofollow
    doc = loads_strict_json(read_regular_nofollow(Path(eval_0228_path), max_bytes=1048576, label="0228 receipt"), context="0228 receipt")
    h = doc["heldout_eval_one_shot_summary"]
    return audit_cohort_sample_size_readiness(cohort_id="WBM_0228_HELDOUT_HULL_CASCADE", observed_total_n=int(h["planned_crystals"]), observed_accepted_n=int(h["accepted_total"]), observed_severe_errors_k=int(h["accepted_hull_misclassifications_k"]), observed_disjoint_groups=int(h["disjoint_prototype_groups"]), target_risk_alpha=0.05, confidence_delta=0.05, min_coverage=0.80, min_disjoint_groups=min_disjoint_groups)
