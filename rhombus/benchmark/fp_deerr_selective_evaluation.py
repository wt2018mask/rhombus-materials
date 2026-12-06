"""Equal-budget selective risk-coverage & group-cluster bootstrap evaluator (0211).

Implements the Gate 2 statistical and budget-accounting contract bound to the
frozen `0210` Gate 0 FP-DeErr discrete-barrier contract:
- Preserves all planned pathways in the denominator (failed or over-budget runs
  cannot be dropped and cannot be accepted; over-budget `ACCEPT` is demoted to
  `BUDGET_VIOLATION` non-accepted outcome).
- Explicitly fails trivial `all-abstain` (`coverage == 0` -> `risk = None`,
  `risk_status = "UNDEFINED_NOT_ZERO"`) and coverage below `minimum_coverage`.
- Computes deterministic group-cluster bootstrap 95% confidence intervals
  resampling connected-component `group_id` clusters with replacement, plus
  paired group-level sign-flip permutation p-values for paired comparisons.
"""
from __future__ import annotations

import collections
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .fp_deerr_preregistration import DECISIONS, SPLITS
from .tier_a_preregistration import digest

SCHEMA = "rhombus-0211-fp-deerr-selective-evaluation-v1"
RUN_OUTCOMES = ("CONVERGED", "NONCONVERGED", "TIMEOUT", "OUT_OF_MEMORY", "MODEL_ERROR", "UNSUPPORTED_DOMAIN")


def _check_finite_nonneg(val: Any, name: str) -> float:
    if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val) or float(val) < 0.0:
        raise ValueError(f"INVALID_METRIC:{name}")
    return float(val)


def evaluate_arm_selective_decisions(
    *,
    gate0_contract: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    target_split: str,
    arm_id: str,
    pathway_records: Sequence[Mapping[str, Any]],
    reference_barriers_eV: Mapping[str, float],
    n_bootstrap: int = 2000,
    seed: int = 20260211,
) -> dict[str, Any]:
    """Audit and score one arm on a single split (`CALIBRATION_DEV` or `HELDOUT_EVAL`)
    under strict denominator preservation and equal-compute caps.
    """
    if target_split not in SPLITS:
        raise ValueError("INVALID_TARGET_SPLIT")
    if type(arm_id) is not str or not arm_id.strip():
        raise ValueError("ARM_ID_REQUIRED")
    if type(n_bootstrap) is not int or isinstance(n_bootstrap, bool) or not 100 <= n_bootstrap <= 20000:
        raise ValueError("INVALID_BOOTSTRAP_COUNT")

    thresh = gate0_contract["selective_decision_protocol"]["owner_preregistered_thresholds"]
    severe_delta = float(thresh["severe_error_delta_eV"])
    max_risk_cap = float(thresh["maximum_false_accept_risk"])
    min_cov_floor = float(thresh["minimum_coverage"])
    wall_cap = float(thresh["equal_compute_wall_seconds_cap_per_pathway"])
    cpu_cap = float(thresh["equal_compute_cpu_seconds_cap_per_pathway"])
    eval_cap = int(thresh["equal_compute_model_evaluations_cap_per_pathway"])

    expected_rows = {
        r["pathway_key"]: r for r in split_manifest["rows"] if r["split"] == target_split
    }
    if not expected_rows:
        raise ValueError("EMPTY_TARGET_SPLIT")
    if set(reference_barriers_eV.keys()) != set(expected_rows.keys()):
        raise ValueError("REFERENCE_KEYS_MUST_MATCH_EXACT_TARGET_SPLIT_ONLY")
    for pk, ref_v in reference_barriers_eV.items():
        if type(ref_v) not in (int, float) or isinstance(ref_v, bool) or not math.isfinite(ref_v):
            raise ValueError(f"NONFINITE_REFERENCE_BARRIER:{pk}")

    if len(pathway_records) != len(expected_rows):
        raise ValueError("DENOMINATOR_MISMATCH_MISSING_OR_EXTRA_PATHWAYS")

    seen: set[str] = set()
    audited: list[dict[str, Any]] = []
    status_counts: dict[str, int] = collections.Counter()
    budget_violations = 0
    total_wall = 0.0
    total_cpu = 0.0
    total_evals = 0

    for rec in pathway_records:
        if not isinstance(rec, Mapping):
            raise ValueError("RECORD_MUST_BE_MAPPING")
        pk = rec.get("pathway_key")
        if type(pk) is not str or pk not in expected_rows or pk in seen:
            raise ValueError(f"UNEXPECTED_OR_DUPLICATE_PATHWAY_KEY:{pk}")
        seen.add(pk)

        decision = rec.get("decision")
        outcome = rec.get("run_outcome")
        if decision not in DECISIONS:
            raise ValueError(f"INVALID_DECISION:{decision}")
        if outcome not in RUN_OUTCOMES:
            raise ValueError(f"INVALID_RUN_OUTCOME:{outcome}")

        wall_s = _check_finite_nonneg(rec.get("wall_seconds"), "wall_seconds")
        cpu_s = _check_finite_nonneg(rec.get("cpu_seconds"), "cpu_seconds")
        ev_cnt = rec.get("model_evaluations")
        if type(ev_cnt) is not int or isinstance(ev_cnt, bool) or ev_cnt < 0:
            raise ValueError("INVALID_MODEL_EVALUATIONS_INT")

        total_wall += wall_s
        total_cpu += cpu_s
        total_evals += ev_cnt

        over_budget = wall_s > wall_cap or cpu_s > cpu_cap or ev_cnt > eval_cap
        pred = rec.get("predicted_barrier_eV")
        if decision == "ACCEPT" and outcome != "CONVERGED":
            raise ValueError(f"FAILED_RUN_CANNOT_CLAIM_ACCEPT:{pk}")
        if decision == "ACCEPT":
            if type(pred) not in (int, float) or isinstance(pred, bool) or not math.isfinite(pred):
                raise ValueError(f"ACCEPTED_ROW_REQUIRES_FINITE_PREDICTION:{pk}")

        # Over-budget runs stay in denominator; an over-budget ACCEPT is demoted fail-closed
        effective_decision = decision
        if over_budget:
            budget_violations += 1
            status_counts["BUDGET_VIOLATION"] += 1
            if effective_decision == "ACCEPT":
                effective_decision = "ABSTAIN"
        else:
            status_counts[outcome] += 1

        abs_err: float | None = None
        severe_err: bool | None = None
        if effective_decision == "ACCEPT":
            assert pred is not None
            abs_err = abs(float(pred) - float(reference_barriers_eV[pk]))
            severe_err = bool(abs_err > severe_delta)

        audited.append(
            {
                "pathway_key": pk,
                "group_id": expected_rows[pk]["group_id"],
                "hop_class": expected_rows[pk]["hop_class"],
                "effective_decision": effective_decision,
                "over_budget": over_budget,
                "abs_error_eV": abs_err,
                "severe_error": severe_err,
            }
        )

    n_total = len(audited)
    accepted = [r for r in audited if r["effective_decision"] == "ACCEPT"]
    n_acc = len(accepted)
    n_abstain = sum(r["effective_decision"] == "ABSTAIN" for r in audited)
    n_escalate = sum(r["effective_decision"] == "REQUEST_HIGHER_FIDELITY" for r in audited)
    coverage = n_acc / n_total

    if n_acc == 0:
        emp_risk = None
        risk_status = "UNDEFINED_NOT_ZERO"
        mae_acc = None
    else:
        emp_risk = sum(1 for r in accepted if r["severe_error"]) / n_acc
        risk_status = "DEFINED"
        mae_acc = float(np.mean([r["abs_error_eV"] for r in accepted]))

    # Group-cluster bootstrap 95% CI
    by_group: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in audited:
        by_group[r["group_id"]].append(r)
    group_ids = sorted(by_group.keys())
    g_count = len(group_ids)
    g_totals = np.array([len(by_group[g]) for g in group_ids], dtype=float)
    g_accs = np.array(
        [sum(1 for r in by_group[g] if r["effective_decision"] == "ACCEPT") for g in group_ids],
        dtype=float,
    )
    g_severes = np.array(
        [
            sum(1 for r in by_group[g] if r["effective_decision"] == "ACCEPT" and r["severe_error"])
            for g in group_ids
        ],
        dtype=float,
    )

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, g_count, size=(n_bootstrap, g_count))
    boot_tot = g_totals[idx_mat].sum(axis=1)
    boot_acc = g_accs[idx_mat].sum(axis=1)
    boot_sev = g_severes[idx_mat].sum(axis=1)
    boot_cov = boot_acc / boot_tot
    cov_ci = [float(np.quantile(boot_cov, 0.025)), float(np.quantile(boot_cov, 0.975))]

    valid_risk_boots = boot_sev[boot_acc > 0] / boot_acc[boot_acc > 0]
    if n_acc == 0 or len(valid_risk_boots) < max(10, n_bootstrap // 2):
        risk_ci = None
    else:
        risk_ci = [float(np.quantile(valid_risk_boots, 0.025)), float(np.quantile(valid_risk_boots, 0.975))]

    meets_constraints = (
        n_acc > 0
        and coverage >= min_cov_floor
        and emp_risk is not None
        and emp_risk <= max_risk_cap
    )

    return {
        "schema_version": SCHEMA,
        "arm_id": arm_id,
        "target_split": target_split,
        "gate0_contract_sha256": gate0_contract["contract_canonical_sha256"],
        "planned_pathways": n_total,
        "disjoint_groups": g_count,
        "accepted_pathways": n_acc,
        "abstained_pathways": n_abstain,
        "requested_higher_fidelity_pathways": n_escalate,
        "budget_violation_pathways": budget_violations,
        "effective_status_counts": dict(sorted(status_counts.items())),
        "coverage": coverage,
        "coverage_cluster_bootstrap_95ci": cov_ci,
        "false_accept_risk": emp_risk,
        "false_accept_risk_status": risk_status,
        "false_accept_risk_cluster_bootstrap_95ci": risk_ci,
        "accepted_mae_eV": mae_acc,
        "all_abstain_failure": n_acc == 0,
        "meets_coverage_and_risk_constraints": meets_constraints,
        "compute_cost_totals": {
            "wall_seconds": round(total_wall, 6),
            "cpu_seconds": round(total_cpu, 6),
            "model_evaluations": total_evals,
        },
        "_audited_by_key": {r["pathway_key"]: r for r in audited},
    }


def compare_paired_selective_arms(
    candidate_eval: Mapping[str, Any],
    baseline_eval: Mapping[str, Any],
    *,
    gate0_contract: Mapping[str, Any],
    n_bootstrap: int = 2000,
    n_permutations: int = 2000,
    seed: int = 20260212,
) -> dict[str, Any]:
    """Paired group-cluster comparison of candidate policy vs frozen baseline arm."""
    if (
        candidate_eval["target_split"] != baseline_eval["target_split"]
        or candidate_eval["gate0_contract_sha256"] != gate0_contract["contract_canonical_sha256"]
        or baseline_eval["gate0_contract_sha256"] != gate0_contract["contract_canonical_sha256"]
    ):
        raise ValueError("PAIRED_COMPARISON_CONTEXT_MISMATCH")

    cand_map = candidate_eval["_audited_by_key"]
    base_map = baseline_eval["_audited_by_key"]
    if set(cand_map.keys()) != set(base_map.keys()):
        raise ValueError("PAIRED_DENOMINATOR_KEYS_MISMATCH")

    by_group: dict[str, list[str]] = collections.defaultdict(list)
    for pk, row in cand_map.items():
        by_group[row["group_id"]].append(pk)
    groups = sorted(by_group.keys())
    g_n = len(groups)

    c_acc = np.array([sum(cand_map[k]["effective_decision"] == "ACCEPT" for k in by_group[g]) for g in groups], dtype=float)
    c_sev = np.array([sum(bool(cand_map[k]["severe_error"]) for k in by_group[g] if cand_map[k]["effective_decision"] == "ACCEPT") for g in groups], dtype=float)
    b_acc = np.array([sum(base_map[k]["effective_decision"] == "ACCEPT" for k in by_group[g]) for g in groups], dtype=float)
    b_sev = np.array([sum(bool(base_map[k]["severe_error"]) for k in by_group[g] if base_map[k]["effective_decision"] == "ACCEPT") for g in groups], dtype=float)
    g_sz = np.array([len(by_group[g]) for g in groups], dtype=float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g_n, size=(n_bootstrap, g_n))
    ca_s = c_acc[idx].sum(axis=1)
    cs_s = c_sev[idx].sum(axis=1)
    ba_s = b_acc[idx].sum(axis=1)
    bs_s = b_sev[idx].sum(axis=1)
    tot_s = g_sz[idx].sum(axis=1)

    cov_diff_boots = (ca_s - ba_s) / tot_s
    cov_diff_ci = [float(np.quantile(cov_diff_boots, 0.025)), float(np.quantile(cov_diff_boots, 0.975))]

    both_pos = (ca_s > 0) & (ba_s > 0)
    if np.sum(both_pos) >= max(10, n_bootstrap // 2):
        risk_diff_boots = (cs_s[both_pos] / ca_s[both_pos]) - (bs_s[both_pos] / ba_s[both_pos])
        risk_diff_ci = [float(np.quantile(risk_diff_boots, 0.025)), float(np.quantile(risk_diff_boots, 0.975))]
    else:
        risk_diff_ci = None

    # Paired group-level sign-flip permutation test on excess severe false accepts per pathway
    obs_diff_per_group = (c_sev - b_sev)
    obs_sum = float(np.sum(obs_diff_per_group))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, g_n))
    perm_sums = signs @ obs_diff_per_group
    p_val_severe_count = float((1 + np.sum(np.abs(perm_sums) >= abs(obs_sum) - 1e-12)) / (n_permutations + 1))

    cand_risk = candidate_eval["false_accept_risk"]
    base_risk = baseline_eval["false_accept_risk"]
    cand_cov = float(candidate_eval["coverage"])
    base_cov = float(baseline_eval["coverage"])
    thresh = gate0_contract["selective_decision_protocol"]["owner_preregistered_thresholds"]
    risk_cap = float(thresh["maximum_false_accept_risk"])
    min_cov = float(thresh["minimum_coverage"])

    risk_diff = (cand_risk - base_risk) if (cand_risk is not None and base_risk is not None) else None
    cov_diff = cand_cov - base_cov

    # Strict Gate 2 superiority criterion (never passed by all-abstain)
    demonstrated = False
    win_mode = "NOT_DEMONSTRATED"
    if (
        not candidate_eval["all_abstain_failure"]
        and cand_cov >= min_cov
        and cand_risk is not None
    ):
        lower_risk_matched_cov = (
            base_risk is not None
            and cand_cov >= base_cov - 1e-9
            and cand_risk < base_risk
            and risk_diff_ci is not None
            and risk_diff_ci[1] < 0.0
        )
        higher_cov_within_risk_cap = (
            cand_risk <= risk_cap
            and cand_cov > base_cov
            and cov_diff_ci[0] > 0.0
        )
        risk_compliant_vs_violating_baseline = (
            cand_risk <= risk_cap
            and base_risk is not None
            and base_risk > risk_cap
            and risk_diff_ci is not None
            and risk_diff_ci[1] < 0.0
        )
        if lower_risk_matched_cov:
            demonstrated = True
            win_mode = "LOWER_FALSE_ACCEPT_RISK_AT_MATCHED_OR_HIGHER_COVERAGE"
        elif higher_cov_within_risk_cap:
            demonstrated = True
            win_mode = "HIGHER_COVERAGE_WITHIN_PREREGISTERED_RISK_CEILING"
        elif risk_compliant_vs_violating_baseline:
            demonstrated = True
            win_mode = "ENFORCED_RISK_CEILING_AGAINST_HIGH_RISK_UNFILTERED_BASELINE"

    return {
        "schema_version": "rhombus-0211-fp-deerr-paired-comparison-v1",
        "target_split": candidate_eval["target_split"],
        "candidate_arm_id": candidate_eval["arm_id"],
        "baseline_arm_id": baseline_eval["arm_id"],
        "candidate_coverage": cand_cov,
        "baseline_coverage": base_cov,
        "coverage_diff_candidate_minus_baseline": cov_diff,
        "coverage_diff_cluster_bootstrap_95ci": cov_diff_ci,
        "candidate_false_accept_risk": cand_risk,
        "baseline_false_accept_risk": base_risk,
        "false_accept_risk_diff_candidate_minus_baseline": risk_diff,
        "false_accept_risk_diff_cluster_bootstrap_95ci": risk_diff_ci,
        "paired_group_severe_accept_signflip_p_value": p_val_severe_count,
        "utility_outcome": "DEMONSTRATED" if demonstrated else "NOT_DEMONSTRATED",
        "win_mode": win_mode,
        "gate0_contract_sha256": gate0_contract["contract_canonical_sha256"],
        "report_digest_sha256": digest(
            {
                "split": candidate_eval["target_split"],
                "cand": candidate_eval["arm_id"],
                "base": baseline_eval["arm_id"],
                "cov_diff": round(cov_diff, 12),
                "risk_diff": round(risk_diff, 12) if risk_diff is not None else None,
            }
        ),
    }
