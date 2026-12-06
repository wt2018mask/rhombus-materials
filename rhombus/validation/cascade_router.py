"""Two-stage fast-to-slow compute-saving cascade router & Pareto profiler (0216).

Solves the dual-evaluation compute overhead observed in 0212 (`3,732s` vs `2,657s`
for always running both MACE small and medium):
- Stage 1 executes ONLY the fast model (`fast_*` fields) plus zero-cost geometry/
  profile indicators (`stage1_uncertainty_score`) that are strictly observable
  BEFORE invoking the slow model (zero Stage-2 peeking!).
- Only the top-priority pathways within `stage2_budget_fraction` (ranked by
  deterministic `(stage1_uncertainty_score, pathway_id)`) invoke Stage 2 (`slow_*`).
- Pathways that invoke Stage 2 and exhibit `|slow_pred - fast_pred| > disagreement_tau`
  are escalated via `REQUEST_HIGHER_FIDELITY`; otherwise `slow_pred` is accepted.
- Pathways not routed to Stage 2 accept `fast_pred` at Stage-1 cost only (`0` slow
  CPU/wall/model evaluations billed!).
- Failed runs (`fast_outcome != CONVERGED` or invoked `slow_outcome != CONVERGED`)
  stay in the denominator and are fail-closed demoted to `ABSTAIN`.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from rhombus.benchmark.fp_deerr_preregistration import (
    FORBIDDEN_LABEL_KEYS,
    _assert_no_forbidden_keys,
    _parse_strict_json_bytes,
    read_regular_bytes_bounded,
)
from rhombus.benchmark.tier_a_preregistration import digest

CASCADE_PROFILE_SCHEMA = "rhombus-0216-two-stage-cascade-profile-v1"
FP_DEERR_CASCADE_PARETO_SCHEMA = "rhombus-0216-fp-deerr-calibration-cascade-pareto-v1"
MAX_CASCADE_ROWS = 10000


def _req_finite(val: Any, name: str, *, nonneg: bool = False) -> float:
    if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val):
        raise ValueError(f"FINITE_FLOAT_REQUIRED:{name}")
    f = float(val)
    if nonneg and f < 0.0:
        raise ValueError(f"NONNEGATIVE_FLOAT_REQUIRED:{name}")
    return f


def evaluate_two_stage_cascade_policy(
    rows: Sequence[Mapping[str, Any]],
    *,
    stage2_budget_fraction: float,
    disagreement_tau: float,
    severe_error_delta: float = 0.15,
) -> dict[str, Any]:
    """Evaluate a leak-free two-stage fast->slow cascade at a given Stage-2 query budget.

    Stage-2 routing uses `stage1_uncertainty_score` ONLY (never `slow_pred` or
    `reference_value`), guaranteeing causal Stage-1 realizability.
    """
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("ROWS_SEQUENCE_REQUIRED")
    if not 1 <= len(rows) <= MAX_CASCADE_ROWS:
        raise ValueError("NONEMPTY_BOUNDED_ROWS_REQUIRED")
    q_frac = _req_finite(stage2_budget_fraction, "stage2_budget_fraction")
    if not 0.0 <= q_frac <= 1.0:
        raise ValueError("STAGE2_BUDGET_FRACTION_MUST_BE_IN_0_1")
    tau = _req_finite(disagreement_tau, "disagreement_tau", nonneg=True)
    sev_delta = _req_finite(severe_error_delta, "severe_error_delta", nonneg=True)
    if sev_delta <= 0.0:
        raise ValueError("POSITIVE_SEVERE_ERROR_DELTA_REQUIRED")

    parsed_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    has_all_refs = True
    has_any_ref = False

    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ValueError("ROW_MAPPING_REQUIRED")
        pid = raw.get("pathway_key") or raw.get("record_id") or raw.get("candidate_id")
        if not isinstance(pid, str) or not pid.strip() or pid in seen_ids:
            raise ValueError(f"UNIQUE_NONEMPTY_ID_REQUIRED:{pid}")
        seen_ids.add(pid)

        f_out = str(raw.get("fast_outcome", "CONVERGED"))
        s_out = str(raw.get("slow_outcome", "CONVERGED"))
        f_cpu = _req_finite(raw.get("fast_cpu_seconds"), "fast_cpu_seconds", nonneg=True)
        f_wall = _req_finite(raw.get("fast_wall_seconds", f_cpu), "fast_wall_seconds", nonneg=True)
        s_cpu = _req_finite(raw.get("slow_cpu_seconds"), "slow_cpu_seconds", nonneg=True)
        s_wall = _req_finite(raw.get("slow_wall_seconds", s_cpu), "slow_wall_seconds", nonneg=True)

        f_evals = raw.get("fast_evaluations", 1)
        s_evals = raw.get("slow_evaluations", 1)
        if type(f_evals) is not int or isinstance(f_evals, bool) or f_evals < 0:
            raise ValueError("NONNEGATIVE_INT_FAST_EVALS_REQUIRED")
        if type(s_evals) is not int or isinstance(s_evals, bool) or s_evals < 0:
            raise ValueError("NONNEGATIVE_INT_SLOW_EVALS_REQUIRED")

        s1_unc = _req_finite(raw.get("stage1_uncertainty_score"), "stage1_uncertainty_score", nonneg=True)
        f_pred = _req_finite(raw["fast_pred"], "fast_pred") if f_out == "CONVERGED" else None
        s_pred = _req_finite(raw["slow_pred"], "slow_pred") if s_out == "CONVERGED" else None

        ref_val = raw.get("reference_value")
        if ref_val is None:
            has_all_refs = False
        else:
            ref_val = _req_finite(ref_val, "reference_value")
            has_any_ref = True

        parsed_rows.append(
            {
                "id": pid,
                "fast_outcome": f_out,
                "slow_outcome": s_out,
                "fast_pred": f_pred,
                "slow_pred": s_pred,
                "fast_cpu": f_cpu,
                "fast_wall": f_wall,
                "fast_evals": f_evals,
                "slow_cpu": s_cpu,
                "slow_wall": s_wall,
                "slow_evals": s_evals,
                "stage1_uncertainty_score": s1_unc,
                "reference_value": ref_val,
            }
        )

    if has_any_ref and not has_all_refs:
        raise ValueError("PARTIAL_REFERENCE_VALUES_FORBIDDEN")

    n_total = len(parsed_rows)
    k_stage2 = int(round(q_frac * n_total))
    k_stage2 = max(0, min(n_total, k_stage2))

    # Deterministic causal Stage-1 priority ranking (never looks at slow_pred or reference_value!)
    ranked_ids = [
        r["id"]
        for r in sorted(
            parsed_rows,
            key=lambda item: (-item["stage1_uncertainty_score"], item["id"]),
        )
    ]
    routed_to_stage2 = set(ranked_ids[:k_stage2])

    always_fast_cpu = sum(r["fast_cpu"] for r in parsed_rows)
    always_slow_cpu = sum(r["slow_cpu"] for r in parsed_rows)
    always_both_cpu = always_fast_cpu + always_slow_cpu

    cascade_cpu = 0.0
    cascade_wall = 0.0
    cascade_evals = 0
    stage2_invocations = 0
    accepted_count = 0
    abstained_count = 0
    escalated_count = 0
    abs_errors: list[float] = []
    severe_errors = 0
    decisions_out: list[dict[str, Any]] = []

    for r in sorted(parsed_rows, key=lambda item: item["id"]):
        pid = r["id"]
        cpu_used = r["fast_cpu"]
        wall_used = r["fast_wall"]
        evals_used = r["fast_evals"]

        if r["fast_outcome"] != "CONVERGED" or r["fast_pred"] is None:
            decision = "ABSTAIN"
            chosen_pred = None
            stage2_called = False
        elif pid not in routed_to_stage2:
            decision = "ACCEPT"
            chosen_pred = r["fast_pred"]
            stage2_called = False
        else:
            stage2_called = True
            stage2_invocations += 1
            cpu_used += r["slow_cpu"]
            wall_used += r["slow_wall"]
            evals_used += r["slow_evals"]
            if r["slow_outcome"] != "CONVERGED" or r["slow_pred"] is None:
                decision = "ABSTAIN"
                chosen_pred = None
            elif abs(r["slow_pred"] - r["fast_pred"]) > tau:
                decision = "REQUEST_HIGHER_FIDELITY"
                chosen_pred = None
            else:
                decision = "ACCEPT"
                chosen_pred = r["slow_pred"]

        cascade_cpu += cpu_used
        cascade_wall += wall_used
        cascade_evals += evals_used

        if decision == "ACCEPT":
            accepted_count += 1
            if has_all_refs:
                err = abs(float(chosen_pred) - float(r["reference_value"]))
                abs_errors.append(err)
                if err > sev_delta:
                    severe_errors += 1
        elif decision == "ABSTAIN":
            abstained_count += 1
        else:
            escalated_count += 1

        decisions_out.append(
            {
                "id": pid,
                "stage2_invoked": stage2_called,
                "decision": decision,
                "selected_prediction": round(chosen_pred, 6) if chosen_pred is not None else None,
                "cpu_seconds_billed": round(cpu_used, 6),
                "model_evaluations_billed": evals_used,
            }
        )

    coverage = accepted_count / n_total
    risk: float | None = None
    risk_status = "UNSCORED_ZERO_LABEL_MODE"
    mae: float | None = None
    if has_all_refs:
        if accepted_count == 0:
            risk = None
            risk_status = "UNDEFINED_NOT_ZERO"
        else:
            risk = severe_errors / accepted_count
            risk_status = "DEFINED"
            mae = sum(abs_errors) / accepted_count

    return {
        "schema_version": CASCADE_PROFILE_SCHEMA,
        "causal_stage1_routing_enforced": True,
        "stage2_peeking_performed": False,
        "parameters": {
            "stage2_budget_fraction": q_frac,
            "disagreement_tau": tau,
            "severe_error_delta": sev_delta,
        },
        "planned_pathways": n_total,
        "stage2_invocations": stage2_invocations,
        "stage2_invocation_fraction": stage2_invocations / n_total,
        "accepted_pathways": accepted_count,
        "abstained_pathways": abstained_count,
        "requested_higher_fidelity_pathways": escalated_count,
        "coverage": coverage,
        "all_abstain_failure": accepted_count == 0,
        "false_accept_risk": risk,
        "false_accept_risk_status": risk_status,
        "accepted_mae": mae,
        "compute_accounting": {
            "cascade_cpu_seconds": round(cascade_cpu, 6),
            "cascade_wall_seconds": round(cascade_wall, 6),
            "cascade_model_evaluations": cascade_evals,
            "always_fast_cpu_seconds": round(always_fast_cpu, 6),
            "always_slow_cpu_seconds": round(always_slow_cpu, 6),
            "always_both_cpu_seconds": round(always_both_cpu, 6),
            "cpu_savings_vs_always_both_fraction": (
                round(1.0 - (cascade_cpu / always_both_cpu), 6) if always_both_cpu > 0.0 else 0.0
            ),
            "cpu_savings_vs_always_slow_fraction": (
                round(1.0 - (cascade_cpu / always_slow_cpu), 6) if always_slow_cpu > 0.0 else 0.0
            ),
        },
        "decisions": decisions_out,
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }


def profile_cascade_pareto_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    budget_fractions: Sequence[float] = (0.0, 0.2, 0.35, 0.5, 0.75, 1.0),
    disagreement_tau: float = 0.073215,
    severe_error_delta: float = 0.15,
) -> dict[str, Any]:
    """Sweep Stage-2 query budgets and emit a compact cost-risk-coverage Pareto table."""
    if not budget_fractions:
        raise ValueError("NONEMPTY_BUDGET_FRACTIONS_REQUIRED")
    grid_points = []
    for q in budget_fractions:
        pt = evaluate_two_stage_cascade_policy(
            rows,
            stage2_budget_fraction=float(q),
            disagreement_tau=disagreement_tau,
            severe_error_delta=severe_error_delta,
        )
        summary_pt = {k: v for k, v in pt.items() if k != "decisions"}
        grid_points.append(summary_pt)

    cheaper_than_slow = [
        p
        for p in grid_points
        if p["compute_accounting"]["cpu_savings_vs_always_slow_fraction"] > 0.0
        and not p["all_abstain_failure"]
    ]
    out = {
        "schema_version": CASCADE_PROFILE_SCHEMA,
        "causal_stage1_routing_enforced": True,
        "heldout_tuning_performed": False,
        "grid_count": len(grid_points),
        "cheaper_than_single_slow_model_points": len(cheaper_than_slow),
        "pareto_grid": grid_points,
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    out["profile_canonical_sha256"] = digest({k: v for k, v in out.items()})
    return out


def build_fp_deerr_calibration_cascade_pareto(
    *,
    gz_path: Path,
    gate0_contract_path: Path,
    receipt_0207_path: Path,
    split_manifest_path: Path,
    mace_predictions_0212_path: Path,
    disagreement_tau_eV: float = 0.073215,
) -> dict[str, Any]:
    """Compute the FP-DeErr `CALIBRATION_DEV` (`53` rows) two-stage cascade Pareto receipt.

    Strictly scrubs all `371` `HELDOUT_EVAL` image energies unread in memory via
    `load_calibration_only_barriers_scrubbing_heldout` (`heldout_eval_accessed = False`).
    Stage-1 uncertainty uses ONLY `MACE-MP-0` small outputs and zero-label split
    metadata (`span_excess_eV + 0.05 * is_concerted + 0.10 * predicted_barrier_eV`).
    """
    from rhombus.benchmark.fp_deerr_calibration_loader import (
        load_calibration_only_barriers_scrubbing_heldout,
    )

    g0 = _parse_strict_json_bytes(
        read_regular_bytes_bounded(Path(gate0_contract_path), max_bytes=256 * 1024),
        max_bytes=256 * 1024,
    )
    r07 = _parse_strict_json_bytes(
        read_regular_bytes_bounded(Path(receipt_0207_path), max_bytes=256 * 1024),
        max_bytes=256 * 1024,
    )
    spl = _parse_strict_json_bytes(
        read_regular_bytes_bounded(Path(split_manifest_path), max_bytes=512 * 1024),
        max_bytes=512 * 1024,
    )
    preds = _parse_strict_json_bytes(
        read_regular_bytes_bounded(Path(mace_predictions_0212_path), max_bytes=2 * 1024 * 1024),
        max_bytes=2 * 1024 * 1024,
    )
    _assert_no_forbidden_keys(preds, forbidden=FORBIDDEN_LABEL_KEYS)

    cal_loaded = load_calibration_only_barriers_scrubbing_heldout(
        Path(gz_path),
        gate0_contract=g0,
        receipt_0207=r07,
        split_manifest=spl,
    )
    assert cal_loaded["heldout_eval_accessed"] is False
    cal_refs = cal_loaded["calibration_barriers_eV"]

    small_pws = preds["arms"]["MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL"]["pathways"]
    med_pws = preds["arms"]["MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL"]["pathways"]
    cal_meta = {r["pathway_key"]: r for r in spl["rows"] if r["split"] == "CALIBRATION_DEV"}

    severe_delta = float(
        g0["selective_decision_protocol"]["owner_preregistered_thresholds"]["severe_error_delta_eV"]
    )

    cascade_rows = []
    for pkey in sorted(cal_meta.keys()):
        sm = small_pws[pkey]
        md = med_pws[pkey]
        sm_bar = float(sm["predicted_directional_barrier_eV"])
        sm_span = float(sm["predicted_image_span_eV"])
        span_excess = max(0.0, sm_span - sm_bar)
        is_conc = 1.0 if cal_meta[pkey]["hop_class"] == "CONCERTED_OR_HOST_REARRANGED_LI_HOP" else 0.0
        # Pure Stage-1 score: reverse-well asymmetry + concerted indicator + barrier scale
        s1_score = span_excess + 0.05 * is_conc + 0.10 * abs(sm_bar)

        cascade_rows.append(
            {
                "pathway_key": pkey,
                "fast_outcome": sm["run_outcome"],
                "slow_outcome": md["run_outcome"],
                "fast_pred": sm_bar,
                "slow_pred": float(md["predicted_directional_barrier_eV"]),
                "fast_cpu_seconds": float(sm["cpu_seconds"]),
                "fast_wall_seconds": float(sm["wall_seconds"]),
                "fast_evaluations": int(sm["model_evaluations"]),
                "slow_cpu_seconds": float(md["cpu_seconds"]),
                "slow_wall_seconds": float(md["wall_seconds"]),
                "slow_evaluations": int(md["model_evaluations"]),
                "stage1_uncertainty_score": round(s1_score, 8),
                "reference_value": float(cal_refs[pkey]),
            }
        )

    grid_doc = profile_cascade_pareto_grid(
        cascade_rows,
        budget_fractions=(0.0, 0.15, 0.25, 0.35, 0.50, 0.75, 1.0),
        disagreement_tau=disagreement_tau_eV,
        severe_error_delta=severe_delta,
    )

    receipt = {
        "schema_version": FP_DEERR_CASCADE_PARETO_SCHEMA,
        "split_evaluated": "CALIBRATION_DEV",
        "heldout_eval_accessed": False,
        "heldout_scrubbed_image_count": cal_loaded["heldout_scrubbed_image_count"],
        "excluded_scrubbed_image_count": cal_loaded["excluded_scrubbed_image_count"],
        "new_model_inference_executed": False,
        "gate0_contract_sha256": g0["contract_canonical_sha256"],
        "mace_predictions_0212_sha256": preds["predictions_canonical_sha256"],
        "stage1_signal_formula": "max(0, small_span_eV - small_dir_barrier_eV) + 0.05*is_concerted + 0.10*abs(small_dir_barrier_eV)",
        "pareto_summary": grid_doc["pareto_grid"],
        "cheaper_than_single_medium_count": grid_doc["cheaper_than_single_slow_model_points"],
        "production_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    receipt["receipt_canonical_sha256"] = digest({k: v for k, v in receipt.items()})
    return receipt
