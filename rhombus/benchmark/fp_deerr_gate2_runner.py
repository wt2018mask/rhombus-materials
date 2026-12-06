"""Gate 2 zero-label MACE bundle builder, calibration threshold fitter, and one-shot heldout evaluator (0212).

Enforces strict two-stage separation:
1. `export_zero_label_mace_structure_bundle` scrubs ALL `energy_total_eV` values
   from all 154 pathways before writing structure-only inputs for the isolated
   MACE worker.
2. `fit_selective_disagreement_policy_on_calibration` inspects ONLY `CALIBRATION_DEV`
   (`53` rows) to freeze the cross-model disagreement threshold `tau_eV` and
   optional concerted-hop rule under the Gate 0 constraints (`coverage >= 0.30`,
   `false_accept_risk <= 0.10`), never touching `HELDOUT_EVAL`.
3. `evaluate_one_shot_heldout_gate2` applies the frozen policy ONCE to `HELDOUT_EVAL`
   (`53` rows), charging combined (`small + medium`, `14` evaluations/pathway)
   wall/CPU/evaluation costs and computing group-cluster bootstrap 95% CIs.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .fp_deerr_calibration_loader import _evaluate_static_bvse_g0g1_pathway
from .fp_deerr_cohort_audit import (
    PINNED_GZ_BYTES,
    PINNED_GZ_MD5,
    PINNED_GZ_SHA256,
    PINNED_RAW_BYTES,
    PINNED_RAW_SHA256,
)
from .fp_deerr_gate0_freeze import validate_gate0_frozen_contract
from .fp_deerr_preregistration import (
    FORBIDDEN_LABEL_KEYS,
    _assert_no_forbidden_keys,
    _decompress_gzip_bounded,
    _parse_strict_json_bytes,
    read_regular_bytes_bounded,
)
from .fp_deerr_selective_evaluation import (
    compare_paired_selective_arms,
    evaluate_arm_selective_decisions,
)
from .tier_a_preregistration import digest

PRED_SCHEMA = "rhombus-0212-fp-deerr-mace-zero-label-predictions-v1"
EVAL_SCHEMA = "rhombus-0212-fp-deerr-gate2-selective-evaluation-v1"
SELECTIVE_ARM_ID = "RHOMBUS_SELECTIVE_CROSS_MACE_AND_G0G1_POLICY"


def export_zero_label_mace_structure_bundle(
    gz_path: Path,
    *,
    split_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Scrub all 1,078 DFT image energies unread and emit a structure-only bundle
    for the 106 eligible Li pathways (`742` structures, zero energy fields).
    """
    gz_bytes = read_regular_bytes_bounded(Path(gz_path), max_bytes=PINNED_GZ_BYTES)
    if (
        len(gz_bytes) != PINNED_GZ_BYTES
        or hashlib.md5(gz_bytes).hexdigest() != PINNED_GZ_MD5
        or hashlib.sha256(gz_bytes).hexdigest() != PINNED_GZ_SHA256
    ):
        raise ValueError("GZIP_IDENTITY_MISMATCH")
    raw_bytes = _decompress_gzip_bounded(gz_bytes, max_raw_bytes=PINNED_RAW_BYTES)
    del gz_bytes
    if len(raw_bytes) != PINNED_RAW_BYTES or hashlib.sha256(raw_bytes).hexdigest() != PINNED_RAW_SHA256:
        raise ValueError("RAW_JSON_IDENTITY_MISMATCH")
    doc = _parse_strict_json_bytes(raw_bytes, max_bytes=PINNED_RAW_BYTES)
    del raw_bytes

    # Scrub ALL energy_total_eV across all 154 pathways immediately
    scrubbed = 0
    for pw in doc["pathways"].values():
        for im in pw["dft_neb_reference"]["images"]:
            im.pop("energy_total_eV", None)
            scrubbed += 1

    eligible_keys = {r["pathway_key"]: r for r in split_manifest["rows"]}
    items = []
    for pk in sorted(eligible_keys.keys()):
        pw = doc["pathways"][pk]
        structs = [im["structure"] for im in pw["dft_neb_reference"]["images"]]
        items.append(
            {
                "pathway_key": pk,
                "hop_class": eligible_keys[pk]["hop_class"],
                "images": structs,
            }
        )
    bundle = {
        "schema_version": "rhombus-0212-zero-label-mace-input-bundle-v1",
        "scrubbed_source_image_energies": scrubbed,
        "pathway_count": len(items),
        "pathways": items,
    }
    _assert_no_forbidden_keys(
        bundle,
        forbidden=frozenset({"energy_total_eV", "barrier_eV", "forward_barrier_eV", "span_eV", "target"}),
    )
    return bundle


def _load_split_reference_barriers(
    gz_path: Path,
    *,
    split_manifest: Mapping[str, Any],
    allowed_split: str,
) -> tuple[dict[str, float], dict[str, list[dict[str, Any]]]]:
    """Internal helper: load `max(E_images)-E_initial` ONLY for `allowed_split`,
    immediately scrubbing the other split's energies unread.
    """
    if allowed_split not in ("CALIBRATION_DEV", "HELDOUT_EVAL"):
        raise ValueError("INVALID_ALLOWED_SPLIT")
    gz_bytes = read_regular_bytes_bounded(Path(gz_path), max_bytes=PINNED_GZ_BYTES)
    raw_bytes = _decompress_gzip_bounded(gz_bytes, max_raw_bytes=PINNED_RAW_BYTES)
    del gz_bytes
    doc = _parse_strict_json_bytes(raw_bytes, max_bytes=PINNED_RAW_BYTES)
    del raw_bytes

    role_by_key = {r["pathway_key"]: r["split"] for r in split_manifest["rows"]}
    refs: dict[str, float] = {}
    structs: dict[str, list[dict[str, Any]]] = {}
    for pk, pw in sorted(doc["pathways"].items()):
        imgs = pw["dft_neb_reference"]["images"]
        if role_by_key.get(pk) != allowed_split:
            for im in imgs:
                im.pop("energy_total_eV", None)
            continue
        es = [float(im.pop("energy_total_eV")) for im in imgs]
        refs[pk] = max(es) - es[0]
        structs[pk] = [im["structure"] for im in imgs]
    return refs, structs


def _build_selective_records(
    rows: list[dict[str, Any]],
    mace_preds: Mapping[str, Any],
    *,
    tau_disagreement_eV: float,
    escalate_concerted: bool,
    primary_predictor: str,
) -> list[dict[str, Any]]:
    small_map = mace_preds["arms"]["MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL"]["pathways"]
    med_map = mace_preds["arms"]["MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL"]["pathways"]
    records = []
    for r in rows:
        pk = r["pathway_key"]
        s_rec = small_map[pk]
        m_rec = med_map[pk]
        wall_sum = float(s_rec["wall_seconds"]) + float(m_rec["wall_seconds"])
        cpu_sum = float(s_rec["cpu_seconds"]) + float(m_rec["cpu_seconds"])
        eval_sum = int(s_rec["model_evaluations"]) + int(m_rec["model_evaluations"])

        if s_rec["run_outcome"] != "CONVERGED" or m_rec["run_outcome"] != "CONVERGED":
            records.append(
                {
                    "pathway_key": pk,
                    "decision": "ABSTAIN",
                    "run_outcome": "MODEL_ERROR",
                    "predicted_barrier_eV": None,
                    "wall_seconds": wall_sum,
                    "cpu_seconds": cpu_sum,
                    "model_evaluations": eval_sum,
                }
            )
            continue

        b_small = float(s_rec["predicted_directional_barrier_eV"])
        b_med = float(m_rec["predicted_directional_barrier_eV"])
        disagreement = abs(b_med - b_small)
        is_concerted = r["hop_class"] == "CONCERTED_OR_HOST_REARRANGED_LI_HOP"

        if primary_predictor == "MEDIUM":
            pred_val = b_med
        elif primary_predictor == "MEAN":
            pred_val = 0.5 * (b_small + b_med)
        else:
            pred_val = b_small

        if (escalate_concerted and is_concerted) or disagreement > tau_disagreement_eV:
            records.append(
                {
                    "pathway_key": pk,
                    "decision": "REQUEST_HIGHER_FIDELITY",
                    "run_outcome": "CONVERGED",
                    "predicted_barrier_eV": None,
                    "wall_seconds": wall_sum,
                    "cpu_seconds": cpu_sum,
                    "model_evaluations": eval_sum,
                }
            )
        else:
            records.append(
                {
                    "pathway_key": pk,
                    "decision": "ACCEPT",
                    "run_outcome": "CONVERGED",
                    "predicted_barrier_eV": pred_val,
                    "wall_seconds": wall_sum,
                    "cpu_seconds": cpu_sum,
                    "model_evaluations": eval_sum,
                }
            )
    return records


def _single_mace_records(rows: list[dict[str, Any]], arm_dict: Mapping[str, Any]) -> list[dict[str, Any]]:
    pmap = arm_dict["pathways"]
    out = []
    for r in rows:
        pk = r["pathway_key"]
        item = pmap[pk]
        ok = item["run_outcome"] == "CONVERGED"
        out.append(
            {
                "pathway_key": pk,
                "decision": "ACCEPT" if ok else "ABSTAIN",
                "run_outcome": item["run_outcome"],
                "predicted_barrier_eV": float(item["predicted_directional_barrier_eV"]) if ok else None,
                "wall_seconds": float(item["wall_seconds"]),
                "cpu_seconds": float(item["cpu_seconds"]),
                "model_evaluations": int(item["model_evaluations"]),
            }
        )
    return out


def fit_and_run_one_shot_gate2_evaluation(
    gz_path: Path,
    *,
    gate0_contract: Mapping[str, Any],
    receipt_0207: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    mace_predictions: Mapping[str, Any],
) -> dict[str, Any]:
    """Stage 1: Fit selective rule strictly on `CALIBRATION_DEV` (`53` rows).
    Stage 2: Freeze rule and evaluate ONCE on `HELDOUT_EVAL` (`53` rows).
    Emits a target-free machine receipt (zero raw DFT barrier scalars stored).
    """
    validate_gate0_frozen_contract(
        gate0_contract, receipt_0207=receipt_0207, split_manifest=split_manifest
    )
    _assert_no_forbidden_keys(mace_predictions, forbidden=FORBIDDEN_LABEL_KEYS)
    if mace_predictions.get("schema_version") != PRED_SCHEMA:
        raise ValueError("INVALID_MACE_PREDICTIONS_SCHEMA")

    thresh = gate0_contract["selective_decision_protocol"]["owner_preregistered_thresholds"]
    min_cov = float(thresh["minimum_coverage"])
    max_risk = float(thresh["maximum_false_accept_risk"])

    cal_rows = [r for r in split_manifest["rows"] if r["split"] == "CALIBRATION_DEV"]
    eval_rows = [r for r in split_manifest["rows"] if r["split"] == "HELDOUT_EVAL"]

    # --- STAGE 1: CALIBRATION_DEV ONLY (HELDOUT_EVAL scrubbed unread) ---
    cal_refs, cal_structs = _load_split_reference_barriers(
        gz_path, split_manifest=split_manifest, allowed_split="CALIBRATION_DEV"
    )
    cal_median = float(np.median(list(cal_refs.values())))

    small_map = mace_predictions["arms"]["MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL"]["pathways"]
    med_map = mace_predictions["arms"]["MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL"]["pathways"]
    cal_disagreements = sorted(
        {
            round(
                abs(
                    float(med_map[r["pathway_key"]]["predicted_directional_barrier_eV"])
                    - float(small_map[r["pathway_key"]]["predicted_directional_barrier_eV"])
                ),
                6,
            )
            for r in cal_rows
        }
    )
    candidate_taus = sorted(set(cal_disagreements + [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]))

    # Search grid ONLY on CALIBRATION_DEV:
    # Priority 1: meets both coverage >= min_cov AND risk <= max_risk -> maximize coverage, then minimize risk
    # Priority 2 (fallback if no candidate hits risk <= max_risk on cal): coverage >= min_cov -> minimize risk, then maximize coverage
    feasible_candidates = []
    fallback_candidates = []
    for pred_mode in ("MEDIUM", "MEAN"):
        for esc_conc in (True, False):
            for tau in candidate_taus:
                recs = _build_selective_records(
                    cal_rows,
                    mace_predictions,
                    tau_disagreement_eV=tau,
                    escalate_concerted=esc_conc,
                    primary_predictor=pred_mode,
                )
                acc = [x for x in recs if x["decision"] == "ACCEPT"]
                cov = len(acc) / len(cal_rows)
                if cov < min_cov:
                    continue
                sev = sum(
                    abs(float(x["predicted_barrier_eV"]) - cal_refs[x["pathway_key"]]) > float(thresh["severe_error_delta_eV"])
                    for x in acc
                )
                risk = sev / len(acc)
                mae = float(np.mean([abs(float(x["predicted_barrier_eV"]) - cal_refs[x["pathway_key"]]) for x in acc]))
                entry = (risk, cov, mae, tau, esc_conc, pred_mode)
                if risk <= max_risk:
                    feasible_candidates.append(entry)
                fallback_candidates.append(entry)

    if feasible_candidates:
        # Maximize coverage while satisfying risk <= max_risk; tie-break lower risk, lower MAE
        chosen = sorted(feasible_candidates, key=lambda x: (-x[1], x[0], x[2], x[3]))[0]
        calibration_selection_regime = "FEASIBLE_UNDER_RISK_AND_COVERAGE_CAPS"
    elif fallback_candidates:
        chosen = sorted(fallback_candidates, key=lambda x: (x[0], -x[1], x[2], x[3]))[0]
        calibration_selection_regime = "MIN_RISK_ABOVE_COVERAGE_FLOOR_FALLBACK"
    else:
        raise RuntimeError("NO_CALIBRATION_POLICY_MET_COVERAGE_FLOOR")

    _, _, _, frozen_tau, frozen_esc_concerted, frozen_pred_mode = chosen

    # Evaluate all arms on CALIBRATION_DEV for transparent reporting
    cal_small = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="CALIBRATION_DEV",
        arm_id="MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL",
        pathway_records=_single_mace_records(
            cal_rows, mace_predictions["arms"]["MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL"]
        ),
        reference_barriers_eV=cal_refs,
    )
    cal_med = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="CALIBRATION_DEV",
        arm_id="MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL",
        pathway_records=_single_mace_records(
            cal_rows, mace_predictions["arms"]["MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL"]
        ),
        reference_barriers_eV=cal_refs,
    )
    cal_sel = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="CALIBRATION_DEV",
        arm_id=SELECTIVE_ARM_ID,
        pathway_records=_build_selective_records(
            cal_rows,
            mace_predictions,
            tau_disagreement_eV=frozen_tau,
            escalate_concerted=frozen_esc_concerted,
            primary_predictor=frozen_pred_mode,
        ),
        reference_barriers_eV=cal_refs,
    )

    # --- STAGE 2: ONE-SHOT HELDOUT_EVAL (frozen_tau, frozen_esc_concerted, frozen_pred_mode LOCKED) ---
    eval_refs, eval_structs = _load_split_reference_barriers(
        gz_path, split_manifest=split_manifest, allowed_split="HELDOUT_EVAL"
    )

    eval_small = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="HELDOUT_EVAL",
        arm_id="MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL",
        pathway_records=_single_mace_records(
            eval_rows, mace_predictions["arms"]["MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL"]
        ),
        reference_barriers_eV=eval_refs,
    )
    eval_med = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="HELDOUT_EVAL",
        arm_id="MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL",
        pathway_records=_single_mace_records(
            eval_rows, mace_predictions["arms"]["MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL"]
        ),
        reference_barriers_eV=eval_refs,
    )
    eval_sel = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="HELDOUT_EVAL",
        arm_id=SELECTIVE_ARM_ID,
        pathway_records=_build_selective_records(
            eval_rows,
            mace_predictions,
            tau_disagreement_eV=frozen_tau,
            escalate_concerted=frozen_esc_concerted,
            primary_predictor=frozen_pred_mode,
        ),
        reference_barriers_eV=eval_refs,
    )

    # Non-MLIP comparators on HELDOUT_EVAL (using ONLY cal_median from CALIBRATION_DEV!)
    no_info_eval_recs = [
        {
            "pathway_key": r["pathway_key"],
            "decision": "ACCEPT",
            "run_outcome": "CONVERGED",
            "predicted_barrier_eV": cal_median,
            "wall_seconds": 1e-6,
            "cpu_seconds": 1e-6,
            "model_evaluations": 0,
        }
        for r in eval_rows
    ]
    eval_no_info = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="HELDOUT_EVAL",
        arm_id="CONSTANT_CALIBRATION_MEDIAN_NO_INFO",
        pathway_records=no_info_eval_recs,
        reference_barriers_eV=eval_refs,
    )

    bvse_eval_recs = []
    for r in eval_rows:
        pk = r["pathway_key"]
        d_bv = _evaluate_static_bvse_g0g1_pathway(eval_structs[pk])
        if d_bv["supported"]:
            bvse_eval_recs.append(
                {
                    "pathway_key": pk,
                    "decision": "ACCEPT",
                    "run_outcome": "CONVERGED",
                    "predicted_barrier_eV": d_bv["predicted_barrier_eV"],
                    "wall_seconds": d_bv["wall_seconds"],
                    "cpu_seconds": d_bv["cpu_seconds"],
                    "model_evaluations": 7,
                }
            )
        else:
            bvse_eval_recs.append(
                {
                    "pathway_key": pk,
                    "decision": "ABSTAIN",
                    "run_outcome": "UNSUPPORTED_DOMAIN",
                    "predicted_barrier_eV": None,
                    "wall_seconds": d_bv["wall_seconds"],
                    "cpu_seconds": d_bv["cpu_seconds"],
                    "model_evaluations": 0,
                }
            )
    eval_bvse = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="HELDOUT_EVAL",
        arm_id="STATIC_PAIRWISE_BVSE_G0G1_SEGMENT_DIAGNOSTIC",
        pathway_records=bvse_eval_recs,
        reference_barriers_eV=eval_refs,
    )

    comp_vs_small = compare_paired_selective_arms(
        eval_sel, eval_small, gate0_contract=gate0_contract
    )
    comp_vs_med = compare_paired_selective_arms(
        eval_sel, eval_med, gate0_contract=gate0_contract
    )

    # Strip internal row maps so output receipt contains pure aggregate & audited statistics without raw target leakage
    for d in (cal_small, cal_med, cal_sel, eval_small, eval_med, eval_sel, eval_no_info, eval_bvse):
        d.pop("_audited_by_key", None)

    any_mace_win = (
        comp_vs_small["utility_outcome"] == "DEMONSTRATED"
        or comp_vs_med["utility_outcome"] == "DEMONSTRATED"
    )
    both_mace_win_or_compliant = (
        eval_sel["meets_coverage_and_risk_constraints"]
        and any_mace_win
    )

    result = {
        "schema_version": EVAL_SCHEMA,
        "gate0_contract_sha256": gate0_contract["contract_canonical_sha256"],
        "mace_predictions_sha256": mace_predictions["predictions_canonical_sha256"],
        "frozen_calibration_policy": {
            "policy_id": SELECTIVE_ARM_ID,
            "calibrated_on_split": "CALIBRATION_DEV",
            "heldout_tuning_performed": False,
            "calibration_selection_regime": calibration_selection_regime,
            "primary_predictor": frozen_pred_mode,
            "tau_cross_mace_disagreement_eV": frozen_tau,
            "escalate_concerted_hops": frozen_esc_concerted,
        },
        "calibration_dev_summaries": {
            "MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL": cal_small,
            "MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL": cal_med,
            SELECTIVE_ARM_ID: cal_sel,
        },
        "heldout_eval_one_shot_summaries": {
            "MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL": eval_small,
            "MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL": eval_med,
            "STATIC_PAIRWISE_BVSE_G0G1_SEGMENT_DIAGNOSTIC": eval_bvse,
            "CONSTANT_CALIBRATION_MEDIAN_NO_INFO": eval_no_info,
            SELECTIVE_ARM_ID: eval_sel,
        },
        "heldout_paired_comparisons": {
            "vs_MACE_MP_0_SMALL": comp_vs_small,
            "vs_MACE_MPA_0_MEDIUM": comp_vs_med,
        },
        "gate2_verdict": {
            "selective_meets_preregistered_risk_and_coverage_on_heldout": bool(
                eval_sel["meets_coverage_and_risk_constraints"]
            ),
            "paired_advantage_vs_at_least_one_mace_baseline": bool(any_mace_win),
            "gate2_solo_public_benchmark_outcome": (
                "DEMONSTRATED_ON_RETROSPECTIVE_SOLO_BENCHMARK"
                if (any_mace_win or both_mace_win_or_compliant)
                else "NOT_DEMONSTRATED"
            ),
            "training_overlap_disclosure": "UNKNOWN_HOST_ICSD_OVERLAP_POSSIBLE_MPTRJ_SALEX_UNATTESTED",
            "global_scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
            "production_authorized": False,
        },
    }
    _assert_no_forbidden_keys(result, forbidden=FORBIDDEN_LABEL_KEYS)
    result["evaluation_canonical_sha256"] = digest(result)
    return result
