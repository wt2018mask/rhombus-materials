"""TRAIN-only fixed-geometry MACE-vs-DFT image-profile diagnostics.

This is an offline reader of *already generated* two JSON reports. It does not
open ZIPs, checkpoints, or trajectories, and never dispatches model calculations.
It separates energy-profile distortion at DFT-selected extrema from additional
span uplift caused by the model selecting different extrema. These are exact
algebraic diagnostics, not causal attributions or physical certification.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from typing import Any, Mapping

SCHEMA = "rhombus-0205-train-mace-profile-diagnostics-v1"
REFERENCE_SCHEMA = "rhombus-0205-four-train-reference-semantics-observation-v1"
PILOT_SCHEMA = "rhombus-0205-train-fixed-geometry-mace-pilot-v1"
SOURCE_SHA = "b7a99d89337902e9e1da319f57547170fdb132bf15bf6ffef03a0140e2207d7f"
REFERENCE_FILE_SHA = "ba8df89cfb87c02219057a022e3125f03f881800b535a1dfff5f3923d1d5dacf"
PLAN_SHA = "530dd9591098200bf78d2ed0d11d5e97b9a8af167f4fe892afc7c33cc04a869c"
MODEL_HASHES = {
    "mp0a-small": "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736",
    "mpa0-medium": "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638",
}
TRAIN = {
    "mp-1186148_1_2_0_0_1": (143, "b3d094506e93951b4aad0f7e834279ba2ebf6f2907a351765f6e1eca1ef5afea"),
    "mp-758202_0_1_1_1_0": (111, "27929b8388f11e9fd9b4394de0e088d81487ad03e05f5cc37e4d769930f11cfb"),
    "mp-765219_4_7_0_0_0": (89, "0d93bb1234d158d7aefaec4ec616c8686f9173202eccde72e710e6d9786c3486"),
    "mp-777350_8_5_1_-1_0": (135, "839e4f1482f5a20bb0bb699bb60a618fb2d2936d6331c182477f4d6abc95437c"),
}
TOL = 2e-8  # Float serialization and original 8-decimal-place XYZ energies.


def _fail(code: str) -> None:
    raise ValueError(code)


def _num(value: Any, label: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        _fail(f"{label}_MUST_BE_FINITE_NUMBER")
    return float(value)


def _close(actual: float, expected: float, code: str, tol: float = TOL) -> None:
    if abs(actual - expected) > tol:
        _fail(code)


def _energies(raw: Any, key: str) -> list[float]:
    if type(raw) is not list or len(raw) != 5:
        _fail(f"{key}_REQUIRES_FIVE_IMAGES")
    return [_num(x, key) for x in raw]


def _unique_max(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def _unique_min(values: list[float]) -> int:
    return min(range(len(values)), key=values.__getitem__)


def _one(reference: Mapping[str, Any], predicted: Mapping[str, Any]) -> dict[str, Any]:
    edge = reference["edge_id"]
    model = predicted["model_id"]
    dft = _energies(reference.get("relaxed_image_energy_eV_external_unit_assumption"), "DFT_ENERGIES")
    mace = _energies(predicted.get("energies_eV"), "MACE_ENERGIES")
    dft_span = max(dft) - min(dft)
    model_span = max(mace) - min(mace)
    reported_ref = _num(reference["reference_em_dft_eV"], "REFERENCE")
    _close(dft_span, reported_ref, "REFERENCE_EM_DFT_SPAN_MISMATCH")
    _close(_num(reference["relaxed_span_eV"], "REF_SPAN"), reported_ref, "REFERENCE_RELAXED_SPAN_MISMATCH")
    _close(_num(predicted["reference_span_eV"], "PRED_REF_SPAN"), reported_ref, "PILOT_REFERENCE_SPAN_MISMATCH")
    _close(_num(predicted["predicted_span_eV"], "PRED_SPAN"), model_span, "PREDICTED_SPAN_MISMATCH")
    _close(_num(predicted["signed_span_error_eV"], "SIGNED_ERROR"), model_span - dft_span, "SIGNED_ERROR_MISMATCH")
    _close(_num(predicted["absolute_span_error_eV"], "ABS_ERROR"), abs(model_span - dft_span), "ABS_ERROR_MISMATCH")

    a, b = _unique_max(dft), _unique_min(dft)
    c, d = _unique_max(mace), _unique_min(mace)
    if (predicted.get("max_image_index"), predicted.get("min_image_index")) != (c, d):
        _fail("PILOT_EXTREMA_INDEX_MISMATCH")
    if reference.get("max_image_index") != a or reference.get("min_image_index") != b:
        _fail("REFERENCE_EXTREMA_INDEX_MISMATCH")
    dft_rel = [x - dft[0] for x in dft]
    mace_rel = [x - mace[0] for x in mace]
    residuals = [m - q for m, q in zip(mace_rel, dft_rel)]
    # Identity: delta-span = (model_gap at DFT extremal indices - DFT_gap)
    #                      + (model_span - model_gap at DFT extremal indices).
    fixed = (mace[a] - mace[b]) - dft_span
    uplift = model_span - (mace[a] - mace[b])
    total = model_span - dft_span
    if uplift < -TOL or abs((fixed + uplift) - total) > TOL:
        _fail("EXTREMA_DECOMPOSITION_INVALID")
    idx = max(range(5), key=lambda i: abs(residuals[i]))
    return {
        "edge_id": edge, "model_id": model,
        "dft_reference_span_eV": reported_ref,
        "mace_predicted_span_eV": model_span,
        "signed_span_error_eV": total, "absolute_span_error_eV": abs(total),
        "dft_extrema": {"max_image_index": a, "min_image_index": b},
        "mace_extrema": {"max_image_index": c, "min_image_index": d},
        "extrema_pair_changed": (a, b) != (c, d),
        "error_at_fixed_dft_extrema_eV": fixed,
        "extrema_reselection_uplift_eV": max(0.0, uplift),
        "dft_relative_to_image0_eV": dft_rel,
        "mace_relative_to_image0_eV": mace_rel,
        "relative_profile_error_eV": residuals,
        "relative_profile_rmse_eV": math.sqrt(sum(x*x for x in residuals) / 5),
        "largest_relative_profile_error": {"image_index": idx, "signed_error_eV": residuals[idx]},
        "endpoint_delta_dft_eV": dft_rel[-1],
        "endpoint_delta_mace_eV": mace_rel[-1],
        "endpoint_delta_error_eV": residuals[-1],
        "dft_forward_discrete_eV": max(dft) - dft[0],
        "mace_forward_discrete_eV": max(mace) - mace[0],
    }


def analyze_pilot(reference: Mapping[str, Any], pilot: Mapping[str, Any], *,
                  source_pilot_file_sha256: str) -> dict[str, Any]:
    """Validate whole 4x2 denominator and compute non-causal, TRAIN-only diagnostics."""
    if type(reference) is not dict or type(pilot) is not dict:
        _fail("REPORT_OBJECTS_REQUIRED")
    if reference.get("schema_version") != REFERENCE_SCHEMA or pilot.get("schema_version") != PILOT_SCHEMA:
        _fail("UNKNOWN_REPORT_SCHEMA")
    if (reference.get("source_archive_sha256") != SOURCE_SHA
            or pilot.get("source_archive_sha256") != SOURCE_SHA):
        _fail("SOURCE_IDENTITY_MISMATCH")
    if pilot.get("reference_report_sha256") != REFERENCE_FILE_SHA or pilot.get("plan_sha256") != PLAN_SHA:
        _fail("PILOT_REPORT_OR_PLAN_IDENTITY_MISMATCH")
    if pilot.get("model_checkpoints_sha256") != MODEL_HASHES:
        _fail("MODEL_IDENTITY_MISMATCH")
    if (reference.get("scientific_status") != "SCIENTIFIC_NO_GO_ABSTAIN"
            or pilot.get("scientific_status") != "SCIENTIFIC_NO_GO_ABSTAIN"
            or reference.get("benchmark_status") != "BENCHMARK_NOT_FROZEN"
            or pilot.get("benchmark_status") != "BENCHMARK_NOT_FROZEN"
            or pilot.get("production_status") != "OFF"):
        _fail("SCIENTIFIC_CLAIM_PROMOTED")
    if (pilot.get("validation_test_target_reads") != 0
            or reference.get("validation_test_target_reads") != 0
            or pilot.get("result") != "SUCCEEDED"):
        _fail("NOT_COMPLETE_TRAIN_ONLY_PILOT")
    if (pilot.get("max_calculation_wall_s") != 900
            or not 0 <= _num(pilot.get("measured_post_preflight_wall_s"), "PILOT_WALL") <= 900):
        _fail("PILOT_TIME_BUDGET_MISMATCH")
    if (pilot.get("model_evaluations_minimum_completed") != 40
            or pilot.get("model_evaluations_may_be_unknown_on_failure") is not False):
        _fail("MODEL_EVALUATION_DENOMINATOR_INVALID")
    ref_rows, pred_rows = reference.get("rows"), pilot.get("rows")
    if type(ref_rows) is not list or len(ref_rows) != 4 or type(pred_rows) is not list or len(pred_rows) != 8:
        _fail("EXACT_FOUR_TRAIN_EIGHT_JOBS_REQUIRED")
    references: dict[str, dict[str, Any]] = {}
    for row in ref_rows:
        if type(row) is not dict:
            _fail("REFERENCE_ROW_OBJECT_REQUIRED")
        edge = row.get("edge_id")
        if edge not in TRAIN or edge in references or row.get("group") != "TRAIN_ONLY":
            _fail("REFERENCE_TRAIN_ALLOWLIST_OR_DUPLICATE")
        atom_count, digest = TRAIN[edge]
        if row.get("atoms") != atom_count or row.get("images") != 5 or row.get("raw_relaxed_sha256") != digest:
            _fail("REFERENCE_GEOMETRY_IDENTITY_MISMATCH")
        references[edge] = row
    if set(references) != set(TRAIN):
        _fail("REFERENCE_TRAIN_INCOMPLETE")

    seen: set[tuple[str, str]] = set()
    results = []
    totals: dict[str, dict[str, Any]] = {}
    for row in pred_rows:
        if type(row) is not dict:
            _fail("PILOT_ROW_OBJECT_REQUIRED")
        key = (row.get("model_id"), row.get("edge_id"))
        if key[0] not in MODEL_HASHES or key[1] not in TRAIN or key in seen:
            _fail("PILOT_TRAIN_ALLOWLIST_OR_DUPLICATE")
        seen.add(key)
        if row.get("status") != "SUCCEEDED" or row.get("successful_evaluations") != 5:
            _fail("PILOT_INCOMPLETE_JOB")
        # Cost observations are not used as indicators of model quality.
        for field in ("evaluation_wall_s", "model_load_wall_s", "wall_s", "worker_cpu_s", "peak_rss_kib"):
            if _num(row.get(field), field) < 0:
                _fail("NEGATIVE_COST_OR_MEMORY")
        results.append(_one(references[key[1]], row))
    if seen != {(model, edge) for model in MODEL_HASHES for edge in TRAIN}:
        _fail("PILOT_EIGHT_JOB_DENOMINATOR_INCOMPLETE")

    summary = pilot.get("model_summaries")
    if type(summary) is not dict or set(summary) != set(MODEL_HASHES):
        _fail("MODEL_SUMMARIES_MISSING")
    for model in MODEL_HASHES:
        rs = [x for x in results if x["model_id"] == model]
        errs = [x["signed_span_error_eV"] for x in rs]
        abs_errs = [abs(x) for x in errs]
        reported = summary[model]
        if (type(reported) is not dict or reported.get("successful_edges") != 4
                or reported.get("planned_edges") != 4 or reported.get("planned_image_evaluations") != 20
                or reported.get("successful_image_evaluations_known") != 20
                or reported.get("failed_or_not_run_edges") != 0
                or reported.get("valid_complete_denominator") is not True):
            _fail("PILOT_MODEL_DENOMINATOR_MISMATCH")
        mae = sum(abs_errs) / 4
        rmse = math.sqrt(sum(x*x for x in errs) / 4)
        _close(_num(reported.get("MAE_eV_on_successes_only"), "MAE"), mae, "PILOT_MAE_MISMATCH")
        _close(_num(reported.get("RMSE_eV_on_successes_only"), "RMSE"), rmse, "PILOT_RMSE_MISMATCH")
        _close(_num(reported.get("max_abs_error_eV_on_successes_only"), "MAXERR"), max(abs_errs), "PILOT_MAXERR_MISMATCH")
        model_raw = [r for r in pred_rows if r["model_id"] == model]
        totals[model] = {
            "edges": 4, "image_evaluations": 20,
            "mae_eV": mae, "rmse_eV": rmse, "max_abs_error_eV": max(abs_errs),
            "sum_job_wall_s": sum(r["wall_s"] for r in model_raw),
            "sum_model_load_wall_s": sum(r["model_load_wall_s"] for r in model_raw),
            "sum_evaluation_wall_s": sum(r["evaluation_wall_s"] for r in model_raw),
            "sum_worker_cpu_s": sum(r["worker_cpu_s"] for r in model_raw),
            "max_worker_peak_rss_kib": max(r["peak_rss_kib"] for r in model_raw),
            "two_largest_absolute_error_share": sum(sorted(abs_errs, reverse=True)[:2]) / sum(abs_errs) if sum(abs_errs) else None,
            "extrema_reselection_cases": sum(x["extrema_pair_changed"] for x in rs),
        }
    by_edge = {e: {m: next(x for x in results if x["edge_id"] == e and x["model_id"] == m)
                   for m in MODEL_HASHES} for e in TRAIN}
    medium_wins = sum(by_edge[e]["mpa0-medium"]["absolute_span_error_eV"] < by_edge[e]["mp0a-small"]["absolute_span_error_eV"] for e in TRAIN)
    small_wins = sum(by_edge[e]["mpa0-medium"]["absolute_span_error_eV"] > by_edge[e]["mp0a-small"]["absolute_span_error_eV"] for e in TRAIN)
    return {
        "schema_version": SCHEMA,
        "source_pilot_file_sha256": source_pilot_file_sha256,
        "source_reference_file_sha256": REFERENCE_FILE_SHA,
        "source_plan_file_sha256_reported": PLAN_SHA,
        "source_archive_sha256_reported": SOURCE_SHA,
        "model_checkpoints_sha256_reported": MODEL_HASHES.copy(),
        "result": "TRAIN_ONLY_DESCRIPTIVE_PROFILE_DIAGNOSTICS",
        "benchmark_status": "BENCHMARK_NOT_FROZEN",
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
        "production_status": "OFF",
        "total_successful_image_evaluations": 40,
        "validation_test_target_reads_by_this_analysis": 0,
        "model_inferences_by_this_analysis": 0,
        "reference_energy_unit": "eV (EXTERNAL_ASSUMPTION_NOT_INDEPENDENTLY_VERIFIED)",
        "comparison_type": "FIXED_DFT_RELAXED_GEOMETRIES_NO_NEB_OR_MLIP_RELAXATION",
        "decomposition": "delta_span = model_gap_at_DFT_extrema_minus_DFT_span + (model_span_minus_model_gap_at_DFT_extrema)",
        "diagnostics_are_causal_explanations": False,
        "model_summaries": totals,
        "paired_train_comparison": {
            "edges": 4, "medium_lower_abs_error_edges": medium_wins,
            "small_lower_abs_error_edges": small_wins,
            "mae_medium_minus_small_eV": totals["mpa0-medium"]["mae_eV"] - totals["mp0a-small"]["mae_eV"],
            "independent_generalization_claim": False,
            "matched_compute_budget_claim": False,
        },
        "rows": results,
    }


def read_json_strict(raw: bytes) -> dict[str, Any]:
    """Reject duplicate keys, NaN/Infinity and top-level non-object inputs."""
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in items:
            if k in out:
                _fail("DUPLICATE_JSON_KEY")
            out[k] = v
        return out
    def constant(_: str) -> None:
        _fail("NONFINITE_JSON_LITERAL")
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    def scan_finite(value: Any) -> None:
        if type(value) is float and not math.isfinite(value):
            _fail("NONFINITE_JSON_LITERAL")
        if type(value) is list:
            for child in value:
                scan_finite(child)
        if type(value) is dict:
            for child in value.values():
                scan_finite(child)
    scan_finite(parsed)
    if type(parsed) is not dict:
        _fail("JSON_REPORT_OBJECT_REQUIRED")
    return parsed


def digest_bytes(raw: bytes) -> str:
    return sha256(raw).hexdigest()
