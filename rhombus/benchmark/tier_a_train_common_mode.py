"""TRAIN-only algebraic paired-model relative-profile agreement diagnostic.

Consumes the previously verified 0205 TRAIN profile-diagnostics JSON, not the
underlying ZIP, XYZ, checkpoint, or DFT labels. Describes *agreement of two
errors*, not source of error, model independence, confidence, or generalization.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from typing import Any, Mapping

INPUT_FILE_SHA256 = "a1a849ceb045c8cdbc380475a6d63b0e881b8e2208aeb54e54a19460142eab35"
PILOT_SHA256 = "51e546eef7413d7537907a4fdbdcfad2ee3d98b8b82f1cab3383ae3079703f1f"
REFERENCE_SHA256 = "ba8df89cfb87c02219057a022e3125f03f881800b535a1dfff5f3923d1d5dacf"
MODEL_HASHES = {
    "mp0a-small": "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736",
    "mpa0-medium": "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638",
}
TRAIN = frozenset((
    "mp-1186148_1_2_0_0_1", "mp-758202_0_1_1_1_0",
    "mp-765219_4_7_0_0_0", "mp-777350_8_5_1_-1_0",
))
SCHEMA = "rhombus-0205-train-two-model-common-mode-v1"
SOURCE_SCHEMA = "rhombus-0205-train-mace-profile-diagnostics-v1"
TOL = 2e-8


def _fail(message: str) -> None:
    raise ValueError(message)


def _number(v: Any, name: str) -> float:
    if type(v) not in (float, int) or not math.isfinite(v):
        _fail(f"NONFINITE_OR_NONNUMBER_{name}")
    return float(v)


def _vec(v: Any, name: str) -> list[float]:
    if type(v) is not list or len(v) != 5:
        _fail(f"INVALID_FIVE_IMAGE_VECTOR_{name}")
    return [_number(x, name) for x in v]


def _close(a: float, b: float, why: str) -> None:
    if not math.isclose(a, b, abs_tol=TOL, rel_tol=0):
        _fail(why)


def _rms(v: list[float]) -> float:
    return math.sqrt(sum(x*x for x in v) / len(v))


def read_json_strict(raw: bytes) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, value in items:
            if k in result:
                _fail("DUPLICATE_JSON_KEY")
            result[k] = value
        return result
    def reject(_: str) -> None:
        _fail("NONFINITE_JSON_CONSTANT")
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=reject)
    def validate(obj: Any) -> None:
        if type(obj) is float and not math.isfinite(obj):
            _fail("NONFINITE_JSON_NUMBER")
        if type(obj) is list:
            for x in obj: validate(x)
        if type(obj) is dict:
            for x in obj.values(): validate(x)
    validate(parsed)
    if type(parsed) is not dict:
        _fail("JSON_OBJECT_REQUIRED")
    return parsed


def _validate_row(r: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    reference = _vec(r.get("dft_relative_to_image0_eV"), "DFT")
    model = _vec(r.get("mace_relative_to_image0_eV"), "MACE")
    residual = _vec(r.get("relative_profile_error_eV"), "RESIDUAL")
    _close(reference[0], 0, "DFT_NOT_ANCHORED_TO_IMAGE_ZERO")
    _close(model[0], 0, "MACE_NOT_ANCHORED_TO_IMAGE_ZERO")
    for p, q, t in zip(reference, model, residual):
        _close(q-p, t, "PROFILE_RESIDUAL_INCONSISTENT")
    d_span = max(reference)-min(reference)
    m_span = max(model)-min(model)
    _close(d_span, _number(r.get("dft_reference_span_eV"), "DFT_SPAN"), "DFT_SPAN_TAMPERED")
    _close(m_span, _number(r.get("mace_predicted_span_eV"), "MACE_SPAN"), "MACE_SPAN_TAMPERED")
    _close(m_span-d_span, _number(r.get("signed_span_error_eV"), "SPAN_ERR"), "SPAN_ERROR_TAMPERED")
    _close(abs(m_span-d_span), _number(r.get("absolute_span_error_eV"), "ABS_ERR"), "ABS_ERROR_TAMPERED")
    _close(_rms(residual), _number(r.get("relative_profile_rmse_eV"), "REL_RMSE"), "RELATIVE_RMSE_TAMPERED")
    _close(residual[-1], _number(r.get("endpoint_delta_error_eV"), "ENDPOINT_ERROR"), "ENDPOINT_ERROR_TAMPERED")
    d_max, d_min = reference.index(max(reference)), reference.index(min(reference))
    m_max, m_min = model.index(max(model)), model.index(min(model))
    if r.get("dft_extrema") != {"max_image_index": d_max, "min_image_index": d_min}:
        _fail("DFT_EXTREMA_TAMPERED")
    if r.get("mace_extrema") != {"max_image_index": m_max, "min_image_index": m_min}:
        _fail("MODEL_EXTREMA_TAMPERED")
    if r.get("extrema_pair_changed") is not ((d_max, d_min) != (m_max, m_min)):
        _fail("EXTREMA_CHANGE_TAMPERED")
    fixed = (model[d_max] - model[d_min]) - d_span
    uplift = m_span - (model[d_max] - model[d_min])
    _close(fixed, _number(r.get("error_at_fixed_dft_extrema_eV"), "FIXED"), "FIXED_EXTREMA_ERROR_TAMPERED")
    _close(uplift, _number(r.get("extrema_reselection_uplift_eV"), "UPLIFT"), "UPLIFT_TAMPERED")
    if uplift < -TOL:
        _fail("NEGATIVE_UPLIFT")
    return reference, residual


def analyze_common_mode(profile: Mapping[str, Any], *, actual_input_sha256: str) -> dict[str, Any]:
    if type(profile) is not dict or actual_input_sha256 != INPUT_FILE_SHA256:
        _fail("ORIGINAL_DIAGNOSTIC_FILE_SHA_REQUIRED")
    for key, expected in {
        "schema_version": SOURCE_SCHEMA,
        "source_pilot_file_sha256": PILOT_SHA256,
        "source_reference_file_sha256": REFERENCE_SHA256,
        "model_checkpoints_sha256_reported": MODEL_HASHES,
        "result": "TRAIN_ONLY_DESCRIPTIVE_PROFILE_DIAGNOSTICS",
        "benchmark_status": "BENCHMARK_NOT_FROZEN",
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
        "production_status": "OFF",
        "total_successful_image_evaluations": 40,
        "validation_test_target_reads_by_this_analysis": 0,
        "model_inferences_by_this_analysis": 0,
        "diagnostics_are_causal_explanations": False,
    }.items():
        if profile.get(key) != expected:
            _fail(f"ORIGINAL_DIAGNOSTICS_IDENTITY_OR_STATUS_{key}")
    rows = profile.get("rows")
    if type(rows) is not list or len(rows) != 8:
        _fail("EXACTLY_EIGHT_TRAIN_ROWS_REQUIRED")
    grouped: dict[str, dict[str, dict[str, Any]]] = {e: {} for e in TRAIN}
    for row in rows:
        if type(row) is not dict:
            _fail("PROFILE_ROW_NOT_OBJECT")
        edge, model = row.get("edge_id"), row.get("model_id")
        if edge not in TRAIN or model not in MODEL_HASHES or model in grouped[edge]:
            _fail("UNEXPECTED_OR_DUPLICATED_TRAIN_ROW")
        dft, res = _validate_row(row)
        grouped[edge][model] = {"dft": dft, "res": res, "row": row}
    if any(set(by_model) != set(MODEL_HASHES) for by_model in grouped.values()):
        _fail("MISSING_MODEL_OR_EDGE")
    results = []
    for edge in sorted(TRAIN):
        small, medium = grouped[edge]["mp0a-small"], grouped[edge]["mpa0-medium"]
        for d, e in zip(small["dft"], medium["dft"]):
            _close(d, e, "SAME_EDGE_DFT_REFERENCE_DIFFERS_BY_MODEL")
        s, m = small["res"], medium["res"]
        common = [(a+b)/2 for a,b in zip(s,m)]
        half_difference = [(a-b)/2 for a,b in zip(s,m)]
        c_energy = sum(x*x for x in common[1:])
        v_energy = sum(x*x for x in half_difference[1:])
        # Parallelogram law. A descriptive two-model decomposition only.
        left = sum(x*x for x in s[1:]) + sum(x*x for x in m[1:])
        _close(left, 2*(c_energy+v_energy), "PAIR_ALGEBRA_INVALID")
        joint = c_energy + v_energy
        model_difference = [a-b for a,b in zip(s,m)]
        results.append({
            "edge_id": edge,
            "dft_span_eV": small["row"]["dft_reference_span_eV"],
            "small_span_error_eV": small["row"]["signed_span_error_eV"],
            "medium_span_error_eV": medium["row"]["signed_span_error_eV"],
            "both_models_overestimate_span": (small["row"]["signed_span_error_eV"] > 0 and medium["row"]["signed_span_error_eV"] > 0),
            "both_models_change_extrema": (small["row"]["extrema_pair_changed"] and medium["row"]["extrema_pair_changed"]),
            "shared_residual_profile_eV": common,
            "half_model_disagreement_profile_eV": half_difference,
            "model_minus_model_profile_eV": model_difference,
            "common_residual_rms_eV_images_1_to_4": math.sqrt(c_energy / 4),
            "model_difference_rms_eV_images_1_to_4": _rms(model_difference[1:]),
            "max_abs_model_difference_eV_images_1_to_4": max(abs(x) for x in model_difference[1:]),
            "max_abs_shared_residual_eV_images_1_to_4": max(abs(x) for x in common[1:]),
            "common_component_fraction_of_joint_squared_residuals": c_energy/joint if joint else None,
            "images_1_to_4_same_residual_sign": sum(1 for a,b in zip(s[1:],m[1:]) if (a>0 and b>0) or (a<0 and b<0)),
            "source_of_discrepancy_identified": False,
        })
    return {
        "schema_version": SCHEMA,
        "source_profile_diagnostics_file_sha256": actual_input_sha256,
        "source_pilot_file_sha256_reported": PILOT_SHA256,
        "source_reference_file_sha256_reported": REFERENCE_SHA256,
        "result": "TRAIN_ONLY_PAIRWISE_ERROR_AGREEMENT_OBSERVED",
        "selected_after_error_observation": True,
        "valid_benchmark_comparison": False,
        "model_independence_established": False,
        "geometric_causation_established": False,
        "applicability_by_edge": "UNKNOWN_NO_SPECIES_OR_LOCAL_GEOMETRY_IN_INPUT_REPORT",
        "element_coverage_by_model": "NOT_ASSESSED",
        "training_overlap": "UNKNOWN",
        "dft_neb_convergence": "UNKNOWN",
        "dft_energy_units": "EXTERNAL_ASSUMPTION_NOT_INDEPENDENTLY_VERIFIED",
        "model_inferences_by_this_analysis": 0,
        "validation_test_target_reads_by_this_analysis": 0,
        "benchmark_status": "BENCHMARK_NOT_FROZEN",
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
        "production_status": "OFF",
        "math_definition": "r_s=(M_s_i-M_s_0)-(D_i-D_0); r_m analogous; common=(r_s+r_m)/2; half_diff=(r_s-r_m)/2; fraction=sum(common[1:]^2)/(sum(common[1:]^2)+sum(half_diff[1:]^2))",
        "rows": results,
    }


def digest_bytes(raw: bytes) -> str:
    return sha256(raw).hexdigest()
