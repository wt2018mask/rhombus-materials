"""Gate 0 frozen benchmark contract for FP-DeErr directional discrete barriers (0210).

Binds:
- Pinned `0207` zero-label cohort receipt (`36e1199b...`: 154 total = 45 Na excluded +
  109 Li [98 clean + 8 concerted = 106 eligible; 3 excluded: `19991|1`, `247216|199`,
  `32326|103`]),
- Materialized `0210` 106-row zero-label leak-free split manifest (`CALIBRATION_DEV` vs
  `HELDOUT_EVAL`),
- Locally byte-verified baseline checkpoints (`MACE-MP-0` small `2ddb079c...`,
  `MACE-MPA-0` medium `75428afe...`) with explicit unsigned/unattested provenance flags
  and `UNKNOWN` `MPTrj`/`sAlex` host training overlap,
- Owner-approved Gate 0 preregistered decision & equal-compute thresholds.

Strictly preserves:
- `PRIMARY_OBSERVABLE = "DIRECTIONAL_DISCRETE_BARRIER"` (`max(E_images)-E_initial`),
- `CONVERGED_DFT_NEB_FORWARD_BARRIER` disqualification,
- `scientific_status = "SCIENTIFIC_NO_GO_ABSTAIN"`, `production_authorized = False`,
  and `execution_authorized = False` (Gate 2 compute requires separate per-run approval).
"""
from __future__ import annotations

import collections
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Mapping

from .fp_deerr_cohort_audit import (
    FP_DEERR_DOI,
    FP_DEERR_LICENSE,
    PINNED_GZ_MD5,
    PINNED_GZ_SHA256,
    PINNED_RAW_SHA256,
)
from .fp_deerr_preregistration import (
    DECISIONS,
    DISQUALIFIED_OBSERVABLE,
    EXCLUDED_LI_PATHWAYS,
    FORBIDDEN_LABEL_KEYS,
    OWNER_THRESHOLD_KEYS,
    PRIMARY_DEFINITION,
    PRIMARY_OBSERVABLE,
    _assert_no_forbidden_keys,
    read_regular_bytes_bounded,
     validate_zero_label_split_manifest,
    verify_0207_blind_receipt,
)
from .tier_a_budget_contract import MACE_MEDIUM_SHA256
from .tier_a_checkpoint_supply import ASSET_INVENTORY, MEDIUM_ID, SMALL_ID, SMALL_THIRD_PARTY_SHA256
from .tier_a_preregistration import digest

SCHEMA = "rhombus-0210-fp-deerr-gate0-frozen-contract-v1"
_SHA_RE = re.compile(r"[0-9a-f]{64}\Z")

OWNER_APPROVED_THRESHOLDS_0210 = {
    "severe_error_delta_eV": 0.15,
    "maximum_false_accept_risk": 0.10,
    "minimum_coverage": 0.30,
    "equal_compute_wall_seconds_cap_per_pathway": 120.0,
    "equal_compute_cpu_seconds_cap_per_pathway": 240.0,
    "equal_compute_model_evaluations_cap_per_pathway": 400,
}


def verify_mace_release_model_bytes_offline(
    *,
    small_model_path: Path,
    medium_model_path: Path,
) -> dict[str, dict[str, Any]]:
    """Verify exact local model file sizes and SHA-256 digests without deserializing."""
    spec_small = ASSET_INVENTORY[SMALL_ID]
    spec_med = ASSET_INVENTORY[MEDIUM_ID]

    raw_small = read_regular_bytes_bounded(Path(small_model_path), max_bytes=spec_small["size_bytes"])
    if len(raw_small) != spec_small["size_bytes"]:
        raise ValueError("SMALL_MACE_BYTE_SIZE_MISMATCH")
    sha_small = hashlib.sha256(raw_small).hexdigest()
    del raw_small
    if sha_small != SMALL_THIRD_PARTY_SHA256:
        raise ValueError("SMALL_MACE_SHA256_MISMATCH")

    raw_med = read_regular_bytes_bounded(Path(medium_model_path), max_bytes=spec_med["size_bytes"])
    if len(raw_med) != spec_med["size_bytes"]:
        raise ValueError("MEDIUM_MACE_BYTE_SIZE_MISMATCH")
    sha_med = hashlib.sha256(raw_med).hexdigest()
    del raw_med
    if sha_med != MACE_MEDIUM_SHA256:
        raise ValueError("MEDIUM_MACE_SHA256_MISMATCH")

    return {
        "MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL": {
            "filename": spec_small["filename"],
            "size_bytes": spec_small["size_bytes"],
            "sha256": sha_small,
            "publisher_signature_verified": False,
            "attestation": "LOCAL_BYTES_MATCH_ENCCS_REFERENCE_NOT_UPSTREAM_SIGNED",
            "deserialized_or_executed": False,
        },
        "MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL": {
            "filename": spec_med["filename"],
            "size_bytes": spec_med["size_bytes"],
            "sha256": sha_med,
            "publisher_signature_verified": False,
            "attestation": "LOCAL_BYTES_MATCH_RHOMBUS_0200_PIN_NOT_UPSTREAM_SIGNED",
            "deserialized_or_executed": False,
        },
    }


def build_gate0_frozen_contract(
    *,
    receipt_0207: Mapping[str, Any],
    raw_receipt_0207_bytes: bytes | None = None,
    split_manifest: Mapping[str, Any],
    split_manifest_file_sha256: str,
    verified_model_bytes: Mapping[str, Mapping[str, Any]],
    owner_thresholds: Mapping[str, Any] = OWNER_APPROVED_THRESHOLDS_0210,
) -> dict[str, Any]:
    """Construct the immutable Gate 0 frozen contract for FP-DeErr discrete barriers."""
    _assert_no_forbidden_keys(receipt_0207, forbidden=FORBIDDEN_LABEL_KEYS)
    _assert_no_forbidden_keys(split_manifest, forbidden=FORBIDDEN_LABEL_KEYS)
    _assert_no_forbidden_keys(owner_thresholds, forbidden=FORBIDDEN_LABEL_KEYS)

    if _SHA_RE.fullmatch(str(split_manifest_file_sha256)) is None:
        raise ValueError("INVALID_SPLIT_MANIFEST_FILE_SHA256")

    rec_info = verify_0207_blind_receipt(receipt_0207, raw_file_bytes=raw_receipt_0207_bytes)
    split_summary = validate_zero_label_split_manifest(split_manifest)
    if split_summary["eligible_li_rows"] != 106:
        raise ValueError("GATE0_REQUIRES_COMPLETE_106_ELIGIBLE_LI_PATHWAYS")

    rows = split_manifest["rows"]
    clean_total = sum(r["hop_class"] == "CLEAN_SINGLE_LI_DIRECT_HOP" for r in rows)
    conc_total = sum(r["hop_class"] == "CONCERTED_OR_HOST_REARRANGED_LI_HOP" for r in rows)
    if clean_total != 98 or conc_total != 8:
        raise ValueError("SPLIT_STRATUM_COUNTS_MISMATCH_98_8")

    cal_clean = sum(
        r["split"] == "CALIBRATION_DEV" and r["hop_class"] == "CLEAN_SINGLE_LI_DIRECT_HOP"
        for r in rows
    )
    eval_clean = sum(
        r["split"] == "HELDOUT_EVAL" and r["hop_class"] == "CLEAN_SINGLE_LI_DIRECT_HOP"
        for r in rows
    )
    cal_groups = len({r["group_id"] for r in rows if r["split"] == "CALIBRATION_DEV"})
    eval_groups = len({r["group_id"] for r in rows if r["split"] == "HELDOUT_EVAL"})

    if type(dict(owner_thresholds)) is not dict or set(owner_thresholds) != set(OWNER_THRESHOLD_KEYS):
        raise ValueError("EXACT_SIX_OWNER_THRESHOLDS_REQUIRED")
    clean_thresholds: dict[str, float | int] = {}
    for k in OWNER_THRESHOLD_KEYS:
        val = owner_thresholds[k]
        if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"INVALID_THRESHOLD:{k}")
        if k in ("maximum_false_accept_risk", "minimum_coverage"):
            if not 0.0 < float(val) < 1.0:
                raise ValueError(f"PROBABILITY_OUT_OF_RANGE:{k}")
            clean_thresholds[k] = float(val)
        elif k == "equal_compute_model_evaluations_cap_per_pathway":
            if type(val) is not int or val <= 0:
                raise ValueError(f"POSITIVE_INT_REQUIRED:{k}")
            clean_thresholds[k] = int(val)
        else:
            if float(val) <= 0.0:
                raise ValueError(f"POSITIVE_FLOAT_REQUIRED:{k}")
            clean_thresholds[k] = float(val)

    req_models = {
        "MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL": (32_581_838, SMALL_THIRD_PARTY_SHA256),
        "MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL": (79_462_305, MACE_MEDIUM_SHA256),
    }
    if set(verified_model_bytes) != set(req_models):
        raise ValueError("BOTH_SMALL_AND_MEDIUM_MACE_BYTE_PINS_REQUIRED")
    for arm_id, (exp_sz, exp_sha) in req_models.items():
        entry = verified_model_bytes[arm_id]
        if (
            entry.get("size_bytes") != exp_sz
            or entry.get("sha256") != exp_sha
            or entry.get("publisher_signature_verified") is not False
            or entry.get("deserialized_or_executed") is not False
        ):
            raise ValueError(f"INVALID_MODEL_BYTE_VERIFICATION_RECORD:{arm_id}")

    contract = {
        "schema_version": SCHEMA,
        "decision_authority": "OWNER_APPROVED_GATE0_DIRECT_FREEZE_0210",
        "source_binding": {
            "doi": FP_DEERR_DOI,
            "license": FP_DEERR_LICENSE,
            "license_scope": "REFERENCE_EVALUATION",
            "gzip_md5": PINNED_GZ_MD5,
            "gzip_sha256": PINNED_GZ_SHA256,
            "uncompressed_json_sha256": PINNED_RAW_SHA256,
            "audit_receipt_0207_canonical_sha256": rec_info["receipt_canonical_sha256"],
        },
        "observable_contract": {
            "primary_observable": PRIMARY_OBSERVABLE,
            "primary_definition": PRIMARY_DEFINITION,
            "secondary_sensitivity_observable": "DISCRETE_IMAGE_SPAN",
            "secondary_definition": "max(E_images)-min(E_images)",
            "disqualified_observable": DISQUALIFIED_OBSERVABLE,
            "disqualification_reason": "REGULAR_NEB_PERP_FORCE_ONLY_NO_CLIMBING_IMAGE_SADDLE_OR_RAW_VASP_LOGS",
            "unit": "eV",
            "basis": "per_cell",
        },
        "cohort_and_split_binding": {
            "split_manifest_path": "data/development/fp_deerr_0210_zero_label_split_manifest_v1.json",
            "split_manifest_file_sha256": split_manifest_file_sha256,
            "manifest_rows_sha256": split_manifest["manifest_rows_sha256"],
            "total_provider_pathways": 154,
            "excluded_na_carrier_pathways": 45,
            "eligible_li_pathways": 106,
            "clean_single_li_direct_pathways": 98,
            "concerted_or_rearranged_direct_pathways": 8,
            "excluded_li_pathways": [dict(x) for x in EXCLUDED_LI_PATHWAYS],
            "disjoint_connected_component_groups": split_summary["disjoint_groups"],
            "calibration_dev_rows": split_summary["calibration_dev_rows"],
            "calibration_dev_clean_rows": cal_clean,
            "calibration_dev_groups": cal_groups,
            "heldout_eval_rows": split_summary["heldout_eval_rows"],
            "heldout_eval_clean_rows": eval_clean,
            "heldout_eval_groups": eval_groups,
            "target_energies_read": False,
            "heldout_eval_sealed": True,
        },
        "frozen_baselines_and_comparators": [
            {
                "arm_id": "MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL",
                "role": "STRONG_FROZEN_SINGLE_MODEL_BASELINE",
                "checkpoint_sha256": SMALL_THIRD_PARTY_SHA256,
                "size_bytes": 32_581_838,
                "checkpoint_attestation": "LOCAL_BYTES_MATCH_ENCCS_REFERENCE_NOT_UPSTREAM_SIGNED",
                "training_overlap": "UNKNOWN_HOST_ICSD_OVERLAP_POSSIBLE_MPTRJ_UNATTESTED",
            },
            {
                "arm_id": "MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL",
                "role": "STRONG_FROZEN_SINGLE_MODEL_BASELINE",
                "checkpoint_sha256": MACE_MEDIUM_SHA256,
                "size_bytes": 79_462_305,
                "checkpoint_attestation": "LOCAL_BYTES_MATCH_RHOMBUS_0200_PIN_NOT_UPSTREAM_SIGNED",
                "training_overlap": "UNKNOWN_HOST_ICSD_OVERLAP_POSSIBLE_MPTRJ_SALEX_UNATTESTED",
            },
            {
                "arm_id": "STATIC_PAIRWISE_BVSE_G0G1_SEGMENT_DIAGNOSTIC",
                "role": "CHEAP_DOMAIN_HEURISTIC_AND_G0G1_EDGE_COMPARATOR",
                "checkpoint_sha256": None,
                "size_bytes": None,
                "checkpoint_attestation": "DETERMINISTIC_CODE_PARAMETER_TABLE_UNQUALIFIED",
                "training_overlap": "NO_MLIP_PRETRAINING_OWNER_CONSTANTS_UNQUALIFIED",
            },
            {
                "arm_id": "CONSTANT_CALIBRATION_MEDIAN_NO_INFO",
                "role": "NO_INFORMATION_CALIBRATION_ONLY_COMPARATOR",
                "checkpoint_sha256": None,
                "size_bytes": None,
                "checkpoint_attestation": "CALIBRATION_SPLIT_FIT_ONLY_ZERO_HELDOUT_ACCESS",
                "training_overlap": "NONE_SYNTACTIC_NULL_BASELINE",
            },
        ],
        "selective_decision_protocol": {
            "decisions": list(DECISIONS),
            "owner_preregistered_thresholds": clean_thresholds,
            "all_abstain_is_failure": True,
            "failed_or_over_budget_runs_remain_in_denominator": True,
            "win_condition": (
                "PAIRED_LOWER_FALSE_ACCEPT_RISK_AT_MATCHED_COVERAGE_OR_"
                "HIGHER_COVERAGE_AT_PREREGISTERED_RISK_CEILING_EQUAL_BUDGET"
            ),
            "uncertainty_estimator": "GROUP_CLUSTER_BOOTSTRAP_AND_PAIRED_PERMUTATION_95CI",
            "heldout_one_shot_rule": "CALIBRATE_ON_CALIBRATION_DEV_ONLY_SCORE_HELDOUT_EVAL_ONCE",
        },
        "gate_state": {
            "gate0_scoped_status": "FROZEN_FOR_DIRECTIONAL_DISCRETE_BARRIER_SOLO_BENCHMARK",
            "converged_saddle_reference_status": "REFERENCE_INADMISSIBLE",
            "global_scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
            "production_status": "PRODUCTION_OFF",
            "execution_authorized": False,
        },
    }
    contract["contract_canonical_sha256"] = digest(
        {k: v for k, v in contract.items() if k != "contract_canonical_sha256"}
    )
    validate_gate0_frozen_contract(contract, receipt_0207=receipt_0207, split_manifest=split_manifest)
    return contract


def validate_gate0_frozen_contract(
    contract: Mapping[str, Any],
    *,
    receipt_0207: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed verifier for the frozen Gate 0 FP-DeErr discrete-barrier contract."""
    _assert_no_forbidden_keys(contract, forbidden=FORBIDDEN_LABEL_KEYS)
    if type(contract) is not dict or contract.get("schema_version") != SCHEMA:
        raise ValueError("INVALID_GATE0_CONTRACT_SCHEMA")
    if "contract_canonical_sha256" not in contract:
        raise ValueError("MISSING_CONTRACT_CANONICAL_SHA256")
    body = {k: v for k, v in contract.items() if k != "contract_canonical_sha256"}
    if contract["contract_canonical_sha256"] != digest(body):
        raise ValueError("GATE0_CONTRACT_CANONICAL_SHA256_MISMATCH")

    gs = contract.get("gate_state") or {}
    if (
        gs.get("gate0_scoped_status") != "FROZEN_FOR_DIRECTIONAL_DISCRETE_BARRIER_SOLO_BENCHMARK"
        or gs.get("converged_saddle_reference_status") != "REFERENCE_INADMISSIBLE"
        or gs.get("global_scientific_status") != "SCIENTIFIC_NO_GO_ABSTAIN"
        or gs.get("production_status") != "PRODUCTION_OFF"
        or gs.get("execution_authorized") is not False
    ):
        raise ValueError("UNAUTHORIZED_GATE_STATE_OR_EXECUTION_PROMOTION")

    oc = contract.get("observable_contract") or {}
    if (
        oc.get("primary_observable") != PRIMARY_OBSERVABLE
        or oc.get("primary_definition") != PRIMARY_DEFINITION
        or oc.get("disqualified_observable") != DISQUALIFIED_OBSERVABLE
    ):
        raise ValueError("OBSERVABLE_CONFLATION_OR_TAMPERING")

    rec_info = verify_0207_blind_receipt(receipt_0207)
    split_summary = validate_zero_label_split_manifest(split_manifest)
    csb = contract.get("cohort_and_split_binding") or {}
    if (
        contract.get("source_binding", {}).get("audit_receipt_0207_canonical_sha256")
        != rec_info["receipt_canonical_sha256"]
        or csb.get("manifest_rows_sha256") != split_manifest.get("manifest_rows_sha256")
        or csb.get("eligible_li_pathways") != 106
        or split_summary["eligible_li_rows"] != 106
        or csb.get("target_energies_read") is not False
        or csb.get("heldout_eval_sealed") is not True
    ):
        raise ValueError("COHORT_OR_SPLIT_BINDING_MISMATCH")

    arms = contract.get("frozen_baselines_and_comparators") or []
    by_arm = {a["arm_id"]: a for a in arms if isinstance(a, dict) and "arm_id" in a}
    if (
        by_arm.get("MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL", {}).get("checkpoint_sha256")
        != SMALL_THIRD_PARTY_SHA256
        or by_arm.get("MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL", {}).get("checkpoint_sha256")
        != MACE_MEDIUM_SHA256
    ):
        raise ValueError("FROZEN_MACE_BASELINE_PINS_MISMATCH")
    for mid in ("MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL", "MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL"):
        if not str(by_arm[mid].get("training_overlap", "")).startswith("UNKNOWN_"):
            raise ValueError("UNATTESTED_TRAINING_OVERLAP_CANNOT_BE_PROMOTED")

    sdp = contract.get("selective_decision_protocol") or {}
    thresh = sdp.get("owner_preregistered_thresholds") or {}
    if set(thresh) != set(OWNER_THRESHOLD_KEYS) or any(thresh[k] is None for k in OWNER_THRESHOLD_KEYS):
        raise ValueError("GATE0_THRESHOLDS_INCOMPLETE")

    return {
        "valid_gate0_frozen_contract": True,
        "contract_canonical_sha256": contract["contract_canonical_sha256"],
        "calibration_dev_rows": csb["calibration_dev_rows"],
        "heldout_eval_rows": csb["heldout_eval_rows"],
        "disjoint_groups": csb["disjoint_connected_component_groups"],
        "execution_authorized": False,
    }
