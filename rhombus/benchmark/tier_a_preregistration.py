"""Offline draft binding; hashes establish consistency, never trust or chronology.

Only metadata registries and existing non-executable budget drafts are accepted.
This module provides no execution, approval, target-reading or freeze operation.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from .tier_a_preflight import FIELDS, build_metadata_registry, select_train_only_pilot
from .tier_a_budget_contract import inspect_budget_draft
from .tier_a_model_neb_preflight import verify_pilot_input_binding
from .tier_a_publisher_method_audit import (compare_to_symmetric_tier_a_draft,
                                            PUBLISHER_NOTEBOOK_GIT_BLOB_OBSERVED)
from .tier_a_checkpoint_supply import inspect_supply
from .tier_a_selective_design import inspect_decision_design
from .tier_a_initial_geometry import _open_pinned_archive, inspect_initial_xyz_geometry
from .tier_a_preflight import INDEX_MEMBER, MAX_INDEX_BYTES, parse_index_allowlist
from .tier_a_model_neb_preflight import verify_local_binary_bytes
from .tier_a_checkpoint_supply import ASSET_INVENTORY, SMALL_ID, MEDIUM_ID
from .tier_a_publisher_method_audit import read_notebook_file

SCHEMA = "rhombus-0205-tier-a-preregistration-draft-v1"
MAX_BYTES = 4 * 1024 * 1024
OBSERVABLE = "max(E_images)-min(E_images); NONDIRECTIONAL; NO_TARGET_ACCESS"
BLOCKERS = (
    "OWNER_THRESHOLDS_UNSET", "NEB_NUMERIC_SETTINGS_UNSET", "BUDGET_CAPS_UNSET",
    "MODEL_CHECKPOINT_IDENTITY_UNVERIFIED", "RUNTIME_OR_ASE_VERSION_UNPINNED",
    "TRAINING_OVERLAP_UNKNOWN", "SOURCE_OR_SPLIT_INDEPENDENCE_UNPROVEN",
    "COMPARATOR_IMPLEMENTATION_MISSING", "PRECOMPUTATION_COST_UNATTESTED",
    "REFERENCE_COMPATIBILITY_UNVERIFIED", "PREREGISTRATION_TIME_ANCHOR_MISSING",
    "OWNER_APPROVAL_MISSING", "INITIAL_IMAGE_RECEIPT_UNVERIFIED",
    "SOURCE_RECEIPT_INDEPENDENTLY_UNVERIFIED", "STATISTICAL_PLAN_UNSET",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def parse_json(raw):
    if type(raw) is not bytes or len(raw) > MAX_BYTES:
        raise ValueError("INPUT_SIZE_OR_TYPE_INVALID")
    def invalid_constant(_):
        raise ValueError("NONFINITE_NUMBER")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=invalid_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("INVALID_JSON") from exc


def _registry(registry):
    if type(registry) is not dict or type(registry.get("rows")) is not list:
        raise ValueError("REGISTRY_OBJECT_REQUIRED")
    try:
        source = [{k: row[k] for k in FIELDS} for row in registry["rows"]]
        rebuilt = build_metadata_registry(source)
    except (KeyError, TypeError) as exc:
        raise ValueError("REGISTRY_ROWS_INVALID") from exc
    if registry != rebuilt:
        raise ValueError("REGISTRY_CONTRACT_MISMATCH")
    return select_train_only_pilot(rebuilt)


def _check_sources(registry, budget):
    if registry is None:
        if budget is not None:
            raise ValueError("BUDGET_REQUIRES_REGISTRY")
        return
    pilot = _registry(registry)
    if budget is not None:
        inspect_budget_draft(budget)
        if (budget["registry_rows_sha256"] != registry["rows_sha256"] or
            budget["pilot_selection_sha256"] != pilot["selection_sha256"] or
            [(e["edge_id"], e["group_id"]) for e in budget["edges"]] !=
            [(e["edge_id"], e["group_id"]) for e in pilot["selected"]]):
            raise ValueError("PILOT_REGISTRY_BINDING_MISMATCH")


def prepare_candidate(registry=None, budget=None):
    """Make a deterministic draft; no caller-supplied authority is accepted."""
    _check_sources(registry, budget)
    payload = {"schema_version": SCHEMA, "scope": "METADATA_ONLY_NO_TARGET_ACCESS",
               "observable": OBSERVABLE, "units": "eV",
               "registry": deepcopy(registry), "budget": deepcopy(budget),
               "source_hashes": {"registry": digest(registry) if registry is not None else None,
                                 "budget": digest(budget) if budget is not None else None},
               "disposition": "DRAFT_UNFROZEN", "benchmark": "BENCHMARK_NOT_FROZEN",
               "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN", "execution_authorized": False}
    return {"payload": payload, "payload_sha256": digest(payload)}


def inspect_candidate(document):
    if type(document) is not dict or set(document) != {"payload", "payload_sha256"}:
        raise ValueError("WRAPPER_EXACT_FIELDS_REQUIRED")
    p = document["payload"]
    fields = {"schema_version", "scope", "observable", "units", "registry", "budget",
              "source_hashes", "disposition", "benchmark", "scientific_status", "execution_authorized"}
    if type(p) is not dict or set(p) != fields:
        raise ValueError("PAYLOAD_EXACT_FIELDS_REQUIRED")
    if type(document["payload_sha256"]) is not str or document["payload_sha256"] != digest(p):
        raise ValueError("PAYLOAD_DIGEST_MISMATCH")
    if (p["schema_version"] != SCHEMA or p["scope"] != "METADATA_ONLY_NO_TARGET_ACCESS" or
        p["observable"] != OBSERVABLE or p["units"] != "eV" or
        p["disposition"] != "DRAFT_UNFROZEN" or p["benchmark"] != "BENCHMARK_NOT_FROZEN" or
        p["scientific_status"] != "SCIENTIFIC_NO_GO_ABSTAIN" or p["execution_authorized"] is not False):
        raise ValueError("SCIENTIFIC_CONTRACT_OR_AUTHORITY_VIOLATION")
    h = p["source_hashes"]
    if type(h) is not dict or set(h) != {"registry", "budget"}:
        raise ValueError("SOURCE_HASH_FIELDS_INVALID")
    for key in ("registry", "budget"):
        if h[key] != (digest(p[key]) if p[key] is not None else None):
            raise ValueError("SOURCE_DIGEST_MISMATCH")
    _check_sources(p["registry"], p["budget"])
    blockers = list(BLOCKERS)
    if p["registry"] is None:
        blockers.append("METADATA_REGISTRY_MISSING")
    if p["budget"] is None:
        blockers.append("BUDGET_DRAFT_MISSING")
    return {"schema_version": "rhombus-0205-tier-a-preregistration-inspection-v1",
            "candidate_sha256": document["payload_sha256"],
            "disposition": "DRAFT_UNFROZEN", "benchmark": "BENCHMARK_NOT_FROZEN",
            "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN", "execution_authorized": False,
            "blockers": sorted(blockers),
            "scope": "CONSISTENCY_ONLY_NOT_TRUTH_INDEPENDENCE_OR_CHRONOLOGY"}


def inspect_separate_receipts(document, *, initial=None, method=None, supply=None, design=None):
    """Compare separately supplied receipts; never treat their claims as attestations.

    The caller must retain these receipts independently. Comparing two mutable
    JSON documents does not verify original ZIP or model bytes, a publisher's
    signature, or time ordering. All scientific blockers consequently remain.
    """
    result = inspect_candidate(document)
    budget = document["payload"]["budget"]
    supplied = {"initial": initial, "method": method, "supply": supply, "design": design}
    if budget is None and any(v is not None for v in supplied.values()):
        raise ValueError("RECEIPTS_REQUIRE_BOUND_BUDGET")
    checked = {}
    if initial is not None:
        verify_pilot_input_binding(budget, initial)
        if initial["pinned_draft_sha256"] != digest(budget):
            raise ValueError("INITIAL_PINNED_DRAFT_HASH_MISMATCH")
        checked["initial"] = "CONSISTENT_RECEIPT_NOT_ORIGINAL_ZIP_VERIFICATION"
    if method is not None:
        method_fields = {"schema_version", "notebook_sha256", "git_blob_sha1",
                         "matches_observed_public_git_blob", "source_identity",
                         "notebook_optimized_code_executed", "model_loaded_or_executed",
                         "target_columns_or_trajectories_accessed", "source_function_defaults",
                         "observed_mace_small_float64_alias", "neb_construction", "run_calls",
                         "semantic_discrepancies", "scientific_status", "benchmark_status",
                         "execution_authorized"}
        if type(method) is not dict or set(method) != method_fields:
            raise ValueError("METHOD_RECEIPT_EXACT_FIELDS_REQUIRED")
        compare_to_symmetric_tier_a_draft(method, budget)
        if (method.get("matches_observed_public_git_blob") is not True or
                method.get("git_blob_sha1") != PUBLISHER_NOTEBOOK_GIT_BLOB_OBSERVED):
            raise ValueError("PUBLISHER_NOTEBOOK_BLOB_NOT_MATCHED")
        checked["method"] = "CONSISTENT_STATIC_CLAIM_NOT_NOTEBOOK_RESCAN"
    if supply is not None:
        # Without rereading actual model bytes accept only the existing
        # deterministic no-file review. Claimed local observations cannot
        # substitute for a fresh byte inspection.
        if supply != inspect_supply(budget):
            raise ValueError("SUPPLY_RECEIPT_REQUIRES_ACTUAL_BYTE_VERIFICATION")
        checked["supply"] = "CONSISTENT_NO_MODEL_BYTES_VERIFIED"
    if design is not None:
        state = inspect_decision_design(design, budget)
        if len(state["owner_thresholds_missing"]) != 5:
            raise ValueError("OWNER_THRESHOLDS_REQUIRE_SEPARATE_REVIEW")
        checked["design"] = "CONSISTENT_UNAPPROVED_DESIGN"
    result["separate_receipts"] = {
        name: {"sha256": digest(value) if value is not None else None,
               "status": checked.get(name, "MISSING")}
        for name, value in supplied.items()
    }
    result["model_inference_executed"] = False
    result["heldout_targets_read"] = False
    result["real_scientific_scoring_performed"] = False
    return result


def inspect_sources(document, *, archive, initial, small=None, medium=None, notebook=None):
    """Recheck original ZIP and only its index and four TRAIN initial members.

    All conclusions are byte/geometry observations, not scientific validation.
    """
    import stat
    from pathlib import Path
    state = inspect_separate_receipts(document, initial=initial)
    p = document["payload"]
    if p["registry"] is None or p["budget"] is None or initial is None:
        raise ValueError("SOURCE_REGISTRY_BUDGET_AND_INPUT_RECEIPT_REQUIRED")
    rows = []
    with _open_pinned_archive(Path(archive)) as z:
        found = [v for v in z.infolist() if v.filename == INDEX_MEMBER]
        if len(found) != 1 or found[0].is_dir() or found[0].file_size > MAX_INDEX_BYTES:
            raise ValueError("INDEX_MISSING_DUPLICATE_OR_OVERSIZED")
        with z.open(found[0]) as f:
            source = build_metadata_registry(parse_index_allowlist(f.read(MAX_INDEX_BYTES + 1)))
        if source != p["registry"]:
            raise ValueError("ORIGINAL_SOURCE_REGISTRY_MISMATCH")
        for edge in p["budget"]["edges"]:
            name = f'nebDFT2k/{edge["edge_id"]}_init.xyz'
            entries = [v for v in z.infolist() if v.filename == name]
            if len(entries) != 1:
                raise ValueError("INITIAL_MEMBER_MISSING_OR_DUPLICATE")
            info = entries[0]
            if (info.is_dir() or info.flag_bits & 1 or (info.external_attr >> 16) & 0o170000 not in (0, stat.S_IFREG)
                    or not 0 < info.file_size <= 8 * 1024 * 1024 or info.compress_size > 8 * 1024 * 1024):
                raise ValueError("INITIAL_MEMBER_UNSAFE")
            with z.open(info) as f:
                raw = f.read(8 * 1024 * 1024 + 1)
            if len(raw) != info.file_size or hashlib.sha256(raw).hexdigest() != edge["initial_images_sha256"]:
                raise ValueError("INITIAL_MEMBER_HASH_MISMATCH")
            geometry = inspect_initial_xyz_geometry(raw)
            if geometry["images"] != 5:
                raise ValueError("FIVE_INITIAL_IMAGES_REQUIRED")
            rows.append({"edge_id": edge["edge_id"], "group_id": edge["group_id"],
                         "initial_sha256": edge["initial_images_sha256"], **geometry})
    model_status = {}
    for role, path in ((SMALL_ID, small), (MEDIUM_ID, medium)):
        if path is None:
            model_status[role] = "MODEL_BYTES_NOT_VERIFIED"
        else:
            spec = ASSET_INVENTORY[role]
            verify_local_binary_bytes(Path(path), expected_sha256=spec["reference_sha256"],
                                      expected_size_bytes=spec["size_bytes"])
            model_status[role] = "MATCHED_BYTES_NOT_SIGNED"
    method_status = "NOTEBOOK_NOT_PROVIDED"
    if notebook is not None:
        audit = read_notebook_file(Path(notebook))
        if audit["matches_observed_public_git_blob"] is not True:
            raise ValueError("PUBLISHER_NOTEBOOK_BLOB_NOT_MATCHED")
        compare_to_symmetric_tier_a_draft(audit, p["budget"])
        method_status = "PUBLIC_BLOB_MATCH_STATIC_ONLY"
    state.update({"source_integrity": "LOCAL_SOURCE_BYTE_BINDING_VERIFIED",
                  "source_claim": "OWNER_BYTES_NOT_PUBLISHER_AUTHENTICATION",
                  "initial_geometry": rows, "model_bytes": model_status,
                  "notebook": method_status})
    return state
