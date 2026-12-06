"""Target-free Gate 0 split, baseline, and selective-risk preregistration for FP-DeErr.

Binds `DIRECTIONAL_DISCRETE_BARRIER` (`max(E_images) - E_initial`, `eV`,
`per_cell`) on regular-NEB Li pathways from `10.6084/m9.figshare.33332610.v2`
while strictly forbidding `CONVERGED_DFT_NEB_FORWARD_BARRIER` conflation and
any access to `energy_total_eV`, `target`, or `label` fields.

Supports:
1. Binding a non-executable preregistration contract draft (`BENCHMARK_NOT_FROZEN`)
   to the verified `0207` target-free audit receipt (`36e1199b...`), recording
   exact cohort exclusions (`19991|1`, `247216|199`, `32326|103`), strong frozen
   single-model baselines (`MACE-MP-0` small, `MACE-MPA-0` medium), cheap static
   and no-information comparators, and owner threshold placeholders.
2. Deterministic target-free group-disjoint split construction (`CALIBRATION_DEV`
   vs. `HELDOUT_EVAL`) over connected components of `(icsd_id, reduced_formula,
   candidate_fingerprint_v2_sha256, near_duplicate_structure_cluster)`, scrubbed
   of all energies prior to inspection, plus leak-free validation of split manifests
   and bounded, TOCTOU-guarded offline `.json.gz` materialization.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping
import zlib

from pymatgen.core import Structure

from rhombus.domain.structure_protocols import (
    CANDIDATE_FINGERPRINT_PROTOCOL_ID,
    NEAR_DUPLICATE_PROTOCOL_ID,
    near_duplicate_structure,
    structure_candidate_fingerprint_sha256,
)
from .fp_deerr_cohort_audit import (
    COLLAPSED_DISP_FLOOR_A,
    FP_DEERR_DOI,
    FP_DEERR_LICENSE,
    PINNED_GZ_BYTES,
    PINNED_GZ_MD5,
    PINNED_GZ_SHA256,
    PINNED_RAW_BYTES,
    PINNED_RAW_SHA256,
    SECONDARY_DISP_CEIL_A,
    _mic_displacements_angstrom,
)
from .tier_a_budget_contract import MACE_MEDIUM_SHA256
from .tier_a_preregistration import digest, parse_json

SCHEMA = "rhombus-0208-fp-deerr-discrete-preregistration-v1"
SPLIT_SCHEMA = "rhombus-0208-fp-deerr-zero-label-split-v1"
RECEIPT_0207_SCHEMA = "rhombus-0207-fp-deerr-target-free-audit-v1"
PINNED_0207_RECEIPT_FILE_SHA256 = (
    "36e1199be8bddba77e558ea91ed57dddbd8c2827d7aecbbe0a77cd2909298ab4"
)

PRIMARY_OBSERVABLE = "DIRECTIONAL_DISCRETE_BARRIER"
PRIMARY_DEFINITION = "max(E_images)-E_initial"
DISQUALIFIED_OBSERVABLE = "CONVERGED_DFT_NEB_FORWARD_BARRIER"

DECISIONS = ("ACCEPT", "ABSTAIN", "REQUEST_HIGHER_FIDELITY")
SPLITS = ("CALIBRATION_DEV", "HELDOUT_EVAL")

BASELINE_ARMS = (
    {
        "arm_id": "MACE_MP_0_SMALL_FROZEN_SINGLE_MODEL",
        "role": "STRONG_FROZEN_SINGLE_MODEL_BASELINE",
        "checkpoint_sha256": None,
        "checkpoint_attestation": "UNATTESTED_PUBLISHER_RELEASE_UNSIGNED_ENCCS_THIRD_PARTY_ONLY",
        "training_overlap": "UNKNOWN_HOST_ICSD_OVERLAP_POSSIBLE_MPTRJ_UNATTESTED",
    },
    {
        "arm_id": "MACE_MPA_0_MEDIUM_FROZEN_SINGLE_MODEL",
        "role": "STRONG_FROZEN_SINGLE_MODEL_BASELINE",
        "checkpoint_sha256": MACE_MEDIUM_SHA256,
        "checkpoint_attestation": "PINNED_RHOMBUS_0200_BYTES_MPTRJ_FRAME_SELECTION_UNATTESTED",
        "training_overlap": "UNKNOWN_HOST_ICSD_OVERLAP_POSSIBLE_MPTRJ_SALEX_UNATTESTED",
    },
    {
        "arm_id": "STATIC_PAIRWISE_BVSE_SEGMENT_DIAGNOSTIC",
        "role": "CHEAP_DOMAIN_HEURISTIC_COMPARATOR",
        "checkpoint_sha256": None,
        "checkpoint_attestation": "DETERMINISTIC_CODE_PARAMETER_TABLE_UNQUALIFIED",
        "training_overlap": "NO_MLIP_PRETRAINING_OWNER_CONSTANTS_UNQUALIFIED",
    },
    {
        "arm_id": "CONSTANT_MEDIAN_AND_RANDOM_RANK_NO_INFO",
        "role": "NO_INFORMATION_CALIBRATION_ONLY_COMPARATOR",
        "checkpoint_sha256": None,
        "checkpoint_attestation": "CALIBRATION_SPLIT_FIT_ONLY_ZERO_TEST_ACCESS",
        "training_overlap": "NONE_SYNTACTIC_NULL_BASELINE",
    },
)

EXCLUDED_LI_PATHWAYS = (
    {
        "pathway_key": "19991|1",
        "reduced_formula": "Li55La24Zr16O96",
        "reason": "EXCLUDED_ORIENTATION_UNRESOLVED",
    },
    {
        "pathway_key": "247216|199",
        "reduced_formula": "Li35Cu6(B2O5)12",
        "reason": "EXCLUDED_ORIENTATION_UNRESOLVED",
    },
    {
        "pathway_key": "32326|103",
        "reduced_formula": "Li55V4Ge8(PO16)4",
        "reason": "EXCLUDED_COLLAPSED_DFT_ENDPOINTS",
    },
)

EXCLUDED_LI_REASONS = frozenset(
    {"EXCLUDED_ORIENTATION_UNRESOLVED", "EXCLUDED_COLLAPSED_DFT_ENDPOINTS"}
)

OWNER_THRESHOLD_KEYS = (
    "severe_error_delta_eV",
    "maximum_false_accept_risk",
    "minimum_coverage",
    "equal_compute_wall_seconds_cap_per_pathway",
    "equal_compute_cpu_seconds_cap_per_pathway",
    "equal_compute_model_evaluations_cap_per_pathway",
)

FORBIDDEN_LABEL_KEYS = frozenset(
    {"energy_total_eV", "barrier_eV", "forward_barrier_eV", "span_eV", "target", "label"}
)
FORBIDDEN_SOURCE_ENERGY_KEYS = frozenset(
    {
        "energy_total_eV",
        "barrier_eV",
        "forward_barrier_eV",
        "reverse_barrier_eV",
        "activation_energy_eV",
        "span_eV",
        "target",
    }
)
_SHA_RE = re.compile(r"[0-9a-f]{64}\Z")
_MD5_RE = re.compile(r"[0-9a-f]{32}\Z")


def _assert_no_forbidden_keys(
    obj: Any, *, forbidden: frozenset[str] = FORBIDDEN_LABEL_KEYS
) -> None:
    if isinstance(obj, Mapping):
        bad = forbidden.intersection(obj.keys())
        if bad:
            raise ValueError("SEALED_OR_TARGET_DATA_FORBIDDEN")
        for val in obj.values():
            _assert_no_forbidden_keys(val, forbidden=forbidden)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _assert_no_forbidden_keys(item, forbidden=forbidden)


def _has_symlink_ancestor(path: Path) -> bool:
    cur = path
    while True:
        if cur.is_symlink():
            return True
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent


def read_regular_bytes_bounded(path: Path, *, max_bytes: int) -> bytes:
    """Read a regular non-symlink file via one descriptor with inode/size TOCTOU checks."""
    if type(max_bytes) is not int or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("INVALID_MAX_BYTES_CAP")
    p = Path(path)
    if _has_symlink_ancestor(p):
        raise ValueError("SYMLINK_PATH_REJECTED")
    try:
        st_before = os.stat(p, follow_symlinks=False)
    except OSError as exc:
        raise ValueError("INPUT_FILE_UNAVAILABLE") from exc
    if stat.S_ISLNK(st_before.st_mode) or not stat.S_ISREG(st_before.st_mode):
        raise ValueError("NON_REGULAR_INPUT_FILE")
    if st_before.st_size <= 0 or st_before.st_size > max_bytes:
        raise ValueError("INPUT_FILE_SIZE_OUT_OF_BOUNDS")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(p, flags)
    except OSError as exc:
        raise ValueError("INPUT_OPEN_FAILED") from exc
    with os.fdopen(fd, "rb") as handle:
        st_open = os.fstat(handle.fileno())
        if not stat.S_ISREG(st_open.st_mode):
            raise ValueError("NON_REGULAR_OPEN_DESCRIPTOR")
        if (
            (st_before.st_ino and st_open.st_ino and st_before.st_ino != st_open.st_ino)
            or st_before.st_dev != st_open.st_dev
            or st_open.st_size != st_before.st_size
        ):
            raise ValueError("INPUT_FILE_TOCTOU_SWAP_DETECTED")
        raw = handle.read(max_bytes + 1)
    if len(raw) != st_before.st_size or len(raw) > max_bytes:
        raise ValueError("INPUT_READ_SIZE_MISMATCH")
    return raw


def _decompress_gzip_bounded(gz_bytes: bytes, *, max_raw_bytes: int) -> bytes:
    """Decompress a single-member gzip stream with a strict uncompressed byte cap."""
    if not isinstance(gz_bytes, bytes) or not gz_bytes:
        raise ValueError("EMPTY_OR_INVALID_GZIP_BYTES")
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    chunks: list[bytes] = []
    total = 0
    mv = memoryview(gz_bytes)
    step = 65536
    try:
        for offset in range(0, len(mv), step):
            remaining = max_raw_bytes + 1 - total
            out = decomp.decompress(mv[offset : offset + step], max(1, remaining))
            total += len(out)
            if total > max_raw_bytes or decomp.unconsumed_tail:
                raise ValueError("DECOMPRESSED_GZIP_SIZE_LIMIT_EXCEEDED")
            if out:
                chunks.append(out)
        tail = decomp.flush()
        total += len(tail)
        if total > max_raw_bytes:
            raise ValueError("DECOMPRESSED_GZIP_SIZE_LIMIT_EXCEEDED")
        if tail:
            chunks.append(tail)
        if not decomp.eof or decomp.unused_data:
            raise ValueError("TRAILING_OR_TRUNCATED_GZIP_STREAM")
    except zlib.error as exc:
        raise ValueError("INVALID_GZIP_STREAM") from exc
    return b"".join(chunks)


def _parse_strict_json_bytes(raw_bytes: bytes, *, max_bytes: int) -> dict[str, Any]:
    if type(raw_bytes) is not bytes or len(raw_bytes) > max_bytes:
        raise ValueError("RAW_JSON_SIZE_OR_TYPE_INVALID")

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("DUPLICATE_JSON_KEY")
            out[k] = v
        return out

    def _no_nonfinite(_: str) -> None:
        raise ValueError("NONFINITE_NUMBER")

    try:
        parsed = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_no_dups,
            parse_constant=_no_nonfinite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("INVALID_JSON") from exc
    if type(parsed) is not dict:
        raise ValueError("JSON_ROOT_OBJECT_REQUIRED")
    return parsed


def verify_0207_blind_receipt(
    receipt: Mapping[str, Any], *, raw_file_bytes: bytes | None = None
) -> dict[str, Any]:
    """Validate `0207` target-free audit receipt invariants fail-closed."""
    _assert_no_forbidden_keys(receipt)
    if raw_file_bytes is not None:
        parsed = parse_json(raw_file_bytes)
        if parsed != receipt:
            raise ValueError("RECEIPT_RAW_PARSE_MISMATCH")
        if hashlib.sha256(raw_file_bytes).hexdigest() != PINNED_0207_RECEIPT_FILE_SHA256:
            raise ValueError("PINNED_0207_RECEIPT_SHA256_MISMATCH")
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("schema_version") != RECEIPT_0207_SCHEMA
        or receipt.get("doi") != FP_DEERR_DOI
        or receipt.get("license") != FP_DEERR_LICENSE
        or receipt.get("target_energies_read") is not False
        or receipt.get("benchmark_freeze_authorized") is not False
        or receipt.get("production_authorized") is not False
        or receipt.get("scientific_status") != "SCIENTIFIC_NO_GO_ABSTAIN"
    ):
        raise ValueError("INVALID_OR_PROMOTED_0207_RECEIPT")
    if (
        receipt.get("gzip_sha256") != PINNED_GZ_SHA256
        or receipt.get("uncompressed_json_sha256") != PINNED_RAW_SHA256
        or receipt.get("total_pathways") != 154
        or receipt.get("li_pathway_count") != 109
        or receipt.get("na_pathway_count") != 45
    ):
        raise ValueError("FP_DEERR_0207_COUNT_OR_HASH_MISMATCH")
    counts = receipt.get("li_hop_classification_counts")
    expected_counts = {
        "CLEAN_SINGLE_LI_DIRECT_HOP": 98,
        "CONCERTED_OR_HOST_REARRANGED_LI_HOP": 8,
        "EXCLUDED_COLLAPSED_DFT_ENDPOINTS": 1,
        "EXCLUDED_ORIENTATION_UNRESOLVED": 2,
    }
    if counts != expected_counts:
        raise ValueError("FP_DEERR_0207_CLASSIFICATION_COUNTS_MISMATCH")
    obs = receipt.get("observable_admissibility") or {}
    if not str(obs.get(DISQUALIFIED_OBSERVABLE, "")).startswith("INADMISSIBLE_"):
        raise ValueError("CONVERGED_SADDLE_CONFLATION_FORBIDDEN")
    return {"receipt_canonical_sha256": digest(dict(receipt))}


def make_fp_deerr_preregistration_draft(
    receipt_0207: Mapping[str, Any], *, raw_receipt_bytes: bytes | None = None
) -> dict[str, Any]:
    """Bind a non-executable Gate 0 preregistration contract to the `0207` receipt."""
    verified = verify_0207_blind_receipt(receipt_0207, raw_file_bytes=raw_receipt_bytes)
    return {
        "schema_version": SCHEMA,
        "source": {
            "doi": FP_DEERR_DOI,
            "license": FP_DEERR_LICENSE,
            "license_scope": "REFERENCE_EVALUATION",
            "gzip_sha256": PINNED_GZ_SHA256,
            "uncompressed_json_sha256": PINNED_RAW_SHA256,
            "audit_receipt_0207_canonical_sha256": verified["receipt_canonical_sha256"],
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
        "cohort_accounting": {
            "total_provider_pathways": 154,
            "excluded_na_carrier_pathways": 45,
            "li_total_pathways": 109,
            "primary_stratum_clean_single_li_direct": 98,
            "secondary_stratum_concerted_or_rearranged_direct": 8,
            "excluded_li_pathways": [dict(x) for x in EXCLUDED_LI_PATHWAYS],
            "audit_markdown_0207_note": (
                "Machine receipt counts (98 clean + 8 concerted + 1 collapsed + 2 unresolved = 109) "
                "supersede prose summary 96/10 typo in 0207 markdown narrative."
            ),
        },
        "leakage_and_split_protocol": {
            "grouping_rule": (
                "CONNECTED_COMPONENTS_UNION_OF_ICSD_ID_REDUCED_FORMULA_"
                "CANDIDATE_FINGERPRINT_V2_AND_NEAR_DUPLICATE_STRUCTURE_MATCHER"
            ),
            "candidate_fingerprint_protocol_id": CANDIDATE_FINGERPRINT_PROTOCOL_ID,
            "structure_matcher_protocol_id": NEAR_DUPLICATE_PROTOCOL_ID,
            "known_multi_icsd_merges": [list(p) for p in receipt_0207["merged_multi_icsd_pairs"]],
            "splits": list(SPLITS),
            "target_calibration_group_fraction": 0.50,
            "split_assignment_rule": "DETERMINISTIC_GREEDY_STRATIFIED_BY_SHA256_TIEBREAK_ZERO_LABEL",
            "heldout_tuning_prohibited": True,
            "target_energies_read": False,
        },
        "selective_decision_and_baselines": {
            "decisions": list(DECISIONS),
            "baseline_arms": [dict(a) for a in BASELINE_ARMS],
            "win_condition": (
                "STATISTICALLY_DEFENSIBLE_LOWER_EMPIRICAL_FALSE_ACCEPTANCE_RISK_AT_MATCHED_"
                "COVERAGE_OR_HIGHER_COVERAGE_AT_PREREGISTERED_RISK_CEILING_EQUAL_BUDGET"
            ),
            "all_abstain_is_failure": True,
            "failed_or_over_budget_runs_remain_in_denominator": True,
            "uncertainty_estimator": "GROUP_CLUSTER_BOOTSTRAP_AND_PAIRED_PERMUTATION_95CI",
            "owner_preregistered_thresholds": {k: None for k in OWNER_THRESHOLD_KEYS},
        },
        "g0_g1_supporting_diagnostic_link": {
            "observable": "FIXED_POTENTIAL_SEGMENT_MAXIMUM",
            "role": "SUPPORTING_CHEAP_EDGE_DIAGNOSTIC_NOT_HAMILTONIAN_CERTIFICATION",
            "timebox_working_days": 10,
        },
        "gate_state": {
            "reference_status": "REFERENCE_INADMISSIBLE",
            "benchmark_status": "BENCHMARK_NOT_FROZEN",
            "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
            "production_status": "PRODUCTION_OFF",
            "execution_authorized": False,
        },
    }


def inspect_fp_deerr_preregistration_draft(
    draft: Mapping[str, Any], receipt_0207: Mapping[str, Any]
) -> dict[str, Any]:
    """Fail-closed integrity and blocker check on a Gate 0 preregistration draft."""
    _assert_no_forbidden_keys(draft)
    expected = make_fp_deerr_preregistration_draft(receipt_0207)
    if type(draft) is not dict or set(draft) != set(expected):
        raise ValueError("PREREGISTRATION_EXACT_FIELDS_REQUIRED")
    for key in expected:
        if key != "selective_decision_and_baselines" and draft[key] != expected[key]:
            raise ValueError(f"PREREGISTRATION_TAMPERED:{key}")

    sdb = draft["selective_decision_and_baselines"]
    exp_sdb = expected["selective_decision_and_baselines"]
    if type(sdb) is not dict or set(sdb) != set(exp_sdb):
        raise ValueError("SELECTIVE_SECTION_EXACT_FIELDS_REQUIRED")
    for k in exp_sdb:
        if k != "owner_preregistered_thresholds" and sdb[k] != exp_sdb[k]:
            raise ValueError(f"SELECTIVE_POLICY_TAMPERED:{k}")

    thresh = sdb["owner_preregistered_thresholds"]
    if type(thresh) is not dict or set(thresh) != set(OWNER_THRESHOLD_KEYS):
        raise ValueError("OWNER_THRESHOLDS_EXACT_KEYS_REQUIRED")

    missing_thresholds: list[str] = []
    for key in OWNER_THRESHOLD_KEYS:
        val = thresh[key]
        if val is None:
            missing_thresholds.append(key)
            continue
        if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"INVALID_OWNER_THRESHOLD:{key}")
        if key in ("maximum_false_accept_risk", "minimum_coverage"):
            if not 0.0 < float(val) < 1.0:
                raise ValueError(f"PROBABILITY_THRESHOLD_OUT_OF_RANGE:{key}")
        elif key == "equal_compute_model_evaluations_cap_per_pathway":
            if type(val) is not int or val <= 0:
                raise ValueError(f"INTEGER_CAP_REQUIRED:{key}")
        elif float(val) <= 0.0:
            raise ValueError(f"POSITIVE_THRESHOLD_REQUIRED:{key}")

    blockers = [
        "ZERO_LABEL_ROW_SPLIT_MANIFEST_NOT_YET_MATERIALIZED",
        "SMALL_MACE_CHECKPOINT_BYTES_UNSIGNED_AND_UNPINNED",
        "MPTRJ_SALEX_HOST_TRAINING_OVERLAP_UNKNOWN",
        "OWNER_GATE0_FREEZE_APPROVAL_MISSING",
    ]
    if missing_thresholds:
        blockers.insert(0, "OWNER_THRESHOLDS_UNSET")

    return {
        "schema_version": SCHEMA,
        "draft_sha256": digest(draft),
        "valid_contract_draft": True,
        "missing_owner_thresholds": missing_thresholds,
        "blockers": blockers,
        "benchmark_status": "BENCHMARK_NOT_FROZEN",
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
        "execution_authorized": False,
    }


def build_zero_label_group_split(
    doc: dict[str, Any], *, calibration_fraction: float = 0.50
) -> dict[str, Any]:
    """Scrub all energies immediately, then build a deterministic leak-free split
    over connected components of formula, `candidate_fingerprint_v2`, ICSD, and
    `near_duplicate_structure` across non-excluded direct Li pathways.
    """
    if (
        type(calibration_fraction) not in (int, float)
        or isinstance(calibration_fraction, bool)
        or not math.isfinite(calibration_fraction)
        or not 0.2 <= float(calibration_fraction) <= 0.8
    ):
        raise ValueError("CALIBRATION_FRACTION_OUT_OF_BOUNDS")
    if not isinstance(doc, dict) or doc.get("component") != "ion_migration_neb":
        raise ValueError("INVALID_FP_DEERR_DOCUMENT")
    pathways = doc.get("pathways")
    if not isinstance(pathways, dict) or not pathways:
        raise ValueError("EMPTY_PATHWAYS")

    scrubbed_entries = 0
    for pw in pathways.values():
        imgs = (pw.get("dft_neb_reference") or {}).get("images") or []
        if len(imgs) < 3:
            raise ValueError("INSUFFICIENT_NEB_IMAGES")
        for im in imgs:
            if "energy_total_eV" not in im:
                raise ValueError("MISSING_ENERGY_FIELD")
            val = im.pop("energy_total_eV")
            if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError("NONFINITE_OR_INVALID_ENERGY_TYPE")
            scrubbed_entries += 1
    _assert_no_forbidden_keys(doc, forbidden=FORBIDDEN_SOURCE_ENERGY_KEYS)

    eligible_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, str]] = []
    endpoint_pairs: list[tuple[Structure, Structure]] = []

    for pkey, pw in sorted(pathways.items()):
        imgs = pw["dft_neb_reference"]["images"]
        s0 = Structure.from_dict(imgs[0]["structure"])
        sn = Structure.from_dict(imgs[-1]["structure"])
        src_a = Structure.from_dict(pw["full_fp_neb_input"]["source_start_endpoint_structure"])
        src_b = Structure.from_dict(pw["full_fp_neb_input"]["source_end_endpoint_structure"])
        sp0 = [site.specie.symbol for site in s0]
        if sp0 != [site.specie.symbol for site in sn] or len(src_a) != len(s0) or len(src_b) != len(s0):
            raise ValueError(f"ATOM_PARITY_MISMATCH:{pkey}")
        d_src = _mic_displacements_angstrom(src_a, src_b)
        carrier = sp0[int(d_src.argmax())]
        if carrier == "Na":
            continue
        if carrier != "Li":
            raise ValueError(f"UNEXPECTED_CARRIER:{carrier}")

        d_dft = sorted((float(x) for x in _mic_displacements_angstrom(s0, sn)), reverse=True)
        d1 = d_dft[0]
        d2 = d_dft[1] if len(d_dft) > 1 else 0.0
        orient = (pw.get("endpoint_correspondence") or {}).get("orientation_relation", "unknown")
        red_formula = s0.composition.element_composition.reduced_formula
        icsd_id = str(pw["identifiers"]["icsd_id"])

        if orient != "direct":
            excluded_rows.append(
                {"pathway_key": pkey, "reduced_formula": red_formula, "reason": "EXCLUDED_ORIENTATION_UNRESOLVED"}
            )
            continue
        if d1 < COLLAPSED_DISP_FLOOR_A:
            excluded_rows.append(
                {"pathway_key": pkey, "reduced_formula": red_formula, "reason": "EXCLUDED_COLLAPSED_DFT_ENDPOINTS"}
            )
            continue

        hop_class = (
            "CONCERTED_OR_HOST_REARRANGED_LI_HOP"
            if d2 >= SECONDARY_DISP_CEIL_A
            else "CLEAN_SINGLE_LI_DIRECT_HOP"
        )
        fp_v2 = structure_candidate_fingerprint_sha256(s0)
        eligible_rows.append(
            {
                "pathway_key": pkey,
                "icsd_id": icsd_id,
                "reduced_formula": red_formula,
                "candidate_fingerprint_v2_sha256": fp_v2,
                "hop_class": hop_class,
            }
        )
        endpoint_pairs.append((s0, sn))

    n = len(eligible_rows)
    if n < 2:
        raise ValueError("AT_LEAST_TWO_ELIGIBLE_LI_PATHWAYS_REQUIRED")

    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    by_icsd: dict[str, int] = {}
    by_formula: dict[str, int] = {}
    by_fp: dict[str, int] = {}
    for i, row in enumerate(eligible_rows):
        for mapping, key in (
            (by_icsd, row["icsd_id"]),
            (by_formula, row["reduced_formula"]),
            (by_fp, row["candidate_fingerprint_v2_sha256"]),
        ):
            if key in mapping:
                _union(i, mapping[key])
            else:
                mapping[key] = i
    for i in range(n):
        si0, sin = endpoint_pairs[i]
        for j in range(i + 1, n):
            if _find(i) == _find(j):
                continue
            sj0, sjn = endpoint_pairs[j]
            if (
                near_duplicate_structure(si0, sj0)
                or near_duplicate_structure(si0, sjn)
                or near_duplicate_structure(sin, sj0)
                or near_duplicate_structure(sin, sjn)
            ):
                _union(i, j)

    comp_members: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        comp_members[_find(i)].append(i)
    if len(comp_members) < 2:
        raise ValueError("AT_LEAST_TWO_DISJOINT_GROUPS_REQUIRED_FOR_SPLIT")

    groups_info = []
    for members in comp_members.values():
        formulas = sorted({eligible_rows[i]["reduced_formula"] for i in members})
        pkeys = sorted(eligible_rows[i]["pathway_key"] for i in members)
        gid_hash = hashlib.sha256(("|".join(pkeys)).encode("ascii")).hexdigest()[:16]
        gid = f"FPDEERR_GROUP:{formulas[0]}:{gid_hash}"
        clean_cnt = sum(eligible_rows[i]["hop_class"] == "CLEAN_SINGLE_LI_DIRECT_HOP" for i in members)
        groups_info.append((gid, members, len(members), clean_cnt))

    groups_info.sort(key=lambda item: (-item[2], -item[3], item[0]))
    cal_rows = 0
    eval_rows = 0
    assignments: dict[str, tuple[str, str]] = {}
    for gid, members, size, _ in groups_info:
        if cal_rows == 0:
            chosen = "CALIBRATION_DEV"
        elif eval_rows == 0:
            chosen = "HELDOUT_EVAL"
        else:
            want_cal = (cal_rows + size) / (cal_rows + eval_rows + size) <= float(calibration_fraction) + 1e-9
            chosen = "CALIBRATION_DEV" if want_cal else "HELDOUT_EVAL"
        if chosen == "CALIBRATION_DEV":
            cal_rows += size
        else:
            eval_rows += size
        for idx in members:
            assignments[eligible_rows[idx]["pathway_key"]] = (gid, chosen)

    manifest_rows = []
    for row in eligible_rows:
        gid, sp = assignments[row["pathway_key"]]
        manifest_rows.append({**row, "group_id": gid, "split": sp})

    manifest = {
        "schema_version": SPLIT_SCHEMA,
        "observable": PRIMARY_OBSERVABLE,
        "target_energies_read": False,
        "scrubbed_image_energy_entries": scrubbed_entries,
        "calibration_fraction_target": float(calibration_fraction),
        "rows": manifest_rows,
        "excluded_li_pathways": excluded_rows,
        "benchmark_status": "BENCHMARK_NOT_FROZEN",
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    validate_zero_label_split_manifest(manifest)
    manifest["manifest_rows_sha256"] = digest(manifest_rows)
    return manifest


def validate_zero_label_split_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed on any target/label presence or cross-split leakage across
    group_id, icsd_id, reduced_formula, or candidate_fingerprint_v2_sha256.
    """
    _assert_no_forbidden_keys(manifest)
    req = {
        "schema_version",
        "observable",
        "target_energies_read",
        "scrubbed_image_energy_entries",
        "calibration_fraction_target",
        "rows",
        "excluded_li_pathways",
        "benchmark_status",
        "scientific_status",
    }
    opt = {"manifest_rows_sha256", "source_binding"}
    if type(manifest) is not dict or not req.issubset(manifest.keys()) or set(manifest.keys()) - (req | opt):
        raise ValueError("INVALID_SPLIT_MANIFEST_SHAPE")
    if (
        manifest["schema_version"] != SPLIT_SCHEMA
        or manifest["observable"] != PRIMARY_OBSERVABLE
        or manifest["target_energies_read"] is not False
        or manifest["benchmark_status"] != "BENCHMARK_NOT_FROZEN"
        or manifest["scientific_status"] != "SCIENTIFIC_NO_GO_ABSTAIN"
    ):
        raise ValueError("INVALID_OR_PROMOTED_SPLIT_MANIFEST_STATUS")

    scrubbed = manifest["scrubbed_image_energy_entries"]
    if type(scrubbed) is not int or isinstance(scrubbed, bool) or scrubbed < 6:
        raise ValueError("INVALID_SCRUBBED_ENERGY_COUNT")
    cal_frac = manifest["calibration_fraction_target"]
    if (
        type(cal_frac) not in (int, float)
        or isinstance(cal_frac, bool)
        or not math.isfinite(cal_frac)
        or not 0.2 <= float(cal_frac) <= 0.8
    ):
        raise ValueError("INVALID_CALIBRATION_FRACTION_TARGET")

    rows = manifest["rows"]
    if type(rows) is not list or len(rows) < 2:
        raise ValueError("SPLIT_ROWS_REQUIRED")

    excluded = manifest["excluded_li_pathways"]
    if type(excluded) is not list:
        raise ValueError("INVALID_EXCLUDED_LI_PATHWAYS")

    row_keys = {
        "pathway_key",
        "icsd_id",
        "reduced_formula",
        "candidate_fingerprint_v2_sha256",
        "hop_class",
        "group_id",
        "split",
    }
    seen_pkeys: set[str] = set()
    split_counts: dict[str, int] = collections.Counter()
    leakage_axes: dict[str, dict[str, str]] = {
        "group_id": {},
        "icsd_id": {},
        "reduced_formula": {},
        "candidate_fingerprint_v2_sha256": {},
    }
    for row in rows:
        if type(row) is not dict or set(row) != row_keys:
            raise ValueError("INVALID_SPLIT_ROW_FIELDS")
        pkey = row["pathway_key"]
        if type(pkey) is not str or not pkey.strip() or pkey in seen_pkeys:
            raise ValueError("DUPLICATE_OR_EMPTY_PATHWAY_KEY")
        seen_pkeys.add(pkey)
        if _SHA_RE.fullmatch(str(row["candidate_fingerprint_v2_sha256"])) is None:
            raise ValueError("INVALID_FINGERPRINT_SHA256")
        if row["hop_class"] not in ("CLEAN_SINGLE_LI_DIRECT_HOP", "CONCERTED_OR_HOST_REARRANGED_LI_HOP"):
            raise ValueError("EXCLUDED_OR_INVALID_HOP_CLASS_IN_ELIGIBLE_ROWS")
        sp = row["split"]
        if sp not in SPLITS:
            raise ValueError("INVALID_SPLIT_NAME")
        split_counts[sp] += 1
        for axis, table in leakage_axes.items():
            val = row[axis]
            if type(val) is not str or not val.strip():
                raise ValueError(f"EMPTY_AXIS:{axis}")
            if val in table and table[val] != sp:
                raise ValueError(f"CROSS_SPLIT_LEAKAGE:{axis}:{val}")
            table[val] = sp

    for ex in excluded:
        if type(ex) is not dict or set(ex) != {"pathway_key", "reduced_formula", "reason"}:
            raise ValueError("INVALID_EXCLUDED_PATHWAY_ENTRY")
        epk = ex["pathway_key"]
        erf = ex["reduced_formula"]
        rsn = ex["reason"]
        if (
            type(epk) is not str
            or not epk.strip()
            or epk in seen_pkeys
            or type(erf) is not str
            or not erf.strip()
            or rsn not in EXCLUDED_LI_REASONS
        ):
            raise ValueError("INVALID_OR_OVERLAPPING_EXCLUDED_PATHWAY")
        seen_pkeys.add(epk)

    if any(split_counts[s] == 0 for s in SPLITS):
        raise ValueError("BOTH_CALIBRATION_AND_HELDOUT_SPLITS_MUST_BE_NONEMPTY")
    if "manifest_rows_sha256" in manifest and manifest["manifest_rows_sha256"] != digest(rows):
        raise ValueError("SPLIT_ROWS_SHA256_MISMATCH")

    if "source_binding" in manifest:
        sb = manifest["source_binding"]
        sb_keys = {"doi", "gzip_md5", "gzip_sha256", "uncompressed_json_sha256", "audit_receipt_0207_sha256"}
        if type(sb) is not dict or set(sb) != sb_keys:
            raise ValueError("INVALID_SOURCE_BINDING_FIELDS")
        if (
            type(sb["doi"]) is not str
            or not sb["doi"].strip()
            or _MD5_RE.fullmatch(str(sb["gzip_md5"])) is None
            or _SHA_RE.fullmatch(str(sb["gzip_sha256"])) is None
            or _SHA_RE.fullmatch(str(sb["uncompressed_json_sha256"])) is None
            or (sb["audit_receipt_0207_sha256"] is not None and _SHA_RE.fullmatch(str(sb["audit_receipt_0207_sha256"])) is None)
        ):
            raise ValueError("INVALID_SOURCE_BINDING_DIGEST")

    return {
        "valid_zero_label_split": True,
        "eligible_li_rows": len(rows),
        "calibration_dev_rows": split_counts["CALIBRATION_DEV"],
        "heldout_eval_rows": split_counts["HELDOUT_EVAL"],
        "disjoint_groups": len(leakage_axes["group_id"]),
    }


def materialize_zero_label_fp_deerr_split_from_gzip(
    gz_path: Path,
    *,
    receipt_0207: Mapping[str, Any] | None = None,
    raw_receipt_bytes: bytes | None = None,
    calibration_fraction: float = 0.50,
    expected_gz_bytes: int = PINNED_GZ_BYTES,
    expected_gz_md5: str = PINNED_GZ_MD5,
    expected_gz_sha256: str = PINNED_GZ_SHA256,
    expected_raw_bytes: int = PINNED_RAW_BYTES,
    expected_raw_sha256: str = PINNED_RAW_SHA256,
    enforce_0207_cohort_parity: bool = True,
) -> dict[str, Any]:
    """Read a local `.json.gz` archive safely, verify triple hashes + byte sizes,
    immediately scrub `energy_total_eV` unread, and build a validated split manifest.
    """
    if _MD5_RE.fullmatch(str(expected_gz_md5)) is None:
        raise ValueError("INVALID_EXPECTED_GZ_MD5")
    if _SHA_RE.fullmatch(str(expected_gz_sha256)) is None or _SHA_RE.fullmatch(str(expected_raw_sha256)) is None:
        raise ValueError("INVALID_EXPECTED_SHA256")
    if (
        type(expected_gz_bytes) is not int
        or isinstance(expected_gz_bytes, bool)
        or expected_gz_bytes <= 0
        or type(expected_raw_bytes) is not int
        or isinstance(expected_raw_bytes, bool)
        or expected_raw_bytes <= 0
    ):
        raise ValueError("INVALID_EXPECTED_BYTE_CAPS")

    receipt_canon_sha: str | None = None
    if receipt_0207 is not None or enforce_0207_cohort_parity:
        if receipt_0207 is None:
            raise ValueError("RECEIPT_0207_REQUIRED_FOR_COHORT_PARITY")
        verified = verify_0207_blind_receipt(receipt_0207, raw_file_bytes=raw_receipt_bytes)
        receipt_canon_sha = verified["receipt_canonical_sha256"]

    gz_bytes = read_regular_bytes_bounded(Path(gz_path), max_bytes=expected_gz_bytes)
    if len(gz_bytes) != expected_gz_bytes:
        raise ValueError("GZIP_EXACT_BYTE_LENGTH_MISMATCH")
    if hashlib.md5(gz_bytes).hexdigest() != expected_gz_md5:
        raise ValueError("GZIP_MD5_MISMATCH")
    if hashlib.sha256(gz_bytes).hexdigest() != expected_gz_sha256:
        raise ValueError("GZIP_SHA256_MISMATCH")

    raw_bytes = _decompress_gzip_bounded(gz_bytes, max_raw_bytes=expected_raw_bytes)
    if len(raw_bytes) != expected_raw_bytes:
        raise ValueError("RAW_JSON_EXACT_BYTE_LENGTH_MISMATCH")
    if hashlib.sha256(raw_bytes).hexdigest() != expected_raw_sha256:
        raise ValueError("RAW_JSON_SHA256_MISMATCH")

    doc = _parse_strict_json_bytes(raw_bytes, max_bytes=expected_raw_bytes)
    del raw_bytes
    manifest = build_zero_label_group_split(doc, calibration_fraction=calibration_fraction)

    if enforce_0207_cohort_parity:
        assert receipt_0207 is not None
        clean_cnt = sum(r["hop_class"] == "CLEAN_SINGLE_LI_DIRECT_HOP" for r in manifest["rows"])
        conc_cnt = sum(r["hop_class"] == "CONCERTED_OR_HOST_REARRANGED_LI_HOP" for r in manifest["rows"])
        expected_excl = sorted(EXCLUDED_LI_PATHWAYS, key=lambda x: x["pathway_key"])
        observed_excl = sorted(manifest["excluded_li_pathways"], key=lambda x: x["pathway_key"])
        if (
            manifest["scrubbed_image_energy_entries"] != receipt_0207["scrubbed_image_energy_entries"]
            or clean_cnt != 98
            or conc_cnt != 8
            or len(manifest["rows"]) != 106
            or observed_excl != expected_excl
        ):
            raise ValueError("COHORT_ACCOUNTING_PARITY_MISMATCH_AGAINST_0207")

    manifest["source_binding"] = {
        "doi": FP_DEERR_DOI,
        "gzip_md5": expected_gz_md5,
        "gzip_sha256": expected_gz_sha256,
        "uncompressed_json_sha256": expected_raw_sha256,
        "audit_receipt_0207_sha256": receipt_canon_sha,
    }
    validate_zero_label_split_manifest(manifest)
    return manifest
