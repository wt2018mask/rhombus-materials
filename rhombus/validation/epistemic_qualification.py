"""Streaming v2 composition-bucket overlap auditor & bidirectional VASP CI-NEB (`LCLIMB=.TRUE.`) qualifier (0226).

1. Rejects legacy v1 site-count SQLite/prefilter indices (`LEGACY_V1_SITE_COUNT_INDEX_FORBIDDEN`)
   so supercell near-duplicates (`1x1x1` vs `2x2x2`) are never missed.
2. Evaluates raw VASP `INCAR` + per-image `OUTCAR` logs bidirectionally:
   - Negative: disqualifies `CONVERGED_DFT_NEB_FORWARD_BARRIER` when `LCLIMB != .TRUE.`,
     SCF is unconverged, saddle is not an interior maximum, or full raw `||F|| > force_tol`.
   - Positive: admits `CANDIDATE_ADMISSIBLE_PENDING_TRUSTED_REVIEW` ONLY when all physical
     CI-NEB criteria hold, while keeping `claim_authorized = False` without out-of-band `TrustedReview`.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from pymatgen.core import Structure

from rhombus._safe_io import _open_reg, iter_regular_lines_nofollow, loads_strict_json, read_regular_nofollow
from rhombus.domain.structure_protocols import (
    CANDIDATE_FINGERPRINT_PROTOCOL_ID,
    NEAR_DUPLICATE_PROTOCOL_ID,
    STRICT_STRUCTURE_EQUIVALENCE_PROTOCOL_ID,
    near_duplicate_structure,
    strict_structure_equivalent,
    structure_candidate_fingerprint_sha256,
)
from rhombus.validation.pathway_forensics import _scrub_and_verify_energy_fields_in_place

V2_STREAM_OVERLAP_SCHEMA = "rhombus-0226-streaming-v2-composition-overlap-v1"
VASP_LCLIMB_QUAL_SCHEMA = "rhombus-0226-vasp-lclimb-bidirectional-qualification-v1"
MAX_STREAM_BYTES = 128 * 1024 * 1024
MAX_LINE_BYTES = 2 * 1024 * 1024
MAX_OUTCAR_BYTES = 16 * 1024 * 1024


def _canon_sha256(obj: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    ).hexdigest()


def _reject_v1_index_or_sqlite(path_or_meta: Path | Mapping[str, Any]) -> None:
    if isinstance(path_or_meta, Path):
        suf = path_or_meta.name.lower()
        if suf.endswith((".sqlite", ".sqlite3", ".db")) or "v1" in suf and "site" in suf:
            raise ValueError("LEGACY_V1_SITE_COUNT_INDEX_FORBIDDEN")
    elif isinstance(path_or_meta, Mapping):
        proto = str(path_or_meta.get("candidate_fingerprint_protocol_id") or path_or_meta.get("protocol_id") or "")
        if proto and proto != CANDIDATE_FINGERPRINT_PROTOCOL_ID:
            raise ValueError(f"LEGACY_V1_SITE_COUNT_INDEX_FORBIDDEN:{proto}")


def audit_streaming_v2_composition_overlap(
    target_records: Sequence[Mapping[str, Any]],
    source_frames: Iterable[Mapping[str, Any]],
    *,
    source_stream_sha256: str | None = None,
) -> dict[str, Any]:
    """Memory-bounded $O(|T|)$ streaming v2 composition-bucket overlap audit (zero target/source label retention)."""
    if not isinstance(target_records, Sequence) or not 1 <= len(target_records) <= 5000:
        raise ValueError("BOUNDED_NONEMPTY_TARGET_RECORDS_REQUIRED")

    buckets: dict[str, list[tuple[str, Structure]]] = collections.defaultdict(list)
    target_ids: list[str] = []
    seen_t: set[str] = set()
    scrubbed_labels = 0

    for raw_t in target_records:
        _reject_v1_index_or_sqlite(raw_t)
        work_t = dict(raw_t)
        scrubbed_labels += _scrub_and_verify_energy_fields_in_place(work_t)
        tid = str(work_t.get("record_id") or work_t.get("candidate_id") or work_t.get("pathway_key") or "").strip()
        if not tid or tid in seen_t:
            raise ValueError(f"UNIQUE_NONEMPTY_TARGET_ID_REQUIRED:{tid}")
        seen_t.add(tid)
        target_ids.append(tid)
        st = Structure.from_dict(work_t["structure"])
        if not st.is_ordered:
            raise ValueError(f"ORDERED_TARGET_STRUCTURE_REQUIRED:{tid}")
        fp_v2 = structure_candidate_fingerprint_sha256(st)
        buckets[fp_v2].append((tid, st))

    match_state: dict[str, dict[str, Any]] = {
        tid: {"status": "ZERO_OBSERVED_MATCH_IN_STREAM", "witness_frame_id": None, "source_sites": None, "target_sites": None}
        for tid in target_ids
    }
    frames_scanned = 0
    bucket_hits = 0

    for raw_f in source_frames:
        _reject_v1_index_or_sqlite(raw_f)
        work_f = dict(raw_f)
        scrubbed_labels += _scrub_and_verify_energy_fields_in_place(work_f)
        fid = str(work_f.get("frame_id") or work_f.get("material_id") or f"frame-{frames_scanned}")
        st_f = Structure.from_dict(work_f["structure"])
        frames_scanned += 1
        fp_f = structure_candidate_fingerprint_sha256(st_f)
        cand_list = buckets.get(fp_f)
        if not cand_list:
            continue
        bucket_hits += 1
        for tid, st_t in cand_list:
            cur = match_state[tid]["status"]
            if cur == "STRICT_EQUIVALENT_MATCH":
                continue
            if strict_structure_equivalent(st_t, st_f):
                match_state[tid] = {"status": "STRICT_EQUIVALENT_MATCH", "witness_frame_id": fid, "source_sites": len(st_f), "target_sites": len(st_t)}
            elif cur != "NEAR_DUPLICATE_MATCH" and near_duplicate_structure(st_t, st_f):
                match_state[tid] = {
                    "status": "NEAR_DUPLICATE_SUPERCELL_OR_LATTICE_MATCH" if len(st_f) != len(st_t) else "NEAR_DUPLICATE_MATCH",
                    "witness_frame_id": fid,
                    "source_sites": len(st_f),
                    "target_sites": len(st_t),
                }
            elif cur == "ZERO_OBSERVED_MATCH_IN_STREAM":
                match_state[tid] = {"status": "COMPOSITION_BUCKET_ONLY_POLYMORPH_DISTINCT", "witness_frame_id": fid, "source_sites": len(st_f), "target_sites": len(st_t)}

    counts = collections.Counter(v["status"] for v in match_state.values())
    rep: dict[str, Any] = {
        "schema_version": V2_STREAM_OVERLAP_SCHEMA,
        "protocols": {
            "candidate_fingerprint_protocol_id": CANDIDATE_FINGERPRINT_PROTOCOL_ID,
            "strict_protocol_id": STRICT_STRUCTURE_EQUIVALENCE_PROTOCOL_ID,
            "near_duplicate_protocol_id": NEAR_DUPLICATE_PROTOCOL_ID,
            "legacy_v1_site_count_prefilter_used": False,
        },
        "target_energies_read": False,
        "scrubbed_energy_field_count": scrubbed_labels,
        "target_count": len(target_ids),
        "source_frames_streamed": frames_scanned,
        "v2_composition_bucket_hits": bucket_hits,
        "source_stream_sha256": source_stream_sha256,
        "status_counts": dict(sorted(counts.items())),
        "targets": {tid: match_state[tid] for tid in sorted(target_ids)},
        "training_non_exposure_proven": False,
        "limitations": [
            "SOURCE_STREAM_OBSERVATION_NOT_COMPLETE_TRAINING_LINEAGE",
            "UNSIGNED_UPSTREAM_MODEL_SELECTED_FRAMES_UNATTESTED",
        ],
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    rep["report_canonical_sha256"] = _canon_sha256(rep)
    return rep


def audit_streaming_v2_overlap_files(target_json_path: Path, source_jsonl_path: Path) -> dict[str, Any]:
    t_path = Path(target_json_path)
    s_path = Path(source_jsonl_path)
    _reject_v1_index_or_sqlite(t_path)
    _reject_v1_index_or_sqlite(s_path)

    t_doc = loads_strict_json(read_regular_nofollow(t_path, max_bytes=32 * 1024 * 1024, label="target structures"), context="target JSON")
    t_recs = t_doc["records"] if isinstance(t_doc, dict) and "records" in t_doc else t_doc

    h = hashlib.sha256()
    class _HashStream:
        def __init__(self, f, max_b: int) -> None:
            self._f, self._max, self._n = f, max_b, 0
        def read(self, size: int = -1) -> bytes:
            b = self._f.read(65536 if size < 0 else size)
            if b:
                self._n += len(b)
                if self._n > self._max:
                    raise ValueError("COMPRESSED_SOURCE_STREAM_EXCEEDS_BUDGET")
                h.update(b)
            return b

    def _iter_frames() -> Iterable[dict[str, Any]]:
        if s_path.name.lower().endswith(".gz"):
            with _open_reg(s_path, 32 * 1024 * 1024, "gzipped source JSONL", FileNotFoundError, "") as raw_f:
                with gzip.GzipFile(fileobj=_HashStream(raw_f, 32 * 1024 * 1024)) as gz:
                    tot = 0
                    for ln_no, raw_ln in enumerate(gz, 1):
                        tot += len(raw_ln)
                        if len(raw_ln) > MAX_LINE_BYTES or tot > MAX_STREAM_BYTES:
                            raise ValueError("DECOMPRESSED_SOURCE_STREAM_EXCEEDS_BUDGET")
                        if raw_ln.strip():
                            yield loads_strict_json(raw_ln, context=f"source line {ln_no}")
        else:
            for ln_no, raw_ln in iter_regular_lines_nofollow(s_path, max_source_bytes=MAX_STREAM_BYTES, max_line_bytes=MAX_LINE_BYTES, label="source JSONL"):
                h.update(raw_ln)
                if raw_ln.strip():
                    yield loads_strict_json(raw_ln, context=f"source line {ln_no}")

    rep = audit_streaming_v2_composition_overlap(t_recs, _iter_frames(), source_stream_sha256=None)
    rep["source_stream_sha256"] = h.hexdigest()
    rep["report_canonical_sha256"] = _canon_sha256({k: v for k, v in rep.items() if k != "report_canonical_sha256"})
    return rep


_TOTEN_RE = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eEdD][-+]?\d+)?)\s*eV")
_FORCE_HDR = "TOTAL-FORCE (eV/Angst)"


def _parse_vasp_incar_text(incar_text: str) -> dict[str, Any]:
    kv: dict[str, str] = {}
    for raw_line in incar_text.splitlines():
        clean = raw_line.split("#", 1)[0].split("!", 1)[0].strip()
        if not clean:
            continue
        for stmt in clean.split(";"):
            if "=" in stmt:
                k, v = stmt.split("=", 1)
                kv[k.strip().upper()] = v.strip()
    lclimb_tok = kv.get("LCLIMB", ".FALSE.").upper().strip(".")
    lclimb = lclimb_tok in ("TRUE", "T")
    images = int(kv["IMAGES"]) if "IMAGES" in kv and kv["IMAGES"].isdigit() else 0
    encut = float(kv["ENCUT"]) if "ENCUT" in kv else None
    return {"lclimb_true": lclimb, "images_declared": images, "encut_eV": encut}


def _parse_vasp_outcar_text(outcar_text: str) -> dict[str, Any]:
    scf_converged = ("aborting loop because EDIFF is reached" in outcar_text) and ("ZBRENT: fatal" not in outcar_text)
    totens = _TOTEN_RE.findall(outcar_text)
    if not totens:
        raise ValueError("OUTCAR_MISSING_TOTEN_ENERGY")
    last_toten = float(totens[-1].replace("D", "E").replace("d", "e"))

    idx = outcar_text.rfind(_FORCE_HDR)
    if idx < 0:
        raise ValueError("OUTCAR_MISSING_TOTAL_FORCE_TABLE")
    tail_lines = outcar_text[idx:].splitlines()
    forces: list[list[float]] = []
    positions: list[list[float]] = []
    in_rows = False
    for ln in tail_lines[1:]:
        s = ln.strip()
        if s.startswith("---"):
            if in_rows and forces:
                break
            in_rows = True
            continue
        if in_rows and s:
            parts = s.split()
            if len(parts) >= 6:
                positions.append([float(parts[0]), float(parts[1]), float(parts[2])])
                forces.append([float(parts[3]), float(parts[4]), float(parts[5])])
    if not forces:
        raise ValueError("OUTCAR_EMPTY_FORCE_ROWS")
    f_arr = np.asarray(forces, dtype=float)
    p_arr = np.asarray(positions, dtype=float)
    if not (np.isfinite(f_arr).all() and np.isfinite(p_arr).all()):
        raise ValueError("OUTCAR_NONFINITE_COORDS_OR_FORCES")
    max_raw_f = float(np.max(np.linalg.norm(f_arr, axis=1)))
    return {
        "electronic_scf_converged": scf_converged,
        "free_energy_toten_eV": last_toten,
        "max_raw_force_eV_A": round(max_raw_f, 6),
        "positions_A": p_arr,
        "atom_count": len(forces),
    }


def qualify_vasp_neb_bundle(
    bundle: Mapping[str, Any],
    *,
    force_threshold_eV_per_A: float = 0.05,
    min_endpoint_disp_A: float = 0.50,
) -> dict[str, Any]:
    """Bidirectional physical qualification check on raw VASP INCAR + ordered image OUTCARs."""
    if force_threshold_eV_per_A <= 0.0 or min_endpoint_disp_A <= 0.0:
        raise ValueError("POSITIVE_THRESHOLDS_REQUIRED")
    incar_txt = bundle.get("incar_text")
    outcars = bundle.get("image_outcars")
    orient_ok = bundle.get("orientation_resolved", True) is True
    if not isinstance(incar_txt, str) or not isinstance(outcars, list) or len(outcars) < 3:
        raise ValueError("INCAR_TEXT_AND_AT_LEAST_3_ORDERED_IMAGE_OUTCARS_REQUIRED")

    log_hasher = hashlib.sha256()
    log_hasher.update(incar_txt.encode("utf-8"))
    incar_info = _parse_vasp_incar_text(incar_txt)

    parsed_imgs = []
    for raw_oc in outcars:
        if not isinstance(raw_oc, str):
            raise ValueError("EACH_IMAGE_OUTCAR_MUST_BE_RAW_TEXT")
        log_hasher.update(raw_oc.encode("utf-8"))
        parsed_imgs.append(_parse_vasp_outcar_text(raw_oc))

    atom_counts = {im["atom_count"] for im in parsed_imgs}
    if len(atom_counts) != 1:
        raise ValueError("IMAGE_ATOM_COUNT_MISMATCH")

    disp_end = np.linalg.norm(parsed_imgs[-1]["positions_A"] - parsed_imgs[0]["positions_A"], axis=1)
    primary_disp_A = float(np.max(disp_end))
    energies = [im["free_energy_toten_eV"] for im in parsed_imgs]
    e_init = energies[0]
    e_final = energies[-1]
    peak_idx = int(np.argmax(energies))
    e_peak = energies[peak_idx]
    is_interior_saddle = 0 < peak_idx < (len(energies) - 1) and (e_peak > max(e_init, e_final) + 1e-6)
    all_scf_ok = all(im["electronic_scf_converged"] for im in parsed_imgs)
    saddle_raw_f = parsed_imgs[peak_idx]["max_raw_force_eV_A"]
    interior_max_raw_f = max(im["max_raw_force_eV_A"] for im in parsed_imgs[1:-1])

    disqual_reasons: list[str] = []
    if not orient_ok:
        disqual_reasons.append("ENDPOINT_ORIENTATION_UNRESOLVED")
    if primary_disp_A < min_endpoint_disp_A:
        disqual_reasons.append("COLLAPSED_ENDPOINTS_BELOW_FLOOR")
    if not incar_info["lclimb_true"]:
        disqual_reasons.append("MISSING_LCLIMB_TRUE_IN_INCAR")
    if incar_info["images_declared"] != len(parsed_imgs) - 2:
        disqual_reasons.append("INCAR_IMAGES_COUNT_MISMATCH")
    if not all_scf_ok:
        disqual_reasons.append("ELECTRONIC_SCF_UNCONVERGED_IN_OUTCAR")
    if not is_interior_saddle:
        disqual_reasons.append("NO_STRICT_INTERIOR_SADDLE_MAXIMUM")
    if saddle_raw_f > force_threshold_eV_per_A:
        disqual_reasons.append("SADDLE_RAW_FORCE_EXCEEDS_THRESHOLD")

    ci_admissible = len(disqual_reasons) == 0
    dir_barrier = round(e_peak - e_init, 6)

    res: dict[str, Any] = {
        "schema_version": VASP_LCLIMB_QUAL_SCHEMA,
        "pathway_id": str(bundle.get("pathway_id", "vasp-neb-0")),
        "raw_logs_sha256": log_hasher.hexdigest(),
        "lclimb_declared_true": incar_info["lclimb_true"],
        "electronic_scf_all_images_converged": all_scf_ok,
        "strict_interior_saddle_verified": is_interior_saddle,
        "peak_image_index": peak_idx,
        "saddle_max_raw_force_eV_A": saddle_raw_f,
        "interior_max_raw_force_eV_A": interior_max_raw_f,
        "endpoint_primary_disp_A": round(primary_disp_A, 6),
        "disqualification_reasons": disqual_reasons,
        "observable_qualification": {
            "CONVERGED_DFT_NEB_FORWARD_BARRIER": (
                "CANDIDATE_ADMISSIBLE_PENDING_TRUSTED_REVIEW"
                if ci_admissible
                else "DISQUALIFIED:" + ",".join(disqual_reasons)
            ),
            "DIRECTIONAL_DISCRETE_BARRIER": (
                "ELIGIBLE_FINITE_IMAGE_PROXY"
                if (orient_ok and primary_disp_A >= min_endpoint_disp_A and all_scf_ok)
                else "DISQUALIFIED_ENDPOINT_OR_SCF_FAILURE"
            ),
        },
        "converged_ci_neb_forward_barrier_eV": dir_barrier if ci_admissible else None,
        "directional_discrete_barrier_proxy_eV": dir_barrier if all_scf_ok else None,
        "trusted_review_attached": False,
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    res["qualification_canonical_sha256"] = _canon_sha256(res)
    return res
