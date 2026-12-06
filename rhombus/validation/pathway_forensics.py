"""Domain-general, zero-label NEB pathway forensics and leak-free structure splitting."""
from __future__ import annotations

import collections
from copy import deepcopy
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from pymatgen.core import Composition, Element, Structure

from rhombus.benchmark.fp_deerr_cohort_audit import (
    COLLAPSED_DISP_FLOOR_A,
    SECONDARY_DISP_CEIL_A,
)
from rhombus.benchmark.fp_deerr_preregistration import (
    FORBIDDEN_LABEL_KEYS,
    _decompress_gzip_bounded,
    _parse_strict_json_bytes,
    read_regular_bytes_bounded,
)
from rhombus.benchmark.tier_a_preregistration import digest
from rhombus.domain.structure_protocols import (
    CANDIDATE_FINGERPRINT_PROTOCOL_ID,
    NEAR_DUPLICATE_PROTOCOL_ID,
    near_duplicate_structure,
    structure_candidate_fingerprint_sha256,
)

AUDIT_SCHEMA = "rhombus-validation-neb-pathway-forensics-v1"
GENERAL_SPLIT_SCHEMA = "rhombus-validation-leakfree-structure-split-v1"

MAX_INPUT_FILE_BYTES = 32 * 1024 * 1024
MAX_DECOMPRESSED_JSON_BYTES = 128 * 1024 * 1024
MAX_PATHWAYS = 5000
MAX_SPLIT_RECORDS = 5000

SCRUBBED_ENERGY_KEYS = frozenset(
    set(FORBIDDEN_LABEL_KEYS)
    | {
        "energy",
        "energy_eV",
        "energy_per_atom",
        "total_energy",
        "dft_energy_eV",
        "e_fr_energy",
        "e_0_energy",
    }
)


def _is_pymatgen_site_dict(node: Any) -> bool:
    return isinstance(node, dict) and "species" in node and ("abc" in node or "xyz" in node)


def _scrub_and_verify_energy_fields_in_place(node: Any, *, in_pmg_sites: bool = False) -> int:
    scrubbed = 0
    if isinstance(node, dict):
        is_pmg_struct = isinstance(node.get("lattice"), dict) and isinstance(node.get("sites"), list)
        is_site = in_pmg_sites and _is_pymatgen_site_dict(node)
        for key in list(node.keys()):
            if is_site and key == "label" and isinstance(node[key], str):
                continue
            if key in SCRUBBED_ENERGY_KEYS:
                node.pop(key, None)
                scrubbed += 1
            else:
                scrubbed += _scrub_and_verify_energy_fields_in_place(
                    node[key], in_pmg_sites=(is_pmg_struct and key == "sites")
                )
    elif isinstance(node, list):
        for item in node:
            scrubbed += _scrub_and_verify_energy_fields_in_place(item, in_pmg_sites=in_pmg_sites)
    return scrubbed


def _fast_parse_ordered_structure_dict(st_dict: Mapping[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extract `(species_symbols, lattice_matrix_3x3, frac_coords_Nx3)` directly from a
    pymatgen Structure dict (~15x faster than instantiating full PeriodicSite objects),
    falling back to `Structure.from_dict` if non-standard site schema is encountered.
    """
    lat_obj = st_dict.get("lattice")
    sites = st_dict.get("sites")
    if isinstance(lat_obj, Mapping) and isinstance(lat_obj.get("matrix"), list) and isinstance(sites, list) and sites:
        lat_mat = np.asarray(lat_obj["matrix"], dtype=float)
        if lat_mat.shape == (3, 3) and np.isfinite(lat_mat).all():
            symbols: list[str] = []
            abcs: list[list[float]] = []
            fast_ok = True
            for s in sites:
                sp_list = s.get("species") if isinstance(s, Mapping) else None
                abc = s.get("abc") if isinstance(s, Mapping) else None
                if (
                    not isinstance(sp_list, list)
                    or len(sp_list) != 1
                    or sp_list[0].get("occu", 1.0) != 1.0
                    or not isinstance(sp_list[0].get("element"), str)
                    or not isinstance(abc, list)
                    or len(abc) != 3
                ):
                    fast_ok = False
                    break
                elem_sym = sp_list[0]["element"]
                # Strip oxidation state suffix if element string carries one
                if not elem_sym.isalpha():
                    elem_sym = Element(elem_sym).symbol
                symbols.append(elem_sym)
                abcs.append(abc)
            if fast_ok:
                frac_arr = np.asarray(abcs, dtype=float)
                if frac_arr.shape == (len(symbols), 3) and np.isfinite(frac_arr).all():
                    return symbols, lat_mat, frac_arr

    st = Structure.from_dict(dict(st_dict))
    if not st.is_ordered:
        raise ValueError("ORDERED_STRUCTURE_REQUIRED")
    return (
        [site.specie.symbol for site in st],
        np.asarray(st.lattice.matrix, dtype=float),
        np.asarray(st.frac_coords, dtype=float),
    )


_SH27 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)

def _mic_vec_triclinic(lat: np.ndarray, frac_a: np.ndarray, frac_b: np.ndarray) -> np.ndarray:
    b = np.array(lat, dtype=float, copy=True)
    for _ in range(16):
        ch = False
        for i in range(3):
            for j in range(3):
                if i != j:
                    dn = float(np.dot(b[j], b[j]))
                    if dn > 1e-18:
                        mu = round(float(np.dot(b[i], b[j])) / dn)
                        if mu:
                            b[i] -= mu * b[j]
                            ch = True
        if not ch:
            break
    cart = (frac_b - frac_a) @ lat
    df = cart @ np.linalg.inv(b)
    df -= np.round(df)
    cands = (df @ b)[:, None, :] + (_SH27 @ b)[None, :, :]
    idx = np.argmin(np.sum(cands * cands, axis=-1), axis=-1)
    return cands[np.arange(len(idx)), idx]

def _mic_disp_fast(lat_a: np.ndarray, frac_a: np.ndarray, frac_b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(_mic_vec_triclinic(lat_a, frac_a, frac_b), axis=1)


def _extract_pathway_map(doc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw_pw = doc.get("pathways")
    if isinstance(raw_pw, dict) and raw_pw:
        if len(raw_pw) > MAX_PATHWAYS:
            raise ValueError("PATHWAY_COUNT_EXCEEDS_MAX_BUDGET")
        out: dict[str, dict[str, Any]] = {}
        for k, v in raw_pw.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, dict):
                raise ValueError("INVALID_PATHWAY_ENTRY")
            out[k] = v
        return out
    if isinstance(raw_pw, list) and raw_pw:
        if len(raw_pw) > MAX_PATHWAYS:
            raise ValueError("PATHWAY_COUNT_EXCEEDS_MAX_BUDGET")
        out = {}
        for item in raw_pw:
            if not isinstance(item, dict):
                raise ValueError("INVALID_PATHWAY_LIST_ITEM")
            pkey = item.get("pathway_id") or item.get("pathway_key") or item.get("id")
            if not isinstance(pkey, str) or not pkey.strip() or pkey in out:
                raise ValueError("MISSING_OR_DUPLICATE_PATHWAY_ID")
            out[pkey] = item
        return out
    raise ValueError("NONEMPTY_PATHWAYS_DICT_OR_LIST_REQUIRED")


def _extract_images_list(pw: Mapping[str, Any]) -> list[dict[str, Any]]:
    if isinstance(pw.get("images"), list):
        imgs = pw["images"]
    elif isinstance(pw.get("dft_neb_reference"), Mapping) and isinstance(
        pw["dft_neb_reference"].get("images"), list
    ):
        imgs = pw["dft_neb_reference"]["images"]
    else:
        raise ValueError("PATHWAY_IMAGES_LIST_REQUIRED")
    if len(imgs) < 3:
        raise ValueError("AT_LEAST_THREE_ORDERED_NEB_IMAGES_REQUIRED")
    if any(not isinstance(im, dict) or not isinstance(im.get("structure"), dict) for im in imgs):
        raise ValueError("EACH_IMAGE_REQUIRES_PYMATGEN_STRUCTURE_DICT")
    return imgs


def audit_neb_pathways_zero_label(
    document: Mapping[str, Any],
    *,
    target_mobile_species: str | None = None,
    force_threshold_eV_per_A: float = 0.055,
    collapsed_disp_floor_A: float = COLLAPSED_DISP_FLOOR_A,
    secondary_disp_ceil_A: float = SECONDARY_DISP_CEIL_A,
    _copy_input: bool = True,
) -> dict[str, Any]:
    """Audit an arbitrary NEB pathway JSON document without reading any energies."""
    if not isinstance(document, Mapping):
        raise ValueError("DOCUMENT_MAPPING_REQUIRED")
    for val, name in (
        (force_threshold_eV_per_A, "force_threshold_eV_per_A"),
        (collapsed_disp_floor_A, "collapsed_disp_floor_A"),
        (secondary_disp_ceil_A, "secondary_disp_ceil_A"),
    ):
        if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"POSITIVE_FINITE_THRESHOLD_REQUIRED:{name}")
    if target_mobile_species is not None and (
        not isinstance(target_mobile_species, str) or not target_mobile_species.strip()
    ):
        raise ValueError("INVALID_TARGET_MOBILE_SPECIES")

    work: dict[str, Any] = deepcopy(dict(document)) if _copy_input else dict(document)
    scrubbed_count = _scrub_and_verify_energy_fields_in_place(work)

    pathway_map = _extract_pathway_map(work)
    dft_meta = work.get("dft_calculation_metadata") if isinstance(work.get("dft_calculation_metadata"), dict) else {}
    neb_meta = dft_meta.get("neb") if isinstance(dft_meta.get("neb"), dict) else {}
    climbing_image_declared = neb_meta.get("climbing_image") is True
    raw_logs_attested = dft_meta.get("raw_solver_logs_embedded") is True

    carrier_counts: dict[str, int] = collections.Counter()
    class_counts: dict[str, int] = collections.Counter()
    excluded_pathways: list[dict[str, Any]] = []
    audited_rows: list[dict[str, Any]] = []
    raw_force_pass = 0
    perp_force_pass = 0
    forces_available_count = 0
    formula_cache: dict[tuple[tuple[str, int], ...], str] = {}

    for pkey, pw in sorted(pathway_map.items()):
        imgs = _extract_images_list(pw)
        sp0, lat0, frac0 = _fast_parse_ordered_structure_dict(imgs[0]["structure"])
        spn, _, fracn = _fast_parse_ordered_structure_dict(imgs[-1]["structure"])
        if sp0 != spn:
            raise ValueError(f"ENDPOINT_ATOM_SPECIES_ORDER_MISMATCH:{pkey}")

        d_dft = _mic_disp_fast(lat0, frac0, fracn)
        if isinstance(pw.get("full_fp_neb_input"), dict) and isinstance(
            pw["full_fp_neb_input"].get("source_start_endpoint_structure"), dict
        ):
            sp_sa, lat_sa, frac_sa = _fast_parse_ordered_structure_dict(
                pw["full_fp_neb_input"]["source_start_endpoint_structure"]
            )
            sp_sb, _, frac_sb = _fast_parse_ordered_structure_dict(
                pw["full_fp_neb_input"]["source_end_endpoint_structure"]
            )
            if len(sp_sa) != len(sp0) or len(sp_sb) != len(sp0):
                raise ValueError(f"SOURCE_ENDPOINT_ATOM_COUNT_MISMATCH:{pkey}")
            d_carrier_ref = _mic_disp_fast(lat_sa, frac_sa, frac_sb)
        else:
            d_carrier_ref = d_dft

        carrier = sp0[int(np.argmax(d_carrier_ref))]
        carrier_counts[carrier] += 1

        comp_counts = tuple(sorted(collections.Counter(sp0).items()))
        red_formula = formula_cache.get(comp_counts)
        if red_formula is None:
            red_formula = Composition(dict(comp_counts)).element_composition.reduced_formula
            formula_cache[comp_counts] = red_formula

        ident = pw.get("identifiers") if isinstance(pw.get("identifiers"), dict) else {}
        mat_id = str(ident.get("icsd_id") or ident.get("material_id") or pw.get("material_id") or red_formula)

        if target_mobile_species is not None and carrier != target_mobile_species:
            reason = f"EXCLUDED_NON_TARGET_CARRIER:{carrier}"
            class_counts[reason] += 1
            excluded_pathways.append(
                {
                    "pathway_key": pkey,
                    "material_id": mat_id,
                    "reduced_formula": red_formula,
                    "detected_carrier": carrier,
                    "reason": reason,
                }
            )
            continue

        orient = "direct"
        if isinstance(pw.get("endpoint_correspondence"), dict):
            orient = str(pw["endpoint_correspondence"].get("orientation_relation", "direct"))
        elif "orientation_relation" in pw:
            orient = str(pw["orientation_relation"])

        d_sorted = sorted((float(x) for x in d_dft), reverse=True)
        d1 = d_sorted[0]
        d2 = d_sorted[1] if len(d_sorted) > 1 else 0.0

        has_forces = all("forces_eV_per_angstrom" in imgs[idx] for idx in range(1, len(imgs) - 1))
        max_raw_f: float | None = None
        max_perp_f: float | None = None
        if has_forces:
            forces_available_count += 1
            interior_parsed = [_fast_parse_ordered_structure_dict(imgs[idx]["structure"]) for idx in range(1, len(imgs) - 1)]
            all_lats = [lat0] + [item[1] for item in interior_parsed] + [lat0]
            all_fracs = [frac0] + [item[2] for item in interior_parsed] + [fracn]
            n_atoms = len(sp0)
            raw_acc = 0.0
            perp_acc = 0.0
            for idx in range(1, len(imgs) - 1):
                lat_mat = all_lats[idx]
                dm = _mic_vec_triclinic(lat_mat, all_fracs[idx - 1], all_fracs[idx])
                dp = _mic_vec_triclinic(lat_mat, all_fracs[idx], all_fracs[idx + 1])
                tau = dm / (np.linalg.norm(dm) + 1e-15) + dp / (np.linalg.norm(dp) + 1e-15)
                tn = np.linalg.norm(tau)
                t_hat = tau / tn if tn > 1e-12 else np.zeros_like(tau)
                forces = np.asarray(imgs[idx]["forces_eV_per_angstrom"], dtype=float)
                if forces.shape != (n_atoms, 3) or not np.isfinite(forces).all():
                    raise ValueError(f"INVALID_INTERIOR_FORCES:{pkey}")
                f_perp = forces - np.sum(forces * t_hat) * t_hat
                raw_acc = max(raw_acc, float(np.linalg.norm(forces, axis=1).max()))
                perp_acc = max(perp_acc, float(np.linalg.norm(f_perp, axis=1).max()))
            max_raw_f = round(raw_acc, 4)
            max_perp_f = round(perp_acc, 4)
            if max_raw_f <= float(force_threshold_eV_per_A):
                raw_force_pass += 1
            if max_perp_f <= float(force_threshold_eV_per_A):
                perp_force_pass += 1

        if orient != "direct":
            hop_class = "EXCLUDED_ORIENTATION_UNRESOLVED"
            excluded_pathways.append(
                {
                    "pathway_key": pkey,
                    "material_id": mat_id,
                    "reduced_formula": red_formula,
                    "detected_carrier": carrier,
                    "reason": hop_class,
                }
            )
        elif d1 < float(collapsed_disp_floor_A):
            hop_class = "EXCLUDED_COLLAPSED_ENDPOINTS"
            excluded_pathways.append(
                {
                    "pathway_key": pkey,
                    "material_id": mat_id,
                    "reduced_formula": red_formula,
                    "detected_carrier": carrier,
                    "endpoint_primary_disp_A": round(d1, 4),
                    "reason": hop_class,
                }
            )
        elif d2 >= float(secondary_disp_ceil_A):
            hop_class = "CONCERTED_OR_HOST_REARRANGED_DIRECT_HOP"
        else:
            hop_class = "CLEAN_SINGLE_ION_DIRECT_HOP"

        class_counts[hop_class] += 1
        audited_rows.append(
            {
                "pathway_key": pkey,
                "material_id": mat_id,
                "reduced_formula": red_formula,
                "carrier": carrier,
                "image_count": len(imgs),
                "orientation_relation": orient,
                "hop_class": hop_class,
                "primary_disp_A": round(d1, 4),
                "secondary_disp_A": round(d2, 4),
                "interior_max_perp_force_eV_A": max_perp_f,
                "interior_max_raw_force_eV_A": max_raw_f,
            }
        )

    n_target_rows = len(audited_rows)
    saddle_admissible = bool(
        n_target_rows > 0
        and climbing_image_declared
        and raw_logs_attested
        and forces_available_count == n_target_rows
        and raw_force_pass == n_target_rows
    )
    eligible_direct = sum(
        r["hop_class"] in ("CLEAN_SINGLE_ION_DIRECT_HOP", "CONCERTED_OR_HOST_REARRANGED_DIRECT_HOP")
        for r in audited_rows
    )

    report = {
        "schema_version": AUDIT_SCHEMA,
        "target_energies_read": False,
        "scrubbed_energy_field_count": scrubbed_count,
        "parameters": {
            "target_mobile_species": target_mobile_species,
            "force_threshold_eV_per_A": float(force_threshold_eV_per_A),
            "collapsed_disp_floor_A": float(collapsed_disp_floor_A),
            "secondary_disp_ceil_A": float(secondary_disp_ceil_A),
        },
        "total_input_pathways": len(pathway_map),
        "carrier_counts": dict(sorted(carrier_counts.items())),
        "evaluated_carrier_pathways": n_target_rows,
        "eligible_direct_pathways": eligible_direct,
        "excluded_pathway_count": len(excluded_pathways),
        "classification_counts": dict(sorted(class_counts.items())),
        "force_convergence_audit": {
            "pathways_with_interior_forces": forces_available_count,
            "raw_force_norm_le_threshold_count": raw_force_pass,
            "perp_force_norm_le_threshold_count": perp_force_pass,
            "climbing_image_declared": climbing_image_declared,
            "raw_solver_logs_embedded": raw_logs_attested,
            "perp_only_false_saddle_illusion_detected": bool(
                perp_force_pass > raw_force_pass or not climbing_image_declared
            ),
        },
        "observable_admissibility": {
            "CONVERGED_DFT_NEB_FORWARD_BARRIER": (
                "CANDIDATE_PENDING_TRUSTED_REVIEW"
                if saddle_admissible
                else "DISQUALIFIED_MISSING_CLIMBING_IMAGE_RAW_FORCE_CONVERGENCE_OR_SOLVER_LOGS"
            ),
            "DIRECTIONAL_DISCRETE_BARRIER": (
                "ELIGIBLE_ON_NON_EXCLUDED_DIRECT_SUBSET" if eligible_direct > 0 else "NO_ELIGIBLE_DIRECT_PATHWAYS"
            ),
            "DISCRETE_IMAGE_SPAN": (
                "ELIGIBLE_ON_NON_COLLAPSED_SUBSET" if eligible_direct > 0 else "NO_ELIGIBLE_PATHWAYS"
            ),
        },
        "excluded_pathways": excluded_pathways,
        "rows": audited_rows,
        "claim_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
    }
    report["report_canonical_sha256"] = digest({k: v for k, v in report.items()})
    return report


def audit_neb_pathway_file_zero_label(
    input_path: Path,
    *,
    target_mobile_species: str | None = None,
    force_threshold_eV_per_A: float = 0.055,
    collapsed_disp_floor_A: float = COLLAPSED_DISP_FLOOR_A,
    secondary_disp_ceil_A: float = SECONDARY_DISP_CEIL_A,
) -> dict[str, Any]:
    """Safely read a `.json` or `.json.gz` file and run fast zero-label forensics."""
    path = Path(input_path)
    raw = read_regular_bytes_bounded(path, max_bytes=MAX_INPUT_FILE_BYTES)
    input_sha256 = hashlib.sha256(raw).hexdigest()
    json_bytes = (
        _decompress_gzip_bounded(raw, max_raw_bytes=MAX_DECOMPRESSED_JSON_BYTES)
        if path.name.lower().endswith(".gz")
        else raw
    )
    doc = _parse_strict_json_bytes(json_bytes, max_bytes=MAX_DECOMPRESSED_JSON_BYTES)
    report = audit_neb_pathways_zero_label(
        doc,
        target_mobile_species=target_mobile_species,
        force_threshold_eV_per_A=force_threshold_eV_per_A,
        collapsed_disp_floor_A=collapsed_disp_floor_A,
        secondary_disp_ceil_A=secondary_disp_ceil_A,
        _copy_input=False,
    )
    report["input_file_sha256"] = input_sha256
    report["report_canonical_sha256"] = digest(
        {k: v for k, v in report.items() if k != "report_canonical_sha256"}
    )
    return report


def split_structures_leak_free(
    records: Sequence[Mapping[str, Any]],
    *,
    calibration_fraction: float = 0.50,
    merge_by_reduced_formula: bool = True,
) -> dict[str, Any]:
    """Build a deterministic zero-label group-disjoint split (`CALIBRATION_DEV` vs `HELDOUT_EVAL`)."""
    if (
        type(calibration_fraction) not in (int, float)
        or isinstance(calibration_fraction, bool)
        or not 0.2 <= float(calibration_fraction) <= 0.8
    ):
        raise ValueError("CALIBRATION_FRACTION_OUT_OF_BOUNDS")
    if type(merge_by_reduced_formula) is not bool:
        raise ValueError("BOOLEAN_MERGE_BY_REDUCED_FORMULA_REQUIRED")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError("RECORDS_SEQUENCE_REQUIRED")
    if not 2 <= len(records) <= MAX_SPLIT_RECORDS:
        raise ValueError("AT_LEAST_TWO_AND_AT_MOST_5000_RECORDS_REQUIRED")

    work_records = deepcopy([dict(r) if isinstance(r, Mapping) else None for r in records])
    if any(r is None for r in work_records):
        raise ValueError("EACH_RECORD_MUST_BE_MAPPING")
    scrubbed_count = _scrub_and_verify_energy_fields_in_place(work_records)

    normalized: list[dict[str, Any]] = []
    structures: list[Structure] = []
    seen_ids: set[str] = set()
    for item in work_records:
        assert item is not None
        rec_id = item.get("record_id") or item.get("pathway_key") or item.get("candidate_id") or item.get("id")
        if not isinstance(rec_id, str) or not rec_id.strip() or rec_id in seen_ids:
            raise ValueError("UNIQUE_NONEMPTY_RECORD_ID_REQUIRED")
        seen_ids.add(rec_id)
        st_dict = item.get("structure")
        if not isinstance(st_dict, dict):
            raise ValueError(f"PYMATGEN_STRUCTURE_DICT_REQUIRED:{rec_id}")
        st = Structure.from_dict(st_dict)
        if not st.is_ordered:
            raise ValueError(f"ORDERED_CRYSTAL_STRUCTURE_REQUIRED:{rec_id}")
        red_formula = st.composition.element_composition.reduced_formula
        mat_id = str(item.get("material_id") or item.get("icsd_id") or red_formula).strip()
        if not mat_id:
            raise ValueError(f"NONEMPTY_MATERIAL_ID_REQUIRED:{rec_id}")
        fp_v2 = structure_candidate_fingerprint_sha256(st)
        normalized.append(
            {
                "record_id": rec_id,
                "material_id": mat_id,
                "reduced_formula": red_formula,
                "candidate_fingerprint_v2_sha256": fp_v2,
            }
        )
        structures.append(st)

    normalized_pairs = sorted(zip(normalized, structures), key=lambda pair: pair[0]["record_id"])
    normalized = [p[0] for p in normalized_pairs]
    structures = [p[1] for p in normalized_pairs]

    n = len(normalized)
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

    by_mat: dict[str, int] = {}
    formula_buckets: dict[str, list[int]] = collections.defaultdict(list)
    for idx, row in enumerate(normalized):
        mid = row["material_id"]
        if mid in by_mat:
            _union(idx, by_mat[mid])
        else:
            by_mat[mid] = idx
        formula_buckets[row["reduced_formula"]].append(idx)

    if merge_by_reduced_formula:
        for bucket in formula_buckets.values():
            first_idx = bucket[0]
            for other_idx in bucket[1:]:
                _union(first_idx, other_idx)
    else:
        for bucket in formula_buckets.values():
            m = len(bucket)
            for a in range(m):
                ia = bucket[a]
                for b in range(a + 1, m):
                    ib = bucket[b]
                    if _find(ia) != _find(ib) and near_duplicate_structure(structures[ia], structures[ib]):
                        _union(ia, ib)

    comps: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        comps[_find(i)].append(i)
    if len(comps) < 2:
        raise ValueError("AT_LEAST_TWO_DISJOINT_CRYSTAL_GROUPS_REQUIRED")

    groups_info = []
    multi_id_merges: list[list[str]] = []
    for members in comps.values():
        formulas = sorted({normalized[i]["reduced_formula"] for i in members})
        mat_ids = sorted({normalized[i]["material_id"] for i in members})
        if len(mat_ids) > 1:
            multi_id_merges.append(mat_ids)
        rkeys = sorted(normalized[i]["record_id"] for i in members)
        ghash = hashlib.sha256(("|".join(rkeys)).encode("ascii")).hexdigest()[:16]
        gid = f"CRYSTAL_GROUP:{formulas[0]}:{ghash}"
        groups_info.append((gid, members, len(members)))

    groups_info.sort(key=lambda item: (-item[2], item[0]))
    cal_cnt = 0
    eval_cnt = 0
    assign: dict[str, tuple[str, str]] = {}
    for gid, members, size in groups_info:
        if cal_cnt == 0:
            sp = "CALIBRATION_DEV"
        elif eval_cnt == 0:
            sp = "HELDOUT_EVAL"
        else:
            want_cal = (cal_cnt + size) / (cal_cnt + eval_cnt + size) <= float(calibration_fraction) + 1e-9
            sp = "CALIBRATION_DEV" if want_cal else "HELDOUT_EVAL"
        if sp == "CALIBRATION_DEV":
            cal_cnt += size
        else:
            eval_cnt += size
        for i in members:
            assign[normalized[i]["record_id"]] = (gid, sp)

    out_rows = []
    for row in normalized:
        gid, sp = assign[row["record_id"]]
        out_rows.append({**row, "group_id": gid, "split": sp})

    return {
        "schema_version": GENERAL_SPLIT_SCHEMA,
        "target_energies_read": False,
        "scrubbed_energy_field_count": scrubbed_count,
        "grouping_protocols": {
            "candidate_fingerprint_protocol_id": CANDIDATE_FINGERPRINT_PROTOCOL_ID,
            "near_duplicate_protocol_id": NEAR_DUPLICATE_PROTOCOL_ID,
        },
        "calibration_fraction_target": float(calibration_fraction),
        "total_records": n,
        "disjoint_group_count": len(groups_info),
        "calibration_dev_count": cal_cnt,
        "heldout_eval_count": eval_cnt,
        "merged_multi_material_id_groups": sorted(multi_id_merges),
        "rows": out_rows,
        "rows_canonical_sha256": digest(out_rows),
    }
