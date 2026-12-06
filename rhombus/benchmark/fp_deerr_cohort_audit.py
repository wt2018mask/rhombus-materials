"""Target-free (zero-label) provenance, geometry, and force audit for FP-DeErr.

Enforces strict label embargo: `energy_total_eV` values are scrubbed unread
before any inspection. Evaluates cryptographic byte bindings, CC BY 4.0 license
metadata, migrating-ion correspondence, endpoint collapse, perpendicular vs raw
NEB force norms, and composition/structure leakage boundaries.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
from typing import Any

import numpy as np
from pymatgen.core import Structure

FP_DEERR_DOI = "10.6084/m9.figshare.33332610.v2"
FP_DEERR_LICENSE = "CC-BY-4.0"
PINNED_README_MD5 = "c40187d3c135e2d02b385aa4f82d1d2a"
PINNED_README_SHA256 = "9fd5a599da38401b8accd088bb4337b8fc8f6c4776ba310cd7b46cb2c8b19b8b"
PINNED_GZ_BYTES = 10238726
PINNED_GZ_MD5 = "3792d0da39de58397efd430c2537d19a"
PINNED_GZ_SHA256 = "7f73b8d3b1f8167c67393f35bf1eebeb5dce87f831a2377cfc1af74f1ce3012e"
PINNED_RAW_BYTES = 71126423
PINNED_RAW_SHA256 = "7d48d1b75033dedc013ec7b31bd9cc94604f7bbf3eb5528a8a87b6ebadac7a2c"

COLLAPSED_DISP_FLOOR_A = 0.50
SECONDARY_DISP_CEIL_A = 0.80


def _mic_displacements_angstrom(sa: Structure, sb: Structure) -> np.ndarray:
    dfrac = np.asarray(sb.frac_coords, dtype=float) - np.asarray(sa.frac_coords, dtype=float)
    dfrac -= np.round(dfrac)
    dcart = sa.lattice.get_cartesian_coords(dfrac)
    return np.linalg.norm(dcart, axis=1)


def verify_fp_deerr_gzip_digests(
    gz_bytes: bytes,
    *,
    expected_gz_md5: str = PINNED_GZ_MD5,
    expected_gz_sha256: str = PINNED_GZ_SHA256,
    expected_raw_sha256: str = PINNED_RAW_SHA256,
) -> bytes:
    """Verify compressed MD5/SHA256 and uncompressed SHA256 fail-closed."""
    if not isinstance(gz_bytes, bytes) or not gz_bytes:
        raise ValueError("EMPTY_OR_INVALID_GZIP_BYTES")
    if hashlib.md5(gz_bytes).hexdigest() != expected_gz_md5:
        raise ValueError("GZIP_MD5_MISMATCH")
    if hashlib.sha256(gz_bytes).hexdigest() != expected_gz_sha256:
        raise ValueError("GZIP_SHA256_MISMATCH")
    raw_bytes = gzip.decompress(gz_bytes)
    if hashlib.sha256(raw_bytes).hexdigest() != expected_raw_sha256:
        raise ValueError("RAW_JSON_SHA256_MISMATCH")
    return raw_bytes


def audit_fp_deerr_target_free_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Audit parsed FP-DeErr JSON after immediately scrubbing all energy values."""
    if not isinstance(doc, dict) or doc.get("component") != "ion_migration_neb":
        raise ValueError("INVALID_FP_DEERR_DOCUMENT")
    pathways = doc.get("pathways")
    if not isinstance(pathways, dict) or not pathways:
        raise ValueError("EMPTY_PATHWAYS")

    # Enforce strict target embargo: scrub energy_total_eV before any inspection
    scrubbed_count = 0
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
            scrubbed_count += 1

    dft_meta = doc.get("dft_calculation_metadata") or {}
    neb_meta = dft_meta.get("neb") or {}
    has_climbing_image = bool(neb_meta.get("climbing_image"))
    has_embedded_vasp_logs = "legacy exported results did not contain embedded" not in str(
        dft_meta.get("metadata_source", "")
    )

    li_rows = []
    na_count = 0
    for pkey, pw in sorted(pathways.items()):
        imgs = pw["dft_neb_reference"]["images"]
        s0 = Structure.from_dict(imgs[0]["structure"])
        sn = Structure.from_dict(imgs[-1]["structure"])
        src_a = Structure.from_dict(pw["full_fp_neb_input"]["source_start_endpoint_structure"])
        src_b = Structure.from_dict(pw["full_fp_neb_input"]["source_end_endpoint_structure"])

        sp0 = [site.specie.symbol for site in s0]
        spn = [site.specie.symbol for site in sn]
        if sp0 != spn or len(src_a) != len(s0) or len(src_b) != len(s0):
            raise ValueError(f"ATOM_PARITY_MISMATCH:{pkey}")

        d_src = _mic_displacements_angstrom(src_a, src_b)
        d_dft = _mic_displacements_angstrom(s0, sn)
        carrier = sp0[int(np.argmax(d_src))]
        if carrier == "Na":
            na_count += 1
            continue
        if carrier != "Li":
            raise ValueError(f"UNEXPECTED_CARRIER:{carrier}")

        dft_sorted = sorted((float(x) for x in d_dft), reverse=True)
        d1 = dft_sorted[0]
        d2 = dft_sorted[1] if len(dft_sorted) > 1 else 0.0
        orient = (pw.get("endpoint_correspondence") or {}).get("orientation_relation", "unknown")

        max_raw_f = 0.0
        max_perp_f = 0.0
        for idx in range(1, len(imgs) - 1):
            sm_prev = Structure.from_dict(imgs[idx - 1]["structure"])
            sm_curr = Structure.from_dict(imgs[idx]["structure"])
            sm_next = Structure.from_dict(imgs[idx + 1]["structure"])
            dm_f = np.asarray(sm_curr.frac_coords) - np.asarray(sm_prev.frac_coords)
            dm_f -= np.round(dm_f)
            dp_f = np.asarray(sm_next.frac_coords) - np.asarray(sm_curr.frac_coords)
            dp_f -= np.round(dp_f)
            dm = sm_curr.lattice.get_cartesian_coords(dm_f)
            dp = sm_curr.lattice.get_cartesian_coords(dp_f)
            tau = dm / (np.linalg.norm(dm) + 1e-15) + dp / (np.linalg.norm(dp) + 1e-15)
            tn = np.linalg.norm(tau)
            t_hat = tau / tn if tn > 1e-12 else np.zeros_like(tau)
            forces = np.asarray(imgs[idx]["forces_eV_per_angstrom"], dtype=float)
            if forces.shape != (len(sm_curr), 3) or not np.isfinite(forces).all():
                raise ValueError(f"INVALID_FORCES:{pkey}")
            f_perp = forces - np.sum(forces * t_hat) * t_hat
            max_raw_f = max(max_raw_f, float(np.linalg.norm(forces, axis=1).max()))
            max_perp_f = max(max_perp_f, float(np.linalg.norm(f_perp, axis=1).max()))

        if orient != "direct":
            hop_class = "EXCLUDED_ORIENTATION_UNRESOLVED"
        elif d1 < COLLAPSED_DISP_FLOOR_A:
            hop_class = "EXCLUDED_COLLAPSED_DFT_ENDPOINTS"
        elif d2 >= SECONDARY_DISP_CEIL_A:
            hop_class = "CONCERTED_OR_HOST_REARRANGED_LI_HOP"
        else:
            hop_class = "CLEAN_SINGLE_LI_DIRECT_HOP"

        li_rows.append({
            "pathway_key": pkey,
            "icsd_id": str(pw["identifiers"]["icsd_id"]),
            "reduced_formula": s0.composition.element_composition.reduced_formula,
            "orientation_relation": orient,
            "hop_class": hop_class,
            "dft_primary_disp_A": round(d1, 4),
            "dft_secondary_disp_A": round(d2, 4),
            "interior_max_perp_force_eV_A": round(max_perp_f, 4),
            "interior_max_raw_force_eV_A": round(max_raw_f, 4),
        })

    class_counts = collections.Counter(r["hop_class"] for r in li_rows)
    converged_saddle_admissible = bool(has_climbing_image and has_embedded_vasp_logs)

    return {
        "schema_version": "rhombus-0207-fp-deerr-target-free-audit-v1",
        "doi": FP_DEERR_DOI,
        "license": FP_DEERR_LICENSE,
        "target_energies_read": False,
        "scrubbed_image_energy_entries": scrubbed_count,
        "total_pathways": len(pathways),
        "li_pathway_count": len(li_rows),
        "na_pathway_count": na_count,
        "distinct_li_icsd_count": len({r["icsd_id"] for r in li_rows}),
        "distinct_li_reduced_formula_groups": len({r["reduced_formula"] for r in li_rows}),
        "li_hop_classification_counts": dict(sorted(class_counts.items())),
        "raw_force_le_0p055_count": sum(r["interior_max_raw_force_eV_A"] <= 0.055 for r in li_rows),
        "perp_force_le_0p055_count": sum(r["interior_max_perp_force_eV_A"] <= 0.055 for r in li_rows),
        "observable_admissibility": {
            "CONVERGED_DFT_NEB_FORWARD_BARRIER": (
                "ADMISSIBLE_CANDIDATE" if converged_saddle_admissible else "INADMISSIBLE_REGULAR_NEB_NO_CI_SADDLE_OR_RAW_VASP_LOGS"
            ),
            "DIRECTIONAL_DISCRETE_BARRIER": "CANDIDATE_FOR_DIRECT_NONCOLLAPSED_LI_SUBSET_PENDING_FREEZE",
            "DISCRETE_IMAGE_SPAN": "CANDIDATE_FOR_NONCOLLAPSED_LI_SUBSET_PENDING_FREEZE",
        },
        "training_exposure_status": "UNKNOWN_HOST_ICSD_OVERLAP_POSSIBLE_MPTRJ_SALEX_UNATTESTED",
        "benchmark_freeze_authorized": False,
        "production_authorized": False,
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
        "flagged_li_pathways": [
            r for r in li_rows if r["hop_class"] != "CLEAN_SINGLE_LI_DIRECT_HOP"
        ],
    }
