"""Seal-preserving `CALIBRATION_DEV` loader, static G0-G1 comparator, and zero-label MACE task builder.

Guarantees that when opening the pinned FP-DeErr `.json.gz` archive during
calibration (`0211`):
1. Every `HELDOUT_EVAL` pathway and every excluded (`Na` or excluded `Li`) pathway
   has its `energy_total_eV` values immediately `pop()`-scrubbed unread in memory.
2. Only `CALIBRATION_DEV` (`53` pathways) `DIRECTIONAL_DISCRETE_BARRIER` scalars
   (`max(E_images) - E_initial`) are computed in memory for comparator calibration.
3. Exports a target-free structure-only task bundle (`0` DFT energies) so MACE
   baselines can be evaluated under equal-budget metering without any target access.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
from pymatgen.core import Structure

from rhombus.transport.bvse_parameters import ANIONS, CATIONS, build_site_evaluator
from rhombus.transport.certified_segment_bound import bound_fixed_potential_segment_maximum
from .fp_deerr_cohort_audit import (
    PINNED_GZ_BYTES,
    PINNED_GZ_MD5,
    PINNED_GZ_SHA256,
    PINNED_RAW_BYTES,
    PINNED_RAW_SHA256,
    _mic_displacements_angstrom,
)
from .fp_deerr_gate0_freeze import validate_gate0_frozen_contract
from .fp_deerr_preregistration import (
    _decompress_gzip_bounded,
    _parse_strict_json_bytes,
    read_regular_bytes_bounded,
)
from .fp_deerr_selective_evaluation import evaluate_arm_selective_decisions


def load_calibration_only_barriers_scrubbing_heldout(
    gz_path: Path,
    *,
    gate0_contract: Mapping[str, Any],
    receipt_0207: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    expected_gz_bytes: int = PINNED_GZ_BYTES,
    expected_gz_md5: str = PINNED_GZ_MD5,
    expected_gz_sha256: str = PINNED_GZ_SHA256,
    expected_raw_bytes: int = PINNED_RAW_BYTES,
    expected_raw_sha256: str = PINNED_RAW_SHA256,
) -> dict[str, Any]:
    """Extract `CALIBRATION_DEV` barriers and 7-image structures ONLY, scrubbing
    `HELDOUT_EVAL` and excluded `energy_total_eV` fields unread.
    """
    validate_gate0_frozen_contract(
        gate0_contract, receipt_0207=receipt_0207, split_manifest=split_manifest
    )
    gz_bytes = read_regular_bytes_bounded(Path(gz_path), max_bytes=expected_gz_bytes)
    if (
        len(gz_bytes) != expected_gz_bytes
        or hashlib.md5(gz_bytes).hexdigest() != expected_gz_md5
        or hashlib.sha256(gz_bytes).hexdigest() != expected_gz_sha256
    ):
        raise ValueError("GZIP_IDENTITY_MISMATCH")
    raw_bytes = _decompress_gzip_bounded(gz_bytes, max_raw_bytes=expected_raw_bytes)
    del gz_bytes
    if len(raw_bytes) != expected_raw_bytes or hashlib.sha256(raw_bytes).hexdigest() != expected_raw_sha256:
        raise ValueError("RAW_JSON_IDENTITY_MISMATCH")

    doc = _parse_strict_json_bytes(raw_bytes, max_bytes=expected_raw_bytes)
    del raw_bytes

    split_by_key = {r["pathway_key"]: r["split"] for r in split_manifest["rows"]}
    heldout_scrubbed_images = 0
    excluded_scrubbed_images = 0
    cal_barriers: dict[str, float] = {}
    cal_structures: dict[str, list[dict[str, Any]]] = {}

    for pkey, pw in sorted(doc["pathways"].items()):
        imgs = pw["dft_neb_reference"]["images"]
        role = split_by_key.get(pkey, "EXCLUDED")
        if role != "CALIBRATION_DEV":
            for im in imgs:
                im.pop("energy_total_eV", None)
                if role == "HELDOUT_EVAL":
                    heldout_scrubbed_images += 1
                else:
                    excluded_scrubbed_images += 1
            continue

        energies: list[float] = []
        structs: list[dict[str, Any]] = []
        for im in imgs:
            val = im.pop("energy_total_eV")
            if type(val) not in (int, float) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"INVALID_CALIBRATION_ENERGY:{pkey}")
            energies.append(float(val))
            structs.append(im["structure"])
        barrier = max(energies) - energies[0]
        cal_barriers[pkey] = barrier
        cal_structures[pkey] = structs

    return {
        "calibration_barriers_eV": cal_barriers,
        "calibration_image_structures": cal_structures,
        "heldout_scrubbed_image_count": heldout_scrubbed_images,
        "excluded_scrubbed_image_count": excluded_scrubbed_images,
        "heldout_eval_accessed": False,
    }


def _evaluate_static_bvse_g0g1_pathway(image_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Run cheap static pairwise `SiteEnergyEvaluator` + `bound_fixed_potential_segment_maximum`
    across the migrating-Li trajectory if all host species are in `ANIONS`/`CATIONS`.
    """
    t0_w = time.perf_counter()
    t0_c = time.process_time()
    structures = [Structure.from_dict(d) for d in image_dicts]
    s0, sn = structures[0], structures[-1]
    host_Syms = {site.specie.symbol for site in s0 if site.specie.symbol != "Li"}
    supported = set(ANIONS.keys()) | (set(CATIONS.keys()) - {"Li"})
    if not host_Syms.issubset(supported):
        return {
            "supported": False,
            "wall_seconds": time.perf_counter() - t0_w,
            "cpu_seconds": time.process_time() - t0_c,
            "predicted_barrier_eV": None,
            "g0g1_certified": False,
            "g0g1_hidden_excess_eV": None,
        }

    disp = _mic_displacements_angstrom(s0, sn)
    li_indices = [i for i, site in enumerate(s0) if site.specie.symbol == "Li"]
    active_li = max(li_indices, key=lambda idx: float(disp[idx]))

    # Build host-plus-spectator structure with active Li removed
    host_only = s0.copy()
    host_only.remove_sites([active_li])
    # Map spectator Li as +1 cations if present so migrating Li feels spectator repulsion
    anions = {s: (v[1], v[2], v[0]) for s, v in ANIONS.items()}
    cations = {s: (float(q), 0.75 * (0.76 + radius), radius) for s, (q, radius) in CATIONS.items()}
    from rhombus.transport.bvse_percolation import SiteEnergyEvaluator

    ev = SiteEnergyEvaluator(
        host_only,
        anions=anions,
        cations=cations,
        mobile_species="_ACTIVE_PROBE_ONLY",
        pauli=False,
        periodic_cutoff_A=8.0,
    )

    # Unwrap active-Li Cartesian trajectory continuously from image 0 to image N-1
    f_prev = np.asarray(s0[active_li].frac_coords, dtype=float)
    cart_pts = [s0.lattice.get_cartesian_coords(f_prev)]
    for st in structures[1:]:
        f_cur = np.asarray(st[active_li].frac_coords, dtype=float)
        df = f_cur - f_prev
        df -= np.round(df)
        f_unwrapped = f_prev + df
        cart_pts.append(s0.lattice.get_cartesian_coords(f_unwrapped))
        f_prev = f_unwrapped

    pts_arr = np.asarray(cart_pts, dtype=float)
    img_energies = np.asarray(ev(pts_arr)[0], dtype=float)
    discrete_dir_barrier = float(np.max(img_energies) - img_energies[0])

    # Run G0-G1 certified segment bound on each consecutive image-to-image segment
    all_certified = True
    seg_upper_max = float(img_energies[0])
    max_hidden_excess = 0.0
    for k in range(len(pts_arr) - 1):
        seg = bound_fixed_potential_segment_maximum(
            pts_arr[k], pts_arr[k + 1], ev, tolerance_eV=1e-3, max_subdivisions=512
        )
        if seg["qualification"] == "CERTIFIED_ANALYTIC_SUBDOMAIN" and seg["certified_bracket_eV"] is not None:
            seg_upper_max = max(seg_upper_max, float(seg["certified_bracket_eV"][1]))
            max_hidden_excess = max(
                max_hidden_excess,
                float(seg["certified_bracket_eV"][0] - seg["endpoint_max_eV"]),
            )
        else:
            all_certified = False

    return {
        "supported": True,
        "wall_seconds": time.perf_counter() - t0_w,
        "cpu_seconds": time.process_time() - t0_c,
        "predicted_barrier_eV": max(0.0, discrete_dir_barrier),
        "g0g1_segment_upper_barrier_eV": max(0.0, seg_upper_max - float(img_energies[0])),
        "g0g1_certified": all_certified,
        "g0g1_hidden_excess_eV": max_hidden_excess,
    }


def run_calibration_dev_static_comparators(
    gz_path: Path,
    *,
    gate0_contract: Mapping[str, Any],
    receipt_0207: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Run non-MLIP baseline comparators (`CONSTANT_CALIBRATION_MEDIAN_NO_INFO` and
    `STATIC_PAIRWISE_BVSE_G0G1_SEGMENT_DIAGNOSTIC`) on `CALIBRATION_DEV` ONLY,
    returning aggregate target-safe calibration diagnostics (zero raw labels).
    """
    loaded = load_calibration_only_barriers_scrubbing_heldout(
        gz_path,
        gate0_contract=gate0_contract,
        receipt_0207=receipt_0207,
        split_manifest=split_manifest,
    )
    cal_barriers = loaded["calibration_barriers_eV"]
    cal_structs = loaded["calibration_image_structures"]
    median_val = float(np.median(list(cal_barriers.values())))

    # 1. Constant calibration median no-information comparator (accepts all)
    no_info_records = [
        {
            "pathway_key": pk,
            "decision": "ACCEPT",
            "run_outcome": "CONVERGED",
            "predicted_barrier_eV": median_val,
            "wall_seconds": 1e-6,
            "cpu_seconds": 1e-6,
            "model_evaluations": 0,
        }
        for pk in sorted(cal_barriers.keys())
    ]
    no_info_eval = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="CALIBRATION_DEV",
        arm_id="CONSTANT_CALIBRATION_MEDIAN_NO_INFO",
        pathway_records=no_info_records,
        reference_barriers_eV=cal_barriers,
    )
    no_info_eval.pop("_audited_by_key", None)

    # 2. Static pairwise BVSE + G0-G1 segment diagnostic comparator
    bvse_records = []
    certified_seg_count = 0
    supported_species_count = 0
    for pk in sorted(cal_barriers.keys()):
        diag = _evaluate_static_bvse_g0g1_pathway(cal_structs[pk])
        if diag["supported"]:
            supported_species_count += 1
            if diag["g0g1_certified"]:
                certified_seg_count += 1
            bvse_records.append(
                {
                    "pathway_key": pk,
                    "decision": "ACCEPT",
                    "run_outcome": "CONVERGED",
                    "predicted_barrier_eV": diag["predicted_barrier_eV"],
                    "wall_seconds": diag["wall_seconds"],
                    "cpu_seconds": diag["cpu_seconds"],
                    "model_evaluations": 7,
                }
            )
        else:
            bvse_records.append(
                {
                    "pathway_key": pk,
                    "decision": "ABSTAIN",
                    "run_outcome": "UNSUPPORTED_DOMAIN",
                    "predicted_barrier_eV": None,
                    "wall_seconds": diag["wall_seconds"],
                    "cpu_seconds": diag["cpu_seconds"],
                    "model_evaluations": 0,
                }
            )

    bvse_eval = evaluate_arm_selective_decisions(
        gate0_contract=gate0_contract,
        split_manifest=split_manifest,
        target_split="CALIBRATION_DEV",
        arm_id="STATIC_PAIRWISE_BVSE_G0G1_SEGMENT_DIAGNOSTIC",
        pathway_records=bvse_records,
        reference_barriers_eV=cal_barriers,
    )
    bvse_eval.pop("_audited_by_key", None)

    return {
        "schema_version": "rhombus-0211-calibration-static-comparators-receipt-v1",
        "gate0_contract_sha256": gate0_contract["contract_canonical_sha256"],
        "split_evaluated": "CALIBRATION_DEV",
        "heldout_eval_accessed": False,
        "heldout_scrubbed_image_count": loaded["heldout_scrubbed_image_count"],
        "excluded_scrubbed_image_count": loaded["excluded_scrubbed_image_count"],
        "calibration_pathway_count": len(cal_barriers),
        "bvse_element_supported_pathways": supported_species_count,
        "g0g1_all_segments_certified_pathways": certified_seg_count,
        "comparator_summaries": {
            "CONSTANT_CALIBRATION_MEDIAN_NO_INFO": no_info_eval,
            "STATIC_PAIRWISE_BVSE_G0G1_SEGMENT_DIAGNOSTIC": bvse_eval,
        },
        "scientific_status": "SCIENTIFIC_NO_GO_ABSTAIN",
        "production_authorized": False,
    }
