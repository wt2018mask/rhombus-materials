"""Non-executing plan and numeric controls for the owner TRAIN energy pilot.

No model loads, archive reads or numerical predictions occur in this module.
This is not an inference runner or authorization to execute science.
"""
from __future__ import annotations
import math
from hashlib import sha256
import json
from importlib import metadata
from pathlib import Path

from .tier_a_train_reference_semantics import EDGES
from .tier_a_checkpoint_supply import ASSET_INVENTORY, SMALL_ID, MEDIUM_ID
from .tier_a_model_neb_preflight import verify_local_binary_bytes
from .tier_a_preflight import ZIP_SHA256


def summarize_profile(energies, reference):
    if type(energies) is not list or len(energies) != 5:
        raise ValueError('EXACT_FIVE_ENERGIES_REQUIRED')
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in energies):
        raise ValueError('FINITE_ENERGIES_REQUIRED')
    if type(reference) not in (float, int) or not math.isfinite(reference):
        raise ValueError('REFERENCE_INVALID')
    span = max(energies) - min(energies)
    if not math.isfinite(span):
        raise ValueError('ENERGY_RANGE_INVALID')
    error = span - reference
    return {'span_eV': span, 'reference_eV': reference, 'signed_error_eV': error,
            'absolute_error_eV': abs(error), 'max_indices': [i for i, x in enumerate(energies) if x == max(energies)],
            'min_indices': [i for i, x in enumerate(energies) if x == min(energies)]}


def build_plan(reference_path, archive_path, small_path, medium_path, *, expected_reference_sha256, reference_access_authorized=False):
    if reference_access_authorized is not True:
        raise PermissionError('REFERENCE_REPORT_ACCESS_NOT_AUTHORIZED')
    if not reference_path or not isinstance(expected_reference_sha256, str) or len(expected_reference_sha256) != 64 or any(c not in '0123456789abcdef' for c in expected_reference_sha256):
        raise ValueError('EXPLICIT_REFERENCE_PATH_AND_SHA_REQUIRED')
    verify_local_binary_bytes(Path(archive_path), expected_sha256=ZIP_SHA256,
                              expected_size_bytes=68_583_182)
    raw = Path(reference_path).read_bytes()
    if sha256(raw).hexdigest() != expected_reference_sha256:
        raise ValueError('REFERENCE_REPORT_HASH_MISMATCH')
    report = json.loads(raw)
    if (report.get('schema_version') != 'rhombus-0205-four-train-reference-semantics-observation-v1'
        or report.get('source_archive_sha256') != ZIP_SHA256 or report.get('model_evaluations') != 0
        or report.get('validation_test_target_reads') != 0 or report.get('benchmark_status') != 'BENCHMARK_NOT_FROZEN'
        or report.get('energy_units') != 'eV (EXTERNAL_ASSUMPTION_NOT_VERIFIED_IN_XYZ)'
        or report.get('energy_basis') != 'total-energy-per-same-supercell (EXTERNAL_ASSUMPTION)'):
        raise ValueError('REFERENCE_REPORT_SOURCE_MISMATCH')
    rows = report.get('rows')
    if type(rows) is not list or len(rows) != 4:
        raise ValueError('REFERENCE_ROWS_INVALID')
    data = {row['edge_id']: row for row in rows}
    if len(data) != 4 or set(data) != set(EDGES):
        raise ValueError('REFERENCE_EDGE_IDENTITY_MISMATCH')
    if any(data[e].get('group') != 'TRAIN_ONLY' or data[e].get('images') != 5 or type(data[e].get('reference_em_dft_eV')) not in (int,float) or not math.isfinite(data[e]['reference_em_dft_eV']) or type(data[e].get('relaxed_span_eV')) not in (int,float) or not math.isfinite(data[e]['relaxed_span_eV']) or abs(data[e]['reference_em_dft_eV']-data[e]['relaxed_span_eV']) > 1e-8 for e in EDGES):
        raise ValueError('REFERENCE_VALUES_OR_IMAGES_MISMATCH')
    for role, path in ((SMALL_ID, small_path), (MEDIUM_ID, medium_path)):
        spec = ASSET_INVENTORY[role]
        verify_local_binary_bytes(Path(path), expected_sha256=spec['reference_sha256'],
                                  expected_size_bytes=spec['size_bytes'])
    versions = {}
    for pkg in ('ase', 'torch', 'mace-torch'):
        try: versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError: versions[pkg] = None
    return {'schema_version': 'rhombus-train-energy-pilot-plan-v1',
        'status': 'EXPLORATORY_PLAN_NOT_EXECUTABLE', 'execution_authorized': False,
        'benchmark_status': 'BENCHMARK_NOT_FROZEN', 'scientific_status': 'SCIENTIFIC_NO_GO_ABSTAIN',
        'source_zip_path': str(archive_path), 'source_zip_sha256': ZIP_SHA256,
        'reference_report_sha256': expected_reference_sha256,
        'reference_units': 'eV_external_assumption_not_independently_verified',
        'paths': [{'edge_id': e, 'images': 5,
                   'relaxed_member_sha256': data[e]['raw_relaxed_sha256']} for e in sorted(EDGES)],
        'models': [{'role': role, 'path': str(path), 'sha256': ASSET_INVENTORY[role]['reference_sha256'],
                    'size_bytes': ASSET_INVENTORY[role]['size_bytes'],
                    'official_release_asset_url': ASSET_INVENTORY[role]['source_url']} for role, path in
                   ((SMALL_ID, small_path), (MEDIUM_ID, medium_path))],
        'model_identity_claim': 'CHECKSUM_MATCH_NOT_PUBLISHER_SIGNATURE_OR_TRAINING_INDEPENDENCE',
        'runtime': {'device': 'cpu', 'dtype': 'float64', 'threads': 2, 'versions': versions,
                    'wall_seconds_cumulative_limit': 900, 'peak_rss_per_process_bytes_limit': 4 * 1024**3},
        'observable': 'max(E_model_images)-min(E_model_images)',
        'error': 'model_span_minus_audited_em_dft', 'planned_evaluations': 40,
        'denominator': 'ALL_2_MODELS_X_4_PATHS_X_5_IMAGES_INCLUDING_FAILURES',
        'heldout_access': False, 'relaxation': False, 'model_inference_executed': False,
        'remaining_blockers': ['OWNER_OPERATED_SOURCE_EXTRACTION_NOT_IMPLEMENTED',
                               'RESOURCE_ENFORCED_INFERENCE_RUNNER_NOT_IMPLEMENTED']}
