"""Synthetic-only components for a future separately authorized reference audit.

No real archive access is provided here. Values passed to these functions must
be synthetic. A separate authorization and source-bound reader are required.
"""
from __future__ import annotations
import math
import re
from .tier_a_observable_diagnostic import inspect_profile
from .tier_a_initial_geometry import _cell, _one, LATTICE, PBC, PROPERTIES, SYMBOL

EDGES = ("mp-777350_8_5_1_-1_0", "mp-1186148_1_2_0_0_1",
         "mp-765219_4_7_0_0_0", "mp-758202_0_1_1_1_0")
DIAGNOSTIC_ABS_TOL_EV = 0.001


def synthetic_index_em_dft(blob: bytes, selected: tuple[str, ...] = EDGES):
    """Parse only selected synthetic row column 5; nonselected labels stay bytes."""
    if type(blob) is not bytes or len(blob) > 1_000_000 or selected != EDGES:
        raise ValueError("INVALID_SYNTHETIC_SCOPE")
    lines = blob.splitlines()
    if not lines or lines[0] != b'material_id,edge_id,chemsys,has_specific_TM,em_bvse,em_dft,_split':
        raise ValueError("INDEX_HEADER_INVALID")
    result = {}
    for line in lines[1:]:
        if b'"' in line or len(line) > 4096:
            raise ValueError("QUOTED_OR_OVERSIZED_INDEX_ROW")
        fields = line.split(b',')
        if len(fields) != 7:
            raise ValueError("INDEX_COLUMNS_INVALID")
        if fields[1] not in tuple(x.encode('ascii') for x in EDGES):
            continue
        edge = fields[1].decode('ascii')
        if edge in result or fields[6] != b'train':
            raise ValueError("DUPLICATE_OR_NONTRAIN_EDGE")
        try:
            value = float(fields[5])
        except ValueError as exc:
            raise ValueError("SELECTED_VALUE_INVALID") from exc
        if not math.isfinite(value):
            raise ValueError("SELECTED_VALUE_NONFINITE")
        result[edge] = value
    if set(result) != set(EDGES):
        raise ValueError("FOUR_TRAIN_ROWS_REQUIRED")
    return result


def synthetic_profile_report(energies, indexed_value, *, energy_units, energy_basis):
    """Classify synthetic numbers only; no model or reference inference."""
    if energy_units != 'eV' or energy_basis != 'per_cell':
        raise ValueError("ENERGY_UNITS_OR_BASIS_UNRESOLVED")
    if type(indexed_value) not in (int, float) or not math.isfinite(indexed_value):
        raise ValueError("INDEXED_ENERGY_INVALID")
    profile = inspect_profile(energies)
    residual = profile['span_eV'] - indexed_value
    return {**profile, 'em_dft_csv_eV': indexed_value, 'span_relaxed_eV': profile['span_eV'],
            'signed_residual_eV': residual,
            'within_diagnostic_tolerance': abs(residual) <= DIAGNOSTIC_ABS_TOL_EV,
            'tolerance_eV': DIAGNOSTIC_ABS_TOL_EV,
            'status': 'SYNTHETIC_ONLY_NOT_REFERENCE_VALIDATION'}


def parse_relaxed_xyz_synthetic(blob: bytes, *, units: str, basis: str, initial_species, initial_cell):
    """Strict synthetic format only; actual publisher energy schema is unknown.

    Accepted synthetic header has exactly one energy= token; energy and geometry
    are read, not force or stress. No per-atom or implicit unit conversion.
    """
    if units != 'eV' or basis != 'per_cell':
        raise ValueError('UNQUALIFIED_ENERGY_UNITS')
    if type(blob) is not bytes or not 0 < len(blob) <= 8 * 1024 * 1024:
        raise ValueError('RELAXED_BYTES_INVALID')
    lines = blob.splitlines()
    nline, energies = 0, []
    while nline < len(lines):
        if len(energies) >= 64 or len(lines[nline]) > 10 or not lines[nline].isdigit():
            raise ValueError('IMAGE_COUNT_OR_ATOM_COUNT_INVALID')
        n = int(lines[nline])
        if not 0 < n <= 8192 or nline + n + 2 > len(lines):
            raise ValueError('TRUNCATED_OR_INVALID_FRAME')
        head = lines[nline + 1]
        if len(head) > 16384:
            raise ValueError('HEADER_TOO_LARGE')
        if _one(head, PROPERTIES, 'PROPERTIES') != b'species:S:1:pos:R:3':
            raise ValueError('UNSUPPORTED_PROPERTIES')
        if _one(head, PBC, 'PBC').split() != [b'T', b'T', b'T']:
            raise ValueError('PBC_INVALID')
        cell, _ = _cell(head)
        if tuple(cell) != tuple(initial_cell):
            raise ValueError('CELL_MISMATCH')
        keys = re.findall(rb'(?<![A-Za-z0-9_])(energy|free_energy)=([^\s]+)', head)
        if len(keys) != 1 or keys[0][0] != b'energy':
            raise ValueError('REFERENCE_ENERGY_SCHEMA_UNKNOWN')
        try:
            energy = float(keys[0][1])
        except ValueError as exc:
            raise ValueError('INVALID_ENERGY') from exc
        if not math.isfinite(energy):
            raise ValueError('INVALID_ENERGY')
        species = []
        for row in lines[nline + 2:nline + 2 + n]:
            cols = row.split()
            if len(row) > 16384 or len(cols) != 4 or SYMBOL.fullmatch(cols[0]) is None:
                raise ValueError('GEOMETRY_ROW_INVALID')
            try:
                coords = [float(x) for x in cols[1:]]
            except ValueError as exc:
                raise ValueError('INVALID_COORDINATE') from exc
            if not all(math.isfinite(x) for x in coords):
                raise ValueError('INVALID_COORDINATE')
            species.append(cols[0].decode('ascii'))
        if tuple(species) != tuple(initial_species):
            raise ValueError('SPECIES_ORDER_MISMATCH')
        energies.append(energy)
        nline += n + 2
    if len(energies) < 3:
        raise ValueError('TOO_FEW_IMAGES')
    return {'energies': energies, 'images': len(energies),
            'initial_image_count_matches': len(energies) == 5,
            'source_schema': 'SYNTHETIC_ONLY_REAL_SOURCE_UNVERIFIED'}


def audit_approved_train_reference(*args, **kwargs):
    """Closed before opening any inputs; a future human-authorized bridge is needed."""
    raise PermissionError('TRAIN_REFERENCE_ACCESS_NOT_AUTHORIZED')
