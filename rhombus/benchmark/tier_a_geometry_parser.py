"""Label-free geometry parsing copied from the retained pilot semantics."""
import math
import re
MAX_MEMBER_BYTES=8*1024*1024
FRAME_COUNT=5
LATTICE=re.compile(rb'(?:^|\s)Lattice="([^"]+)"(?=\s|$)')
PBC=re.compile(rb'(?:^|\s)pbc="([^"]+)"(?=\s|$)')
PROPS=re.compile(rb'(?:^|\s)Properties=([^\s"]+)(?=\s|$)')
FLOAT=re.compile(rb'[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\Z')
SPECIES=re.compile(rb'[A-Z][a-z]?\Z')
class PilotError(ValueError):
    pass

def _number(token: bytes) -> float:
    if not FLOAT.fullmatch(token):
        raise PilotError('BAD_NUMBER')
    value = float(token)
    if not math.isfinite(value):
        raise PilotError('NONFINITE_NUMBER')
    return value

def _unique_field(header: bytes, pattern: re.Pattern, field: str) -> bytes:
    matches = pattern.findall(header)
    if len(matches) != 1:
        raise PilotError('MISSING_OR_DUPLICATE_' + field)
    return matches[0]

def _geometry_only(data: bytes, n_atoms: int) -> list[dict]:
    """Strictly read geometry. Never extract, parse, or return energy metadata."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_MEMBER_BYTES:
        raise PilotError('BAD_XYZ_LENGTH')
    lines = data.splitlines()
    if not lines or len(lines) > 5 * (n_atoms + 2):
        raise PilotError('BAD_XYZ_FRAME_SIZE')
    frames = []
    cursor = 0
    previous_species = previous_cell = None
    while cursor < len(lines):
        if len(frames) >= FRAME_COUNT:
            raise PilotError('EXTRA_FRAME')
        if lines[cursor] != str(n_atoms).encode() or cursor + n_atoms + 2 > len(lines):
            raise PilotError('ATOM_COUNT_OR_TRUNCATION')
        header = lines[cursor + 1]
        if len(header) > 16384 or b'\x00' in header:
            raise PilotError('BAD_XYZ_HEADER')
        cell = [_number(x) for x in _unique_field(header, LATTICE, 'LATTICE').split()]
        if len(cell) != 9:
            raise PilotError('INVALID_LATTICE')
        a,b,c,d,e,f,g,h,i = cell
        det = a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
        if abs(det) <= 1e-12 or not math.isfinite(det):
            raise PilotError('SINGULAR_LATTICE')
        if _unique_field(header, PBC, 'PBC').split() != [b'T', b'T', b'T']:
            raise PilotError('UNEXPECTED_PBC')
        props = _unique_field(header, PROPS, 'PROPERTIES')
        if not (props == b'species:S:1:pos:R:3' or props.startswith(b'species:S:1:pos:R:3:')):
            raise PilotError('UNSUPPORTED_PROPERTIES')
        species, positions = [], []
        for line in lines[cursor+2:cursor+2+n_atoms]:
            if not line or len(line) > 16384:
                raise PilotError('BAD_ATOM_LINE')
            chunks = line.split()
            if len(chunks) < 4 or SPECIES.fullmatch(chunks[0]) is None:
                raise PilotError('BAD_ATOM_COLUMNS')
            species.append(chunks[0].decode('ascii'))
            positions.append([_number(chunk) for chunk in chunks[1:4]])
        if previous_species is not None and species != previous_species:
            raise PilotError('SPECIES_ORDER_CHANGED')
        if previous_cell is not None and any(abs(x-y) > 1e-6 for x,y in zip(previous_cell,cell)):
            raise PilotError('CELL_CHANGED')
        previous_species, previous_cell = species, cell
        frames.append({'species':species,'positions':positions,'cell':cell})
        cursor += n_atoms + 2
    if len(frames) != FRAME_COUNT:
        raise PilotError('FIVE_FRAMES_REQUIRED')
    return frames
