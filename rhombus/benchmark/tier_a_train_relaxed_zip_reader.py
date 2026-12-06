"""Offline, gated, four-TRAIN-edge-only LiTraj reference semantics reader.

No model, DFT or NEB calculation. Never reads VAL/TEST targets or non-allowlisted
XYZ members. A user-authored permit is a scoped human assertion, NOT a digital
signature; neither file hashes nor a passing audit certify DFT convergence.

Production archive identity is pinned in read_authorized_train_reference().
The internal _inspect_entries() is unit-tested on SYNTHETIC ZIPs only.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import zipfile
import zlib
import sys
from typing import Any

ARCHIVE_SHA256 = "b7a99d89337902e9e1da319f57547170fdb132bf15bf6ffef03a0140e2207d7f"
ARCHIVE_SIZE = 68_583_182
PINNED_BUDGET_RAW_SHA256 = "5b925dfa25a2af487c1e0dfca3404ed8255feb18d7c9af1c82758f02854fbf05"
INITIAL_RECEIPT_RAW_SHA256 = "b30c04908ea31769e3ce6e95b66209f01c3b537f6b1aeab70a680705b90a6569"
INDEX_PATH = "nebDFT2k/nebDFT2k_index.csv"
INDEX_HEADER = b"material_id,edge_id,chemsys,has_specific_TM,em_bvse,em_dft,_split"
# Frozen from source-bound 0205 pilot; verify these against the pinned draft+receipt
# in the integration adapter. They are not inferred by reading held-out data.
TRAIN = {
    "mp-777350_8_5_1_-1_0": (135, "9cd0af56ab56aadc298e4af6784f201d316da5469556b2590ab1202d53a2488d"),
    "mp-1186148_1_2_0_0_1": (143, "3ddd591517f60f037eee5f4fa1999bc63a84264c58b5fe107df5f90c3aa987d1"),
    "mp-765219_4_7_0_0_0": (89, "8d9ce7f8817a26857cd52b9752b270a939d36b79a1a53878a689a8b05a035b8c"),
    "mp-758202_0_1_1_1_0": (111, "924ec08b528a4c71bb74a5e0b0c9ed15cfa711eea7a7664d258735885c202e53"),
}
PERMIT_SCHEMA = "rhombus-0205-four-train-reference-read-permit-v1"
APPROVAL_WORDS = "I explicitly authorize reading the four pinned TRAIN em_dft labels and relaxed XYZ energy profiles only."
OPERATOR_WORDS = "I confirm separate owner consent for the four TRAIN reference labels only."
MEMBER_MAX = 8 * 1024 * 1024
TOTAL_MEMBER_MAX = 64 * 1024 * 1024
INDEX_MAX = 1_000_000
ATOM_MAX = 8192
FRAME_MAX = 7
LINE_MAX = 16384
FLOAT_RE = re.compile(rb"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?)\Z")
SYMBOL_RE = re.compile(rb"[A-Z][a-z]?\Z")
ENERGY_RE = re.compile(rb'(?:^|\s)energy=(?:"([^"]+)"|(\S+))(?=\s|$)')
CELL_RE = re.compile(rb'(?<![A-Za-z0-9_])Lattice="([^"]+)"')
PBC_RE = re.compile(rb'(?<![A-Za-z0-9_])pbc="([^"]+)"')
PROPS_RE = re.compile(rb'(?<![A-Za-z0-9_])Properties=([^\s"]+)')


class RestrictedReferenceError(ValueError):
    """Reject unknown input or unsafe authorization before leaking label data."""


def _check_permit(permit: object) -> None:
    """Run first, before even stat/open: Boolean flags alone are insufficient."""
    needed = {"schema_version", "approved", "owner_authorization_statement", "archive_sha256",
              "edge_ids", "allowed_members", "allowed_fields", "energy_unit_assumption",
              "energy_reference_assumption", "acknowledge_no_signature",
              "pinned_draft_file_sha256", "initial_receipt_file_sha256"}
    if type(permit) is not dict or set(permit) != needed:
        raise RestrictedReferenceError("EXACT_PERMISSION_FIELDS_REQUIRED")
    if (permit["schema_version"] != PERMIT_SCHEMA or permit["approved"] is not True
            or permit["owner_authorization_statement"] != APPROVAL_WORDS
            or permit["archive_sha256"] != ARCHIVE_SHA256
            or type(permit["edge_ids"]) is not list
            or permit["edge_ids"] != sorted(TRAIN)
            or permit["allowed_members"] != ["index:four-train-em_dft", "four-train-init.xyz", "four-train-relaxed.xyz"]
            or permit["allowed_fields"] != ["em_dft", "energy", "species", "pos", "Lattice", "pbc"]
            or permit["energy_unit_assumption"] != "eV"
            or permit["energy_reference_assumption"] != "total-energy-per-same-supercell"
            or permit["acknowledge_no_signature"] is not True
            or permit["pinned_draft_file_sha256"] != PINNED_BUDGET_RAW_SHA256
            or permit["initial_receipt_file_sha256"] != INITIAL_RECEIPT_RAW_SHA256):
        raise RestrictedReferenceError("OWNER_SCOPE_NOT_AUTHORIZED")


def _only_match(line: bytes, pattern: re.Pattern[bytes], what: str) -> bytes:
    found = pattern.findall(line)
    if len(found) != 1:
        raise RestrictedReferenceError(f"{what}_MISSING_OR_DUPLICATE")
    item = found[0]
    if type(item) is tuple:
        item = next((part for part in item if part), b"")
    return item


def _float(b: bytes, what: str) -> float:
    if not FLOAT_RE.fullmatch(b):
        raise RestrictedReferenceError(f"INVALID_{what}")
    try:
        f = float(b)
    except (ValueError, OverflowError) as exc:
        raise RestrictedReferenceError(f"INVALID_{what}") from exc
    if not math.isfinite(f):
        raise RestrictedReferenceError(f"INVALID_{what}")
    return f


def _parse_header(header: bytes) -> tuple[tuple[float, ...], tuple[bytes, ...], bytes]:
    if len(header) > LINE_MAX or b"\x00" in header:
        raise RestrictedReferenceError("UNSAFE_XYZ_HEADER")
    lattice = _only_match(header, CELL_RE, "LATTICE")
    parts = lattice.split()
    if len(parts) != 9:
        raise RestrictedReferenceError("LATTICE_NINE_FLOATS_REQUIRED")
    cell = tuple(_float(p, "CELL") for p in parts)
    a,b,c,d,e,f,g,h,i = cell
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise RestrictedReferenceError("SINGULAR_CELL")
    pbc = tuple(_only_match(header, PBC_RE, "PBC").split())
    if pbc != (b"T", b"T", b"T"):
        raise RestrictedReferenceError("NON_PERIODIC_PATH")
    props = _only_match(header, PROPS_RE, "PROPERTIES")
    if not (props == b"species:S:1:pos:R:3" or props.startswith(b"species:S:1:pos:R:3:")):
        raise RestrictedReferenceError("UNSUPPORTED_PROPERTY_COLUMNS")
    return cell, pbc, props


def _xyz_parse(raw: bytes, *, read_energy: bool, expected_atoms: int) -> dict[str, Any]:
    if type(raw) is not bytes or not 0 < len(raw) <= MEMBER_MAX:
        raise RestrictedReferenceError("MEMBER_BYTES_EXCEED_LIMIT")
    lines = raw.splitlines()
    cursor = 0
    frames = []
    expected_species = None
    expected_cell = None
    while cursor < len(lines):
        if len(frames) >= FRAME_MAX:
            raise RestrictedReferenceError("TOO_MANY_XYZ_FRAMES")
        atom_field = lines[cursor]
        if not atom_field.isdigit() or len(atom_field) > 6:
            raise RestrictedReferenceError("BAD_ATOM_COUNT")
        n = int(atom_field)
        if n != expected_atoms or not 0 < n <= ATOM_MAX or cursor + n + 2 > len(lines):
            raise RestrictedReferenceError("XYZ_TRUNCATED_OR_ATOMS_CHANGED")
        header = lines[cursor + 1]
        cell, _, _ = _parse_header(header)
        # A source may encode cell components with different harmless precision.
        if expected_cell is not None and any(abs(a-b) > 1e-6 for a,b in zip(cell, expected_cell)):
            raise RestrictedReferenceError("LATTICE_CHANGED_ACROSS_FRAMES")
        expected_cell = cell if expected_cell is None else expected_cell
        # Detect energy only in the relaxed reference; *_init labels remain opaque.
        energy = _float(_only_match(header, ENERGY_RE, "ENERGY"), "ENERGY") if read_energy else None
        # A separate free_energy value is opaque and is never substituted for
        # the unique energy above. Unit annotations and aliases remain unknown.
        if read_energy and (re.search(rb"(?:^|\s)Energy=", header)
                            or re.search(rb"(?:^|\s)energy_unit=", header)):
            raise RestrictedReferenceError("AMBIGUOUS_ENERGY_METADATA")
        species = []
        for line in lines[cursor + 2: cursor + 2 + n]:
            if not line or len(line) > LINE_MAX:
                raise RestrictedReferenceError("MALFORMED_ATOM_LINE")
            columns = line.split(None, 4)
            if len(columns) < 4 or not SYMBOL_RE.fullmatch(columns[0]):
                raise RestrictedReferenceError("BAD_ATOM_SPECIES_OR_COORDINATES")
            for c in columns[1:4]:
                _float(c, "COORDINATE")
            species.append(columns[0])
        if expected_species is not None and species != expected_species:
            raise RestrictedReferenceError("SPECIES_ORDER_CHANGED")
        expected_species = species if expected_species is None else expected_species
        frames.append(energy)
        cursor += n + 2
    if len(frames) != 5:
        raise RestrictedReferenceError("FIVE_FRAMES_REQUIRED")
    return {"species": tuple(expected_species), "cell": tuple(expected_cell), "energy": frames,
            "atoms": expected_atoms, "images": len(frames)}


def _read_limited(z: zipfile.ZipFile, name: str, cap: int, tally: list[int]) -> tuple[bytes, str]:
    info_list = [i for i in z.infolist() if i.filename == name]
    if len(info_list) != 1:
        raise RestrictedReferenceError("ZIP_MEMBER_MISSING_OR_DUPLICATE")
    info = info_list[0]
    mode = (info.external_attr >> 16) & 0o170000
    if (info.is_dir() or info.flag_bits & 1 or mode not in (0, stat.S_IFREG)
            or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or not 0 < info.file_size <= cap or not 0 < info.compress_size <= cap
            or info.file_size > info.compress_size * 1000):
        raise RestrictedReferenceError("UNSAFE_ZIP_MEMBER")
    tally[0] += info.file_size
    if tally[0] > TOTAL_MEMBER_MAX:
        raise RestrictedReferenceError("TOTAL_UNCOMPRESSED_BUDGET")
    digest = hashlib.sha256()
    data = bytearray()
    try:
        with z.open(info, "r") as stream:
            while True:
                chunk = stream.read(min(65536, cap + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                digest.update(chunk)
                if len(data) > cap:
                    raise RestrictedReferenceError("DECOMPRESSION_BUDGET_EXCEEDED")
    except (RuntimeError, zipfile.BadZipFile, EOFError, OSError, zlib.error) as exc:
        raise RestrictedReferenceError("ZIP_MEMBER_DECOMPRESSION_OR_CRC_ERROR") from exc
    if len(data) != info.file_size:
        raise RestrictedReferenceError("DECOMPRESSED_MEMBER_SIZE_MISMATCH")
    return bytes(data), digest.hexdigest()


def _index_four_only(raw: bytes, selected: set[str]) -> dict[str, float]:
    """Index bytes contain held-out tokens but ONLY selected TRAIN em_dft is decoded."""
    if not 0 < len(raw) <= INDEX_MAX:
        raise RestrictedReferenceError("INDEX_SIZE_INVALID")
    lines = raw.splitlines()
    if not lines or lines[0].rstrip(b"\r") != INDEX_HEADER:
        raise RestrictedReferenceError("INDEX_HEADER_MISMATCH")
    result: dict[str, float] = {}
    for line in lines[1:]:
        if len(line) > 2048 or b'"' in line or b"\x00" in line:
            raise RestrictedReferenceError("AMBIGUOUS_INDEX_DIALECT")
        tokens = line.rstrip(b"\r").split(b",")
        if len(tokens) != 7:
            raise RestrictedReferenceError("INDEX_FIELD_COUNT_MISMATCH")
        # Decode only edge ID and split, never held-out target columns.
        try:
            edge = tokens[1].decode("ascii")
            split = tokens[6].decode("ascii")
        except UnicodeDecodeError as exc:
            raise RestrictedReferenceError("INVALID_INDEX_IDENTIFIER") from exc
        if edge in selected:
            if split != "train" or edge in result:
                raise RestrictedReferenceError("WRONG_SPLIT_OR_DUPLICATE_TRAIN_EDGE")
            result[edge] = _float(tokens[5], "SELECTED_TRAIN_EM_DFT")
    if set(result) != selected:
        raise RestrictedReferenceError("MISSING_SELECTED_TRAIN_REFERENCE")
    return result


def _inspect_entries(z: zipfile.ZipFile, selection: dict[str, tuple[int, str]]) -> dict[str, Any]:
    """Internal synthetic-testable operation: only explicit selected member names."""
    selected = set(selection)
    # Production ALWAYS uses the hard-pinned pilot. Synthetic tests patch TRAIN
    # only within an in-memory fixture; there is no runtime override parameter.
    if selection != TRAIN or len(selected) != 4:
        raise RestrictedReferenceError("EXACT_FOUR_PINNED_TRAIN_EDGES_REQUIRED")
    tally = [0]
    index_raw, _ = _read_limited(z, INDEX_PATH, INDEX_MAX, tally)
    reference = _index_four_only(index_raw, selected)
    rows = []
    for edge in sorted(selection):
        atoms, expected_init_sha = selection[edge]
        if (type(atoms) is not int or not 0 < atoms <= ATOM_MAX
                or type(expected_init_sha) is not str or not re.fullmatch(r"[a-f0-9]{64}", expected_init_sha)):
            raise RestrictedReferenceError("INVALID_INITIAL_RECEIPT_BINDING")
        init_raw, actual_init_sha = _read_limited(z, f"nebDFT2k/{edge}_init.xyz", MEMBER_MAX, tally)
        if actual_init_sha != expected_init_sha:
            raise RestrictedReferenceError("INITIAL_SOURCE_BINDING_MISMATCH")
        init = _xyz_parse(init_raw, read_energy=False, expected_atoms=atoms)
        relaxed_raw, relaxed_sha = _read_limited(z, f"nebDFT2k/{edge}_relaxed.xyz", MEMBER_MAX, tally)
        relaxed = _xyz_parse(relaxed_raw, read_energy=True, expected_atoms=atoms)
        if init["species"] != relaxed["species"]:
            raise RestrictedReferenceError("INIT_RELAXED_SPECIES_ORDER_MISMATCH")
        if any(abs(a-b) > 1e-6 for a,b in zip(init["cell"],relaxed["cell"])):
            raise RestrictedReferenceError("INIT_RELAXED_CELL_MISMATCH")
        e = relaxed["energy"]
        span = max(e)-min(e)
        forward = max(e)-e[0]
        reverse = max(e)-e[-1]
        rows.append({"edge_id": edge, "group": "TRAIN_ONLY", "images": 5, "atoms": atoms,
                     "raw_init_sha256":actual_init_sha, "raw_relaxed_sha256":relaxed_sha,
                     "relaxed_image_energy_eV_external_unit_assumption": e,
                     "reference_em_dft_eV":reference[edge],
                     "relaxed_span_eV":span, "forward_discrete_eV":forward,
                     "reverse_discrete_eV":reverse, "endpoint_delta_eV":e[-1]-e[0],
                     "min_image_index":e.index(min(e)), "max_image_index":e.index(max(e)),
                     "min_image_indices": [i for i, v in enumerate(e) if v == min(e)],
                     "max_image_indices": [i for i, v in enumerate(e) if v == max(e)],
                     "em_dft_minus_relaxed_span_eV":reference[edge]-span})
    return {"schema_version":"rhombus-0205-four-train-reference-semantics-observation-v1",
            "result":"TRAIN_ONLY_LABEL_SEMANTICS_OBSERVED_NOT_DFT_CONVERGENCE",
            "rows":rows,"validation_test_target_reads":0,"model_evaluations":0,
            "energy_units":"eV (EXTERNAL_ASSUMPTION_NOT_VERIFIED_IN_XYZ)",
            "energy_basis":"total-energy-per-same-supercell (EXTERNAL_ASSUMPTION)",
            "publisher_authenticity":"UNATTESTED","reference_neb_converged":"UNKNOWN",
            "training_overlap":"UNKNOWN","benchmark_status":"BENCHMARK_NOT_FROZEN",
            "scientific_status":"SCIENTIFIC_NO_GO_ABSTAIN","execution_authorized":False}



def _load_attested_local_json(path: Path, expected_sha: str, max_size: int) -> dict:
    """Open no-follow regular file; hash exact existing E2E output bytes."""
    path = Path(path)
    if path.is_symlink():
        raise RestrictedReferenceError("RECEIPT_SYMLINK_REJECTED")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= max_size:
            raise RestrictedReferenceError("UNTRUSTED_RECEIPT_FILE")
        with os.fdopen(fd, "rb", closefd=False) as raw:
            content = raw.read(max_size+1)
        after = os.fstat(fd)
        attrs=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if (attrs(st) != attrs(after) or len(content) != st.st_size
                or hashlib.sha256(content).hexdigest() != expected_sha):
            raise RestrictedReferenceError("RECEIPT_BYTES_NOT_FROZEN")
        def unique(pairs):
            out={}
            for k,v in pairs:
                if k in out:
                    raise RestrictedReferenceError("DUPLICATE_JSON_KEY")
                out[k]=v
            return out
        def reject_constant(token):
            raise RestrictedReferenceError("NONFINITE_JSON_NUMBER")
        obj=json.loads(content.decode("utf-8"),object_pairs_hook=unique,parse_constant=reject_constant)
        if type(obj) is not dict:
            raise RestrictedReferenceError("NON_OBJECT_RECEIPT")
        return obj
    finally:
        os.close(fd)


def _check_pinned_provenance(draft: dict, receipt: dict) -> None:
    if (draft.get("source_sha256") != ARCHIVE_SHA256
            or draft.get("execution_authorized") is not False
            or draft.get("benchmark_status") != "BENCHMARK_NOT_FROZEN"):
        raise RestrictedReferenceError("UNTRUSTED_PINNED_DRAFT")
    edges=draft.get("edges")
    if type(edges) is not list or len(edges)!=4:
        raise RestrictedReferenceError("UNTRUSTED_DRAFT_EDGE_SET")
    found={}
    for e in edges:
        if type(e) is not dict or set(e)!={"edge_id","group_id","initial_images_sha256"}:
            raise RestrictedReferenceError("DRAFT_EDGE_SCHEMA_MISMATCH")
        edge=e["edge_id"]
        if edge in found or edge not in TRAIN or e["initial_images_sha256"] != TRAIN[edge][1]:
            raise RestrictedReferenceError("DRAFT_EDGE_IDENTITY_MISMATCH")
        found[edge]=e["group_id"]
    if set(found)!=set(TRAIN) or len(set(found.values()))!=4:
        raise RestrictedReferenceError("DRAFT_TRAIN_SET_MISMATCH")
    canonical=hashlib.sha256(json.dumps(draft,sort_keys=True,separators=(",", ":"),
                            allow_nan=False,ensure_ascii=True).encode("ascii")).hexdigest()
    if (receipt.get("pinned_draft_sha256")!=canonical
            or receipt.get("archive_owner_sha256")!=ARCHIVE_SHA256
            or receipt.get("execution_authorized") is not False
            or receipt.get("benchmark_status")!="BENCHMARK_NOT_FROZEN"):
        raise RestrictedReferenceError("INITIAL_RECEIPT_CONTEXT_MISMATCH")
    identities=receipt.get("identities")
    if type(identities) is not list or len(identities)!=4:
        raise RestrictedReferenceError("INITIAL_RECEIPT_IDENTITIES_MISSING")
    seen=set()
    for i in identities:
        if type(i) is not dict or set(i)!={"edge_id","group_id","zip_member", "raw_uncompressed_bytes", "raw_uncompressed_sha256"}:
            raise RestrictedReferenceError("INITIAL_RECEIPT_SCHEMA_MISMATCH")
        edge=i["edge_id"]
        if (edge in seen or edge not in TRAIN or i["group_id"]!=found.get(edge)
                or i["zip_member"]!=f"nebDFT2k/{edge}_init.xyz"
                or i["raw_uncompressed_sha256"]!=TRAIN[edge][1]
                or type(i["raw_uncompressed_bytes"]) is not int
                or not 0<i["raw_uncompressed_bytes"]<=MEMBER_MAX):
            raise RestrictedReferenceError("INITIAL_RECEIPT_IDENTITY_MISMATCH")
        seen.add(edge)
    if seen!=set(TRAIN):
        raise RestrictedReferenceError("INITIAL_RECEIPT_INCOMPLETE")


def read_authorized_train_reference(*, archive: Path, permit: dict,
                                    pinned_draft: Path, initial_receipt: Path) -> dict[str, Any]:
    """Allow only the original owner archive and explicitly scoped authorization.

    IMPORTANT: Callers must FIRST separately verify receipt/draft bindings and
    preserve the owner's approval message. This public function enforces the
    immutable expected selection and byte identities but does not authenticate
    a permit's author. It cannot prove provenance or physics.
    """
    _check_permit(permit)  # BEFORE any path access, intentionally.
    # The console attestation is an operational control, not authentication.
    # Owner consent must already have been separately recorded and reviewed.
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RestrictedReferenceError("REAL_REFERENCE_ENTRYPOINT_DISABLED_PENDING_OWNER_APPROVAL")
    print("Confirm separately recorded owner consent for these four TRAIN references:")
    for edge in sorted(TRAIN):
        print(edge)
    print("Only selected em_dft and relaxed XYZ energies; no VAL/TEST or model compute.")
    print("ZIP SHA256:", ARCHIVE_SHA256)
    if input("Type the exact owner-consent confirmation: ") != OPERATOR_WORDS:
        raise RestrictedReferenceError("AWAITING_EXPLICIT_OWNER_TRAIN_REFERENCE_READ_APPROVAL")
    draft = _load_attested_local_json(pinned_draft, PINNED_BUDGET_RAW_SHA256, 1_000_000)
    receipt = _load_attested_local_json(initial_receipt, INITIAL_RECEIPT_RAW_SHA256, 1_000_000)
    _check_pinned_provenance(draft, receipt)
    path = Path(archive)
    if path.is_symlink():
        raise RestrictedReferenceError("ARCHIVE_SYMLINK_REJECTED")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size != ARCHIVE_SIZE:
            raise RestrictedReferenceError("WRONG_OWNER_ARCHIVE_SIZE")
        with os.fdopen(fd, "rb", closefd=False) as raw:
            h = hashlib.sha256()
            for chunk in iter(lambda: raw.read(1024 * 1024), b""):
                h.update(chunk)
            middle = os.fstat(fd)
            attrs = lambda s: (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
            if h.hexdigest() != ARCHIVE_SHA256 or attrs(before) != attrs(middle):
                raise RestrictedReferenceError("OWNER_ARCHIVE_HASH_OR_RACE_MISMATCH")
            raw.seek(0)
            try:
                with zipfile.ZipFile(raw, "r") as z:
                    result = _inspect_entries(z, TRAIN)
            except (zipfile.BadZipFile, EOFError, OSError) as exc:
                raise RestrictedReferenceError("INVALID_ZIP_OR_CRC") from exc
            after = os.fstat(fd)
            if attrs(middle) != attrs(after):
                raise RestrictedReferenceError("SOURCE_MUTATED_DURING_READ")
            result["pinned_draft_file_sha256"] = PINNED_BUDGET_RAW_SHA256
            result["initial_receipt_file_sha256"] = INITIAL_RECEIPT_RAW_SHA256
            result["source_archive_sha256"] = ARCHIVE_SHA256
            result["approval_claim"] = "SCOPED_OWNER_TEXT_ASSERTION_NOT_CRYPTOGRAPHIC_SIGNATURE"
            return result
    finally:
        os.close(fd)
