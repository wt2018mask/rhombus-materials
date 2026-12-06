"""Frozen structure-comparison executors for Rhombus Phase 3."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from hashlib import sha256
import importlib.util
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import stat
from types import ModuleType

from ase import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

CANDIDATE_FINGERPRINT_PROTOCOL_ID = (
    "rhombus-reduced-composition-candidate-fingerprint-v2"
)
STRICT_STRUCTURE_EQUIVALENCE_PROTOCOL_ID = "pymatgen-structure-equivalence-v1"
NEAR_DUPLICATE_PROTOCOL_ID = "pymatgen-structure-near-duplicate-v1"
PROTOTYPE_GROUP_PROTOCOL_ID = "matbench-protostructure-label-v1"

MOYOPY_VERSION = "0.3.4"
MATBENCH_DISCOVERY_PROTOCOL_COMMIT = "26d3a19073df8cb303c7e4849a0d65e74746d9eb"
MATBENCH_PROTOCOL_SOURCE_ENV = "RHOMBUS_MATBENCH_PROTOCOL_SOURCE_DIR"
MAX_PROTOTYPE_BLOB_BYTES = 16 * 1024 * 1024
MATBENCH_DISCOVERY_BLOBS = {
    "prototype.py": "27f3279a2917fc56a181d85799e11c5634e94aa0",
    "wyckoff-position-multiplicities.yaml.gz": "4f10a2fd8f000bf0f290943e5f2616eadeae02e6",
    "wyckoff-position-relabelings.yaml.gz": "fac2650b9e29db1c3da6db9c16664ad8acf7687b",
}


def as_pymatgen_structure(structure: Structure | Atoms) -> Structure:
    if isinstance(structure, Structure):
        return structure
    if isinstance(structure, Atoms):
        converted = AseAtomsAdaptor.get_structure(structure)
        if not isinstance(converted, Structure):
            raise TypeError(f"Expected periodic Structure, got {type(converted)}")
        return converted
    raise TypeError(f"Expected pymatgen Structure or ASE Atoms, got {type(structure)}")


def _composition_key(structure: Structure) -> str:
    return structure.composition.element_composition.reduced_formula


def structure_candidate_fingerprint_sha256(structure: Structure | Atoms) -> str:
    """Return a safe coarse candidate bucket, never an exact-match verdict.

    Tolerance-based StructureMatcher equivalence cannot be represented by a
    collision-free canonical hash. This fingerprint intentionally contains only
    invariants that both strict AND near duplicate comparisons share: reduced
    elemental composition only. A near comparator with primitive_cell=True may
    match distinct unit/supercell site counts, so site count is NOT a safe
    prefilter. Final exact/near decisions must use the frozen comparator
    executors. Historical v1 site-count buckets remain versioned and MUST NOT be
    reinterpreted as v2 evidence.
    """
    pmg = as_pymatgen_structure(structure)
    payload = {
        "protocol_id": CANDIDATE_FINGERPRINT_PROTOCOL_ID,
        "composition_key": _composition_key(pmg),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def strict_structure_matcher() -> StructureMatcher:
    return StructureMatcher(
        ltol=1e-5,
        stol=1e-5,
        angle_tol=0.001,
        primitive_cell=True,
        scale=False,
        attempt_supercell=False,
    )


def near_duplicate_matcher() -> StructureMatcher:
    return StructureMatcher(
        ltol=0.2,
        stol=0.3,
        angle_tol=5.0,
        primitive_cell=True,
        scale=True,
        attempt_supercell=False,
    )


def strict_structure_equivalent(
    first: Structure | Atoms,
    second: Structure | Atoms,
) -> bool:
    left = as_pymatgen_structure(first)
    right = as_pymatgen_structure(second)
    if _composition_key(left) != _composition_key(right):
        return False
    if len(left) != len(right):
        return False
    return bool(strict_structure_matcher().fit(left, right))


def near_duplicate_structure(
    first: Structure | Atoms,
    second: Structure | Atoms,
) -> bool:
    left = as_pymatgen_structure(first)
    right = as_pymatgen_structure(second)
    if _composition_key(left) != _composition_key(right):
        return False
    return bool(near_duplicate_matcher().fit(left, right))


def _git_blob_sha1_bytes(payload: bytes) -> str:
    header = b"blob " + str(len(payload)).encode("ascii") + b"\0"
    return hashlib.sha1(header + payload).hexdigest()  # noqa: S324 - Git identity


def _read_regular_blob_nofollow(path: Path) -> bytes:
    if path.is_symlink():
        raise ValueError(f"symlink protocol file denied: {path}")
    st_before = os.stat(path, follow_symlinks=False)
    if stat.S_ISLNK(st_before.st_mode) or not stat.S_ISREG(st_before.st_mode):
        raise ValueError(f"non-regular protocol file denied: {path}")
    if st_before.st_size > MAX_PROTOTYPE_BLOB_BYTES:
        raise ValueError(f"oversized protocol file denied: {path}")

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(path, open_flags)
    with os.fdopen(fd, "rb") as stream:
        st_open = os.fstat(stream.fileno())
        if not stat.S_ISREG(st_open.st_mode) or (
            st_before.st_ino and st_open.st_ino and st_before.st_ino != st_open.st_ino
        ):
            raise ValueError(f"swapped or non-regular protocol file denied: {path}")
        raw = stream.read(MAX_PROTOTYPE_BLOB_BYTES + 1)
    if len(raw) > MAX_PROTOTYPE_BLOB_BYTES:
        raise ValueError(f"oversized protocol file denied: {path}")
    return raw


def _git_blob_sha1(path: Path) -> str:
    return _git_blob_sha1_bytes(_read_regular_blob_nofollow(path))


def _require_frozen_prototype_versions() -> None:
    try:
        observed = version("moyopy")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "Prototype-group execution requires moyopy==0.3.4 and the pinned "
            "Matbench Discovery source checkout."
        ) from exc
    if observed != MOYOPY_VERSION:
        raise RuntimeError(
            f"moyopy version drift: expected={MOYOPY_VERSION} observed={observed}"
        )


def _read_and_verify_frozen_prototype_blobs(
    module_dir: Path,
) -> tuple[dict[str, bytes], list[str]]:
    errors: list[str] = []
    blobs: dict[str, bytes] = {}
    if module_dir.is_symlink() or not module_dir.is_dir():
        return {}, [f"invalid or symlink directory {module_dir}"]
    for name, expected_sha in MATBENCH_DISCOVERY_BLOBS.items():
        path = module_dir / name
        if path.is_symlink():
            errors.append(f"symlink {path}")
            continue
        if not path.is_file():
            errors.append(f"missing {path}")
            continue
        try:
            payload = _read_regular_blob_nofollow(path)
        except (OSError, ValueError) as exc:
            errors.append(f"unreadable {name}: {exc}")
            continue
        observed_sha = _git_blob_sha1_bytes(payload)
        if observed_sha != expected_sha:
            errors.append(
                f"blob drift file={name} expected={expected_sha} observed={observed_sha}"
            )
            continue
        blobs[name] = payload
    return blobs, errors


def _verify_frozen_prototype_dir(module_dir: Path) -> list[str]:
    _, errors = _read_and_verify_frozen_prototype_blobs(module_dir)
    return errors


def _resolve_frozen_prototype_dir() -> Path:
    explicit = os.environ.get(MATBENCH_PROTOCOL_SOURCE_ENV)
    if explicit:
        raw_dir = Path(explicit).expanduser()
        if raw_dir.is_symlink():
            raise RuntimeError(
                "invalid frozen Matbench source checkout from "
                f"{MATBENCH_PROTOCOL_SOURCE_ENV}: symlink directory denied"
            )
        if not raw_dir.is_dir():
            raise RuntimeError(
                "invalid frozen Matbench source checkout from "
                f"{MATBENCH_PROTOCOL_SOURCE_ENV}: missing directory {raw_dir}"
            )
        module_dir = raw_dir.resolve()
        errors = _verify_frozen_prototype_dir(module_dir)
        if errors:
            raise RuntimeError(
                "invalid frozen Matbench source checkout from "
                f"{MATBENCH_PROTOCOL_SOURCE_ENV}: " + "; ".join(errors)
            )
        return module_dir
    raise RuntimeError(
        "prototype-group execution requires the exact Matbench Discovery source "
        f"checkout at commit {MATBENCH_DISCOVERY_PROTOCOL_COMMIT}; set "
        f"{MATBENCH_PROTOCOL_SOURCE_ENV} to its matbench_discovery/structure "
        "directory. The files are then verified by frozen Git blob SHA."
    )


@lru_cache(maxsize=1)
def _load_frozen_prototype_module() -> ModuleType:
    _require_frozen_prototype_versions()
    module_dir = _resolve_frozen_prototype_dir()
    blobs, errors = _read_and_verify_frozen_prototype_blobs(module_dir)
    if errors or "prototype.py" not in blobs:
        raise RuntimeError(
            "invalid frozen Matbench source checkout: " + "; ".join(errors)
        )
    module_path = module_dir / "prototype.py"
    spec = importlib.util.spec_from_file_location(
        "_rhombus_frozen_matbench_prototype",
        module_path,
    )
    if spec is None:
        raise RuntimeError("unable to create frozen Matbench prototype module spec")
    module = importlib.util.module_from_spec(spec)
    source_text = blobs["prototype.py"].decode("utf-8", errors="strict")
    code_obj = compile(source_text, str(module_path), "exec")
    exec(code_obj, module.__dict__)  # noqa: S102 - Git-blob-SHA1 verified source bytes
    return module


def matbench_prototype_group(structure: Structure | Atoms) -> str:
    """Execute the frozen Matbench Discovery prototype-label protocol."""
    module = _load_frozen_prototype_module()
    label = module.get_protostructure_label(
        as_pymatgen_structure(structure),
        symprec=0.1,
        raise_errors=True,
    )
    if not label:
        raise ValueError("prototype-group executor returned an empty label")
    return str(label)
