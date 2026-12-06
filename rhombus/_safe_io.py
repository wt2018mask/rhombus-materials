"""Fail-closed regular-file O_NOFOLLOW/reparse readers and depth-bounded strict JSON."""
from __future__ import annotations
import json, os, stat
from pathlib import Path
from typing import Any, Iterator, Mapping

MAX_JSON_DEPTH = 64
_REP_SYM = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_REP_MNT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)

def _is_reparse(st: os.stat_result) -> bool:
    return bool(stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in (_REP_SYM, _REP_MNT))

def verify_no_symlink_or_junction(p: Path, *, label: str) -> None:
    if p.is_symlink(): raise ValueError(f"symlink {label} denied")
    par = p.parent
    if par and par != p:
        if par.is_symlink(): raise ValueError(f"symlink parent directory for {label} denied")
        try: pst = os.stat(par, follow_symlinks=False)
        except FileNotFoundError: pst = None
        if pst is not None and _is_reparse(pst): raise ValueError(f"reparse parent directory for {label} denied")

def check_json_depth(value: Any, *, max_depth: int = MAX_JSON_DEPTH, context: str = "JSON") -> None:
    stk: list[tuple[Any, int]] = [(value, 0)]
    while stk:
        cur, d = stk.pop()
        if isinstance(cur, Mapping):
            if d + 1 > max_depth: raise ValueError(f"invalid {context}: nesting depth exceeds {max_depth}")
            stk.extend((v, d + 1) for v in cur.values() if isinstance(v, (Mapping, list, tuple)))
        elif isinstance(cur, (list, tuple)):
            if d + 1 > max_depth: raise ValueError(f"invalid {context}: nesting depth exceeds {max_depth}")
            stk.extend((v, d + 1) for v in cur if isinstance(v, (Mapping, list, tuple)))

def loads_strict_json(raw: bytes | str, *, context: str = "JSON", max_depth: int = MAX_JSON_DEPTH) -> Any:
    def _u(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in pairs:
            if k in d: raise ValueError(f"duplicate JSON key: {k}")
            d[k] = v
        return d
    def _c(tok: str) -> Any:
        raise ValueError(f"non-finite JSON constant denied: {tok}")
    try:
        s = raw.decode("utf-8", "strict") if isinstance(raw, bytes) else raw
        parsed = json.loads(s, object_pairs_hook=_u, parse_constant=_c)
    except RecursionError as exc:
        raise ValueError(f"invalid {context}: nesting depth limit exceeded") from exc
    except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid {context}: {exc}") from exc
    check_json_depth(parsed, max_depth=max_depth, context=context)
    return parsed

def _open_reg(p: Path, mb: int, lbl: str, m_exc: type[Exception], m_msg: str):
    verify_no_symlink_or_junction(p, label=lbl)
    try: s0 = os.stat(p, follow_symlinks=False)
    except FileNotFoundError as exc: raise m_exc(m_msg or f"{lbl} not present") from exc
    if _is_reparse(s0): raise ValueError(f"symlink or junction {lbl} denied")
    if not stat.S_ISREG(s0.st_mode): raise ValueError(f"non-regular {lbl} denied")
    if s0.st_size > mb: raise ValueError(f"{lbl} exceeds size budget")
    try: fd = os.open(p, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError as exc: raise m_exc(m_msg or f"{lbl} not present") from exc
    except OSError as exc: raise ValueError(f"{lbl} cannot be safely opened") from exc
    f = os.fdopen(fd, "rb")
    try:
        s1 = os.fstat(f.fileno())
        if not stat.S_ISREG(s1.st_mode) or (s0.st_ino and s1.st_ino and s0.st_ino != s1.st_ino) or (s0.st_dev and s1.st_dev and s0.st_dev != s1.st_dev):
            raise ValueError(f"non-regular or swapped {lbl} denied")
        if s1.st_size > mb: raise ValueError(f"{lbl} exceeds size budget")
    except Exception:
        f.close(); raise
    return f

def read_regular_nofollow(p: Path, *, max_bytes: int, label: str, missing_exc: type[Exception] = FileNotFoundError, missing_msg: str = "") -> bytes:
    with _open_reg(p, max_bytes, label, missing_exc, missing_msg) as f: b = f.read(max_bytes + 1)
    if len(b) > max_bytes: raise ValueError(f"{label} exceeds size budget")
    return b

def iter_regular_lines_nofollow(p: Path, *, max_source_bytes: int, max_line_bytes: int, label: str, missing_exc: type[Exception] = FileNotFoundError, missing_msg: str = "") -> Iterator[tuple[int, bytes]]:
    with _open_reg(p, max_source_bytes, label, missing_exc, missing_msg) as f:
        tot = ln = 0
        while raw := f.readline(max_line_bytes + 1):
            ln += 1
            if len(raw) > max_line_bytes: raise ValueError(f"{label} record exceeds size budget at line {ln}")
            tot += len(raw)
            if tot > max_source_bytes: raise ValueError(f"{label} exceeds size budget")
            yield ln, raw

def preflight_jsonl_snapshot(p: Path, *, max_source_bytes: int, max_line_bytes: int, label: str = "evidence snapshot") -> None:
    for ln, raw in iter_regular_lines_nofollow(p, max_source_bytes=max_source_bytes, max_line_bytes=max_line_bytes, label=label, missing_msg="trusted EvidenceRecord snapshot not present"):
        loads_strict_json(raw, context=f"evidence JSONL at line {ln}")
