"""Pinned geometry source I/O, without embedded TRAIN energy labels."""
import hashlib
import json
import os
import stat
import zipfile
from pathlib import Path
from rhombus.benchmark.tier_a_geometry_parser import PilotError, _geometry_only, MAX_MEMBER_BYTES
ARCHIVE_SHA='b7a99d89337902e9e1da319f57547170fdb132bf15bf6ffef03a0140e2207d7f'
ARCHIVE_BYTES=68583182
TRAIN={'mp-1186148_1_2_0_0_1': (143, 'b3d094506e93951b4aad0f7e834279ba2ebf6f2907a351765f6e1eca1ef5afea', None), 'mp-758202_0_1_1_1_0': (111, '27929b8388f11e9fd9b4394de0e088d81487ad03e05f5cc37e4d769930f11cfb', None), 'mp-765219_4_7_0_0_0': (89, '0d93bb1234d158d7aefaec4ec616c8686f9173202eccde72e710e6d9786c3486', None), 'mp-777350_8_5_1_-1_0': (135, '839e4f1482f5a20bb0bb699bb60a618fb2d2936d6331c182477f4d6abc95437c', None)}

def _digest(file: Path, expected_len: int|None=None, limit: int=150_000_000) -> str:
    if file.is_symlink():
        raise PilotError('SYMLINK_INPUT_FORBIDDEN')
    fd = os.open(file, os.O_RDONLY | getattr(os,'O_NOFOLLOW',0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit or before.st_size <= 0:
            raise PilotError('BAD_INPUT_SIZE')
        if expected_len is not None and before.st_size != expected_len:
            raise PilotError('INPUT_SIZE_MISMATCH')
        h = hashlib.sha256()
        with os.fdopen(fd,'rb',closefd=False) as handle:
            while True:
                buf = handle.read(1024*1024)
                if not buf: break
                h.update(buf)
        after = os.fstat(fd)
        fields=lambda s: (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if fields(before) != fields(after):
            raise PilotError('INPUT_CHANGED_DURING_HASH')
        return h.hexdigest()
    finally:
        os.close(fd)

def _json_pinned(path: Path, expected_sha: str) -> dict:
    if path.is_symlink():
        raise PilotError('SYMLINK_PINNED_JSON')
    fd = os.open(path, os.O_RDONLY | getattr(os,'O_NOFOLLOW',0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= 2_000_000:
            raise PilotError('INVALID_PINNED_JSON_SIZE')
        with os.fdopen(fd,'rb',closefd=False) as stream:
            raw = stream.read(2_000_001)
        after = os.fstat(fd)
        attrs=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if (len(raw)!=before.st_size or attrs(before)!=attrs(after)
                or hashlib.sha256(raw).hexdigest()!=expected_sha):
            raise PilotError('PINNED_JSON_SHA_OR_RACE_MISMATCH')
        def unique(pairs):
            obj={}
            for key, value in pairs:
                if key in obj: raise PilotError('DUPLICATE_JSON_KEY')
                obj[key]=value
            return obj
        def reject(x): raise PilotError('NONFINITE_JSON')
        obj = json.loads(raw.decode('utf-8'),object_pairs_hook=unique,parse_constant=reject)
        if type(obj) is not dict: raise PilotError('JSON_OBJECT_REQUIRED')
        return obj
    finally:
        os.close(fd)

def _safe_zip_member(z: zipfile.ZipFile, name: str, expected_sha: str) -> bytes:
    members=[info for info in z.infolist() if info.filename==name]
    if len(members)!=1: raise PilotError('ZIP_MEMBER_MISSING_OR_DUPLICATE')
    info=members[0]
    mode=(info.external_attr >> 16) & 0o170000
    if (info.is_dir() or info.flag_bits & 1 or mode not in (0,stat.S_IFREG)
            or info.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)
            or not 0 < info.file_size <=MAX_MEMBER_BYTES
            or not 0 < info.compress_size <=MAX_MEMBER_BYTES
            or info.file_size > info.compress_size * 1000):
        raise PilotError('UNSAFE_ZIP_MEMBER')
    with z.open(info) as stream:
        data=stream.read(MAX_MEMBER_BYTES+1)
    if len(data)!=info.file_size or hashlib.sha256(data).hexdigest()!=expected_sha:
        raise PilotError('RELAXED_SOURCE_SHA_OR_SIZE_MISMATCH')
    return data
