"""MATPES byte identity and bounded synthetic planning; no model loading."""
import hashlib
import os
import stat
from pathlib import Path

ASSET_ID=240632446
FILENAME='MACE-matpes-pbe-omat-ft.model'
SIZE=79_471_284
SOURCE='https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/'+FILENAME
LICENSE='Academic Software Licence (ASL); model weights, not MACE source code'
PUBLISHER_SHA256=None
PATHS=('mp-1186148_1_2_0_0_1','mp-758202_0_1_1_1_0','mp-765219_4_7_0_0_0','mp-777350_8_5_1_-1_0')
PLAN=tuple((edge, i) for edge in PATHS for i in range(5))
AUTHORIZATION_SCOPES=('CHECKPOINT_ACQUISITION','DESERIALIZATION_AND_ONE_IMAGE_PROBE','TWENTY_IMAGE_INFERENCE')
PROBE={'edge_id':PATHS[0],'image_index':0,'cpu_only':True,'max_evaluations':1,
       'wall_seconds':900,'per_worker_rlimit_as_bytes':4*1024**3,
       'memory_semantics':'RLIMIT_AS; not aggregate RSS or cgroup memory',
       'status':'NOT_AUTHORIZED_AND_NOT_EXECUTABLE'}


def verify_checkpoint(path, *, expected_sha256, claimed_source, asset_id):
    """Hash a stable file descriptor; source is a claim, not publisher attestation."""
    path=Path(path)
    if path.name!=FILENAME or any(p.is_symlink() for p in (path,*path.parents)):
        raise ValueError('SYMLINK_OR_NAME_REJECTED')
    if claimed_source!=SOURCE or asset_id!=ASSET_ID:
        raise ValueError('SOURCE_CLAIM_MISMATCH')
    if type(expected_sha256) is not str or len(expected_sha256)!=64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('LOCAL_SHA256_REQUIRED')
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0))
    try:
        before=os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size!=SIZE:
            raise ValueError('FILE_TYPE_OR_SIZE_MISMATCH')
        h=hashlib.sha256()
        while True:
            chunk=os.read(fd,1024*1024)
            if not chunk:break
            h.update(chunk)
        after=os.fstat(fd)
        attrs=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if attrs(before)!=attrs(after) or h.hexdigest()!=expected_sha256:
            raise ValueError('FILE_CHANGED_OR_SHA_MISMATCH')
        return {'asset_id':ASSET_ID,'filename':FILENAME,'size_bytes':SIZE,'local_sha256':h.hexdigest(),
                'source_url_owner_claim':SOURCE,'publisher_sha256':None,
                'publisher_byte_authentication':'UNAVAILABLE'}
    finally:
        os.close(fd)


def synthetic_plan_evaluation(evaluate):
    """Test the fixed schedule with a synthetic callback; never load a model."""
    if len(PLAN)!=20 or len(set(PLAN))!=20: raise ValueError('INVALID_PLAN')
    return [evaluate(edge,index) for edge,index in PLAN]
