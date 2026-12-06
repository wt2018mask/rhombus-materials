"""Geometry-only diagnostics; no ZIP, reference-label or model access.

Cutoffs 2.0/2.5/3.0 Å are predeclared *sensitivity probes*, not universal
bonds or anomaly criteria. Migration identification is intentionally strict.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from ase.data import atomic_numbers
from ase.geometry import find_mic

CUTOFFS_A = (2.0, 2.5, 3.0)
MOVEMENT_TOLERANCE_A = 1e-4
TM_ATOMIC_NUMBERS = frozenset([*range(21, 31), *range(39, 49), *range(72, 81)])


def _frame(frame):
    if type(frame) is not dict or set(frame) != {'species', 'positions', 'cell'}:
        raise ValueError('EXACT_GEOMETRY_FIELDS_REQUIRED')
    species=frame['species']
    if type(species) is not list or not 2 <= len(species) <= 512:
        raise ValueError('INVALID_SPECIES_COUNT')
    if any(type(s) is not str or s not in atomic_numbers or atomic_numbers[s] == 0 for s in species):
        raise ValueError('UNKNOWN_ELEMENT')
    xyz=np.asarray(frame['positions'],dtype=float)
    cell=np.asarray(frame['cell'],dtype=float)
    if xyz.shape != (len(species),3) or cell.size != 9:
        raise ValueError('GEOMETRY_SHAPE_INVALID')
    cell=cell.reshape(3,3)
    if not np.isfinite(xyz).all() or not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-10:
        raise ValueError('NONFINITE_OR_SINGULAR_GEOMETRY')
    return species,xyz,cell


def analyze_geometry(frames, expected_counts):
    if type(frames) is not list or len(frames) != 5:
        raise ValueError('FIVE_IMAGES_REQUIRED')
    parsed=[_frame(f) for f in frames]
    s0,x0,c0=parsed[0]
    if dict(Counter(s0)) != expected_counts:
        raise ValueError('SOURCE_COMPOSITION_MISMATCH')
    if 'Li' not in s0:
        raise ValueError('LITHIUM_MISSING')
    if any(s!=s0 or not np.allclose(c,c0,atol=1e-6,rtol=0) for s,_,c in parsed):
        raise ValueError('ATOM_ORDER_OR_CELL_CHANGED')
    li=[i for i,s in enumerate(s0) if s=='Li']
    host=[i for i,s in enumerate(s0) if s!='Li']
    if not host:
        raise ValueError('HOST_MISSING')
    vectors=parsed[-1][1][li]-x0[li]
    _,movement=find_mic(vectors,c0,pbc=True)
    moving=[i for i,d in zip(li,movement) if d > MOVEMENT_TOLERANCE_A]
    # Endpoint motion alone does not authenticate which Li carries the hop.
    # Preserve the candidate as a descriptive observation; do not infer identity.
    candidate=moving[0] if len(moving)==1 else None
    migrant=None
    images=[]
    for index,(species,xyz,cell) in enumerate(parsed):
        n=len(species)
        vec=(xyz[:,None,:]-xyz[None,:,:]).reshape(-1,3)
        _,dist=find_mic(vec,cell,pbc=True)
        dist=dist.reshape(n,n)
        np.fill_diagonal(dist,np.inf)
        li_nearest=[float(np.min(dist[i,host])) for i in li]
        tm_o={}
        for sym in sorted(set(species)):
            if atomic_numbers[sym] not in TM_ATOMIC_NUMBERS:
                continue
            m=[i for i,s in enumerate(species) if s==sym]
            oxygen=[i for i,s in enumerate(species) if s=='O']
            if not oxygen:
                tm_o[sym]={'status':'NO_OXYGEN','nearest_A':[],'coordination_counts':{}}
                continue
            nearest=[float(np.min(dist[i,oxygen])) for i in m]
            counts={str(cut):[int(np.count_nonzero(dist[i,oxygen] <= cut)) for i in m] for cut in CUTOFFS_A}
            tm_o[sym]={'status':'MEASURED','nearest_A':nearest,'coordination_counts':counts}
        env=None
        if migrant is not None:
            env={'li_atom_index':migrant,'nearest_host_A':float(np.min(dist[migrant,host])),
                 'coordination_counts':{str(c):int(np.count_nonzero(dist[migrant,host]<=c)) for c in CUTOFFS_A}}
        images.append({'image_index':index,'minimum_pair_A':float(np.min(dist)),
                       'li_host_nearest_A':li_nearest,'tm_oxygen':tm_o,'migrating_li_environment':env})
    return {'status':'MEASURED_NO_ANOMALY_CLAIM', 'images':images,
            'migration_identity':'ABSTAIN', 'endpoint_motion_candidate_index':candidate,
            'migration_definition':'endpoint motion is insufficient to establish hop identity',
            'coordinate_tolerance_A':MOVEMENT_TOLERANCE_A,'coordination_cutoffs_A':list(CUTOFFS_A),
            'cutoff_qualification':'SENSITIVITY_ONLY_NOT_VALIDATED_BOND_RULE',
            'composition':dict(Counter(s0))}
