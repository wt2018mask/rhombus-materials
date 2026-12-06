"""Non-executing COD Li2S symmetry and vacancy-hop geometry preflight."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
import ase
from ase.io import read
from ase.build import make_supercell
from ase.geometry import find_mic, minkowski_reduce
import spglib

CIF_SHA='ff1d7eeb11f6d91c3adb7af92c8b6cfc938f9c9f412e26bd4187a021de7470b0'
TRANSFORMS={'conventional_221':('conventional',(2,2,1)),
            'conventional_222':('conventional',(2,2,2)),
            'primitive_222':('primitive',(2,2,2))}

def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def structure(atoms):
    return {'species':atoms.get_chemical_symbols(),'cell_A':atoms.cell.array.tolist(),
            'positions_A':atoms.get_positions().tolist(),'pbc':atoms.pbc.tolist()}

def reconstruct(path):
    p=Path(path)
    if p.is_symlink() or sha256(p.read_bytes()).hexdigest()!=CIF_SHA:raise ValueError('CIF_IDENTITY_MISMATCH')
    conv=read(p,primitive_cell=False); prim=read(p,primitive_cell=True,subtrans_included=False)
    if Counter(conv.get_chemical_symbols())!={'Li':8,'S':4} or Counter(prim.get_chemical_symbols())!={'Li':2,'S':1}:
        raise ValueError('SYMMETRY_EXPANSION_COMPOSITION_MISMATCH')
    for a in (conv,prim):
        distances=a.get_all_distances(mic=True)+np.eye(len(a))*1e9
        if float(distances.min())<1e-6:raise ValueError('PERIODIC_DUPLICATE_SITE')
    cell=(conv.cell.array,conv.get_scaled_positions(),conv.get_atomic_numbers())
    ds=spglib.get_symmetry_dataset(cell,symprec=1e-5)
    independent=spglib.standardize_cell(cell,to_primitive=True,no_idealize=True,symprec=1e-5)
    if ds is None or ds.number!=225 or independent is None or Counter(independent[2])!={3:2,16:1} or not math.isclose(conv.get_volume()/prim.get_volume(),4,rel_tol=1e-9) or not math.isclose(abs(np.linalg.det(independent[0])),prim.get_volume(),rel_tol=1e-9):
        raise ValueError('INDEPENDENT_SYMMETRY_CHECK_FAILED')
    return conv,prim

def prepare(path, label):
    if label not in TRANSFORMS:raise ValueError('UNRECOGNIZED_CELL_LABEL')
    conv,prim=reconstruct(path);basis,repeat=TRANSFORMS[label]
    atoms=make_supercell(conv if basis=='conventional' else prim,np.diag(repeat),wrap=True)
    expected={'conventional_221':(32,16),'conventional_222':(64,32),'primitive_222':(16,8)}[label]
    counts=Counter(atoms.get_chemical_symbols())
    if (counts['Li'],counts['S'])!=expected:raise ValueError('SUPER_CELL_COMPOSITION_MISMATCH')
    original=atoms.copy();vac=next(i for i,s in enumerate(atoms.symbols) if s=='Li');vacpos=atoms.positions[vac].copy()
    distances=[]
    for i,s in enumerate(atoms.symbols):
        if s=='Li' and i!=vac:
            vector,dist=find_mic(vacpos-atoms.positions[i],atoms.cell,pbc=True)
            distances.append((float(dist),i,vector))
    distances.sort(key=lambda x:(round(x[0],9),x[1])); distance,mobile_original,vector=distances[0]
    del atoms[vac]; mobile=mobile_original-(mobile_original>vac)
    initial=atoms.copy();final=atoms.copy();final.positions[mobile]+=vector
    if initial.get_chemical_symbols()!=final.get_chemical_symbols() or not np.allclose(initial.cell.array,final.cell.array):raise ValueError('ENDPOINT_MISMATCH')
    minimum_distances=[]
    for a in (initial,final):
        d=a.get_all_distances(mic=True);d+=np.eye(len(a))*1e9
        if not np.isfinite(d).all() or float(d.min())<1e-6:raise ValueError('ENDPOINT_OVERLAP')
        minimum_distances.append(float(d.min()))
    pre=structure(original);start=structure(initial);end=structure(final)
    reduced,_=minkowski_reduce(initial.cell.array,pbc=True)
    image_distance=float(min(np.linalg.norm(v) for v in reduced))
    return {'status':'GEOMETRY_NOT_FROZEN','cif_sha256':CIF_SHA,'label':label,'basis':basis,
            'supercell_matrix':np.diag(repeat).tolist(),'stoichiometric_counts':dict(counts),
            'vacancy_counts':dict(Counter(initial.get_chemical_symbols())),
            'electrons_neutral':3*(counts['Li']-1)+6*counts['S'],
            'removed_original_index':vac,'migrating_original_index':mobile_original,'migrating_endpoint_index':mobile,
            'initial_vacancy_position_A':vacpos.tolist(),
            'initial_migrating_position_A':initial.positions[mobile].tolist(),
            'final_migrating_position_A':final.positions[mobile].tolist(),
            'periodic_displacement_A':vector.tolist(),'hop_length_A':distance,'cell_A':initial.cell.array.tolist(),
            'nearest_periodic_vacancy_image_A':image_distance,
            'endpoint_minimum_pair_A':minimum_distances,'ase_version':ase.__version__,'spglib_version':spglib.__version__,
            'volume_A3':initial.get_volume(),'stoichiometric_sha256':digest(pre),
            'initial_sha256':digest(start),'final_sha256':digest(end),'initial':start,'final':end,
            'host_relaxation_policy':'UNSELECTED_NO_RELAXATION_PERFORMED',
            'interpretation':'GEOMETRY_ONLY_NOT_NEB_OR_QUALIFICATION'}
