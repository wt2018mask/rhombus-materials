"""Generate one non-executing QE input; this module cannot launch QE."""
import hashlib
import json
from .li2s_geometry_preflight import prepare

LI_SHA='02cc4b3810e28a43b570277840d9631ca24f634d922928200c047b72c0a86bf5'
S_SHA='84ad731864187f416f714e961c3ad2f04dcbf811618e724d277885c18cb470df'
QE_SHA='1d66c7856f5d6b3cd9c66b8578e01512b16bbe907b4360e54234890712ccd6a1'

def make_probe(cif):
    g=prepare(cif,'conventional_221')
    if g['vacancy_counts']!={'Li':31,'S':16} or g['electrons_neutral']!=189:
        raise ValueError('GEOMETRY_OR_ELECTRON_COUNT_MISMATCH')
    geom=g['initial']
    if geom['pbc']!=[True,True,True] or len(geom['species'])!=47:
        raise ValueError('INVALID_GEOMETRY')
    lines=["&CONTROL", " calculation = 'scf',", " prefix = 'rhombus0213',", " pseudo_dir = './pseudo',", " outdir = './scratch',", " tprnfor = .true.,", "/", "&SYSTEM", " ibrav = 0,", " nat = 47,", " ntyp = 2,", " input_dft = 'PBE',", " tot_charge = 0,", " nspin = 2,", " starting_magnetization(1) = 0.10,", " starting_magnetization(2) = 0.10,", " occupations = 'smearing',", " smearing = 'mv',", " degauss = 0.01,", " nbnd = 112,", " ecutwfc = 60,", " ecutrho = 600,", "/", "&ELECTRONS", " conv_thr = 1.0d-8,", " electron_maxstep = 100,", "/", "ATOMIC_SPECIES", "Li 6.94 li_pbe_v1.4.uspp.F.UPF", "S 32.06 s_pbe_v1.4.uspp.F.UPF", "CELL_PARAMETERS angstrom"]
    lines += [' '.join(format(float(v),'.17g') for v in row) for row in geom['cell_A']]
    lines += ['ATOMIC_POSITIONS angstrom']
    lines += [symbol+' '+' '.join(format(float(v),'.17g') for v in pos) for symbol,pos in zip(geom['species'],geom['positions_A'])]
    lines += ['K_POINTS automatic','2 2 4 0 0 0']
    raw=('\n'.join(lines)+'\n').encode('ascii')
    manifest={'schema':'rhombus-0213-qe-scf-resource-probe-v1','status':'APPROVAL_REQUIRED',
        'execution_gate':'BLOCKED_UNVERIFIED_UPF_RIGHTS_AND_EXECUTION_BOUNDARY',
        'input_sha256':hashlib.sha256(raw).hexdigest(),'input_bytes':len(raw),
        'geometry_sha256':g['initial_sha256'],'geometry_status':'GEOMETRY_NOT_FROZEN',
        'source_cif_sha256':g['cif_sha256'],'li_upf_sha256':LI_SHA,'s_upf_sha256':S_SHA,'qe_executable_sha256':QE_SHA,
        'composition':'Li31S16','atoms':47,'neutral_valence_electrons':189,
        'electronic':{'charge':0,'nspin':2,'starting_magnetization':[0.1,0.1],
          'occupations':'smearing','smearing':'mv','degauss_ry':0.01,'nbnd':112,
          'ecutwfc_ry':60,'ecutrho_ry':600,'kpoints':[2,2,4,0,0,0],
          'conv_thr_ry':1e-8,'electron_maxstep':100},
        'proposed_limits':{'cpu_processes':1,'memory_bytes':4294967296,'wall_seconds':3600,'attempts':1,
           'network':'disabled','retries':0,'enforcement':'NOT_ESTABLISHED'},
        'outputs':{'root':'/workspace/reports/rhombus-0213-qe-scf-probe-v1',
                   'stdout':'stdout.log','stderr':'stderr.log','receipt':'receipt.json','scratch':'scratch/'},
        'receipt_fields':['exit_status','failure_reason','elapsed_s','peak_memory_bytes','scf_iterations','converged','total_energy_ry'],
        'rights':'UPF_EXACT_DISTRIBUTION_TERMS_UNVERIFIED','model_validity':'NOT_ASSESSED',
        'scientific_status':'SCIENTIFIC_NO_GO_ABSTAIN','production_status':'OFF'}
    return raw,manifest

def manifest_bytes(manifest):
    return (json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
