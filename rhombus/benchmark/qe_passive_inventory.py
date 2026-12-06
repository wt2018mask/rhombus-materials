"""Passive ELF dependency inventory: readelf only, never execute QE."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

def needed(dynamic_text):
    return re.findall(r'Shared library: \[(.*?)\]',dynamic_text)

def inventory(prefix):
    prefix=Path(prefix); executable=prefix/'bin/pw.x'; meta=prefix/'conda-meta'
    owners={}
    for path in sorted(meta.glob('*.json')):
        data=json.loads(path.read_text())
        for f in data.get('files',[]): owners[str(prefix/f)]={'name':data.get('name'),'version':data.get('version'),'license':data.get('license') or 'UNKNOWN'}
    system={}
    for line in subprocess.check_output(['ldconfig','-p'],text=True).splitlines():
        match=re.match(r'\s*(\S+)\s+.*=>\s+(\S+)',line)
        if match:system.setdefault(match.group(1),match.group(2))
    queue=[executable];seen=set();objects=[];missing=set()
    while queue:
        path=queue.pop();real=path.resolve(strict=True)
        if real in seen:continue
        seen.add(real)
        result=subprocess.run(['readelf','-d',str(real)],capture_output=True,text=True)
        dependencies=needed(result.stdout) if result.returncode==0 else []
        objects.append({'path':str(real),'sha256':hashlib.sha256(real.read_bytes()).hexdigest(),
                        'package':owners.get(str(path),owners.get(str(real),{'name':'SYSTEM_OR_UNKNOWN','version':None,'license':'UNKNOWN'})),
                        'needed':dependencies,'readelf_ok':result.returncode==0})
        for name in dependencies:
            candidate=prefix/'lib'/name
            if candidate.is_file():queue.append(candidate)
            elif name in system:queue.append(Path(system[name]))
            else:missing.add(name)
    return {'schema':'rhombus-0214-qe-passive-dependencies-v1','objects':sorted(objects,key=lambda x:x['path']),
            'unresolved_names':sorted(missing),'license_semantics':'conda metadata or UNKNOWN; redistribution not certified',
            'resolution':'static search only; transitive loader paths and plugin loading not proven',
            'qe_executed':False}
