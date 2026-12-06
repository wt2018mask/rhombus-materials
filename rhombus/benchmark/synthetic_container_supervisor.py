"""Experimental trusted-synthetic Docker supervisor; never runs real models.

Docker commands run in a separate process. The parent deadline starts before
launch; daemon operations and host suspension cannot be forcibly guaranteed.
No cleanup success is claimed when Docker is unresponsive or state is unknown.
"""
import json
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import re
import platform
import tempfile
import signal
import select
import threading
import subprocess
import time
import sys

SOCKET='unix:///var/run/docker.sock'
IMAGE='rhombus-m0g2-probe:local'
SCOPES=('CHECKPOINT_ACQUISITION','DESERIALIZATION_AND_ONE_IMAGE_PROBE','TWENTY_IMAGE_INFERENCE')
SYNTHETIC_SOURCE_SHA256='ec575d7700fc1e83d55a4fedb4ac052f2d8469a38b8599a921b74abcf64d0873'


def _build_identity(binary):
    """Compare against a fresh build of the pinned synthetic source on this host."""
    source=Path(__file__).resolve().parents[2]/'tests/fixtures/rhombus_0207_synthetic.c'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=SYNTHETIC_SOURCE_SHA256:
        raise ValueError('SYNTHETIC_SOURCE_IDENTITY_MISMATCH')
    with tempfile.TemporaryDirectory(prefix='rhombus-synth-build-') as tmp:
        built=Path(tmp)/'probe'
        compiler=subprocess.run(['cc','--version'],capture_output=True,text=True,timeout=5,check=True).stdout.splitlines()[0]
        subprocess.run(['cc','-static','-O2',str(source),'-o',str(built)],capture_output=True,timeout=15,check=True)
        digest=hashlib.sha256(binary.read_bytes()).hexdigest()
        if hashlib.sha256(built.read_bytes()).hexdigest()!=digest:raise ValueError('SYNTHETIC_BINARY_IDENTITY_MISMATCH')
    return {'source_sha256':SYNTHETIC_SOURCE_SHA256,'binary_sha256':digest,
            'compiler':compiler,'build_options':['-static','-O2'],'architecture':platform.machine()}


def _process_identity(pid, proc_root=Path('/proc')):
    try:
        fields=(proc_root/str(pid)/'stat').read_text().rsplit(') ',1)[1].split()
        return {'pid':int(pid),'start_ticks':fields[19],'state':fields[0], 'ppid':int(fields[1]),'pgrp':int(fields[2])}
    except FileNotFoundError:return {'pid':int(pid),'status':'EXITED'}
    except (OSError,IndexError,ValueError):return {'pid':int(pid),'status':'UNVERIFIABLE'}


def _identity_result(original, proc_root=Path('/proc')):
    current=_process_identity(original['pid'],proc_root)
    if 'status' in current:return {**original,'result':current['status']}
    if current['start_ticks']!=original.get('start_ticks'):return {**original,'result':'PID_REUSED'}
    return {**original,'result':'EXITED_ZOMBIE' if current['state'] in ('Z','X') else 'ORIGINAL_STILL_ALIVE'}


def _terminate_tracked_cli(identity, pidfd=None):
    observed=_identity_result(identity)
    if observed['result']=='ORIGINAL_STILL_ALIVE' and identity.get('pgid')==identity['pid']:
        # pidfd pins the process identity; never kill a potentially reused PGID.
        try:
            fd=pidfd if pidfd is not None else os.pidfd_open(identity['pid'])
            try:
                if _identity_result(identity)['result']=='ORIGINAL_STILL_ALIVE':
                    signal.pidfd_send_signal(fd,signal.SIGKILL)
            finally:
                if pidfd is None:os.close(fd)
        except (ProcessLookupError,PermissionError,AttributeError,OSError):
            return {**identity,'result':'UNVERIFIABLE'}
        for _ in range(25):
            observed=_identity_result(identity)
            if observed['result']!='ORIGINAL_STILL_ALIVE':break
            time.sleep(.01)
    return observed


def _find_cgroup(container_id, host_pid):
    """Discover visible cgroup by ID and confirmed PID membership, bounded walk."""
    if not re.fullmatch(r'[0-9a-f]{64}',container_id or ''):return None
    root=Path('/sys/fs/cgroup'); count=0
    for current,dirs,_ in os.walk(root,followlinks=False):
        count+=1
        if count>4096:return None
        path=Path(current)
        if path.name not in (container_id, 'docker-'+container_id+'.scope'):continue
        try:
            if str(host_pid) in (path/'cgroup.procs').read_text().split():return path
        except OSError:return None
    return None


def _cgroup_evidence(container_id, root=None):
    """Read the Docker cgroup and descendant memberships; never equate absence with empty."""
    if not re.fullmatch(r'[0-9a-f]{64}',container_id or ''):
        return {'status':'IDENTITY_INVALID'}
    if root is None:return {'status':'CGROUP_NOT_VISIBLE'}
    root=Path(root)
    try:
        if root.is_symlink() or not root.is_dir():return {'status':'CGROUP_NOT_VISIBLE'}
        before=root.stat(); members={}
        paths=[root,*sorted(p for p in root.rglob('*') if p.is_dir() and not p.is_symlink())]
        for path in paths:
            members[str(path.relative_to(root))]=(path/'cgroup.procs').read_text().split()
        def read(name):return (root/name).read_text().strip()
        result={'status':'OBSERVED','container_id':container_id,'inode':before.st_ino,
                'path':str(root),
                'cgroup_events':read('cgroup.events'),'members':members,
                'memory_max':read('memory.max'),'memory_swap_max':read('memory.swap.max'),
                'memory_events':read('memory.events'),'memory_current':read('memory.current')}
        try:result['memory_peak']=read('memory.peak')
        except OSError:result['memory_peak']=None
        if root.stat().st_ino!=before.st_ino:return {'status':'IDENTITY_CHANGED'}
        return result
    except (OSError,ValueError) as exc:return {'status':'INACCESSIBLE','error_type':type(exc).__name__}


def _watch_cgroup_events(fd, stop, observed):
    """Observe an already-open cgroup.events file; disappearance is not empty."""
    poller=select.poll();poller.register(fd,select.POLLPRI|select.POLLERR)
    while not stop.is_set():
        try:
            os.lseek(fd,0,os.SEEK_SET); text=os.read(fd,4096).decode('ascii')
            if 'populated 0' in text.splitlines():observed.append('populated 0');return
            poller.poll(20)
        except (OSError,UnicodeError):observed.append('UNAVAILABLE');return


_GATED_EXEC = '''import os,select,sys\nfd=int(sys.argv[1]);token=sys.argv[2].encode();wait=float(sys.argv[3])\nready,_,_=select.select([fd],[],[],wait)\nif not ready or os.read(fd,len(token))!=token:sys.exit(125)\nos.close(fd);os.execvpe(sys.argv[4],sys.argv[4:],os.environ)\n'''


def _docker(args, timeout, trace=None, gate_fd=None, gate_token=None):
    env=os.environ.copy()
    for key in ('DOCKER_HOST','DOCKER_CONTEXT','DOCKER_TLS','DOCKER_TLS_VERIFY','DOCKER_CERT_PATH'):env.pop(key,None)
    command=['docker','--host='+SOCKET,*args]
    if trace is not None:
        if gate_fd is None or not gate_token:raise RuntimeError('REGISTRATION_GATE_REQUIRED')
        command=[sys.executable,'-c',_GATED_EXEC,str(gate_fd),gate_token,str(timeout),*command]
    p=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True,pass_fds=(() if gate_fd is None else (gate_fd,)))
    identity=_process_identity(p.pid)
    identity.update({'phase':args[0], 'pgid':p.pid, 'controller_pid':os.getpid()})
    if trace:
        try:trace.send({'phase':'CLI_STARTED','identity':identity})
        except (BrokenPipeError,EOFError,OSError):pass
    try:
        out,err=p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        try:p.communicate(timeout=.5)
        except subprocess.TimeoutExpired:pass
        raise
    finally:
        if trace:
            try:trace.send({'phase':'CLI_FINISHED','pid':p.pid,'returncode':p.poll()})
            except (BrokenPipeError,EOFError,OSError):pass
    return subprocess.CompletedProcess(p.args,p.returncode,out,err)


def _controller(name, binary, mode, conn, deadline, startup_deadline, gate_read=None, gate_write=None):
    try:
        if gate_write is not None:os.close(gate_write)
        gate={'trace':conn,'gate_fd':gate_read,'gate_token':name.removeprefix('rhombus-synth-')}
        if time.monotonic() >= startup_deadline:
            conn.send({'status':'START_DENIED_DEADLINE'});return
        conn.send({'phase':'CREATE_REQUESTED'})
        create=_docker(['create','--name',name,'--network','none','--read-only','--cap-drop','ALL',
            '--security-opt','no-new-privileges','--cpus','1','--memory','64m','--memory-swap','64m',
            '--pids-limit','32','--restart','no','--mount',f'type=bind,src={binary},dst=/synthetic,readonly',
            '--entrypoint','/synthetic',IMAGE,mode,str(int(deadline*1000000000)),name.removeprefix('rhombus-synth-')],max(.001,min(5,startup_deadline-time.monotonic())),**gate)
        if create.returncode: conn.send({'status':'CREATE_FAILED','detail':create.stderr[-512:]});return
        conn.send({'phase':'CREATED'})
        if time.monotonic() >= startup_deadline:
            conn.send({'status':'START_DENIED_DEADLINE'});return
        info=_docker(['inspect',name],max(.001,min(5,startup_deadline-time.monotonic())),**gate)
        if info.returncode:conn.send({'status':'INSPECT_FAILED'});return
        cfg=json.loads(info.stdout)[0]; h=cfg['HostConfig']; mounts=cfg['Mounts']
        valid=(h['NetworkMode']=='none' and not h['Privileged'] and h['ReadonlyRootfs'] and
               h['Memory']==67108864 and h['MemorySwap']==67108864 and h['NanoCpus']==1000000000 and
               h['PidsLimit']==32 and h['RestartPolicy']['Name']=='no' and h['PidMode']!='host' and
               not h['PortBindings'] and 'ALL' in h['CapDrop'] and 'no-new-privileges' in h['SecurityOpt'] and
               len(mounts)==1 and mounts[0]['Destination']=='/synthetic' and mounts[0]['RW'] is False)
        if not valid:conn.send({'status':'CONFIG_MISMATCH'});return
        if time.monotonic() >= startup_deadline:
            conn.send({'status':'START_DENIED_DEADLINE'});return
        conn.send({'phase':'START_REQUESTED'})
        run=_docker(['start','-a',name],max(.001,deadline-time.monotonic()),**gate)
        info=_docker(['inspect',name],5,**gate)
        state=json.loads(info.stdout)[0]['State'] if info.returncode==0 else None
        outcome=('CONTAINER_STATE_UNVERIFIED' if state is None else
                 'OOM_KILLED' if state.get('OOMKilled') else
                 'EXITED' if run.returncode==0 else 'WORKLOAD_FAILED')
        conn.send({'status':outcome,'returncode':run.returncode,'output':run.stdout[-2048:],
                   'stderr':run.stderr[-512:],'state':state,'effective_config_verified':True})
    except Exception as exc:
        try: conn.send({'status':'CONTROLLER_FAILURE','error_type':type(exc).__name__})
        except (BrokenPipeError,EOFError):pass


def _reconcile(name, created, *, timeout=3, docker=None):
    """Bounded reconciliation; an unacknowledged create may finish later."""
    if docker is None:docker=_docker
    deadline=time.monotonic()+timeout; events=[]; consecutive_absent=0
    for _ in range(4):
        left=deadline-time.monotonic()
        if left<=0:break
        try:
            result=docker(['inspect',name],max(.001,min(1,left)))
            if result.returncode==0:
                events.append('PRESENT');consecutive_absent=0
                left=deadline-time.monotonic()
                if left<=0:break
                try:
                    removal=docker(['rm','-f',name],max(.001,min(1,left)))
                    events.append('REMOVE_REQUESTED' if removal.returncode==0 else 'REMOVE_FAILED')
                except (OSError,subprocess.TimeoutExpired):events.append('REMOVE_UNKNOWN')
            elif 'No such object' in result.stderr:
                events.append('ABSENT');consecutive_absent+=1
                if created and consecutive_absent>=2:return True,events
            else:
                events.append('INSPECT_UNKNOWN');consecutive_absent=0
        except (OSError,subprocess.TimeoutExpired):
            events.append('INSPECT_UNKNOWN');consecutive_absent=0
    return False,events


def run_synthetic(binary,mode,*,seconds=900,startup_seconds=60,cleanup_seconds=3):
    if mode not in ('normal','hang','children','memory','network') or not 0<seconds<=900 or not 0<startup_seconds<=900 or not 0<cleanup_seconds<=10:raise ValueError('INVALID_REQUEST')
    binary=Path(binary)
    if binary.is_symlink() or not binary.is_file():raise ValueError('BINARY_REQUIRED')
    binary=binary.resolve(strict=True)
    build_identity=_build_identity(binary)
    start=time.monotonic();name='rhombus-synth-'+secrets.token_hex(16)
    gate_read,gate_write=os.pipe()
    receive,send=mp.Pipe(duplex=False); process=mp.Process(target=_controller,args=(name,str(binary),mode,send,start+seconds,min(start+seconds,start+startup_seconds),gate_read,gate_write)); process.start();send.close();os.close(gate_read)
    created=False; data={'status':'TIMEOUT'}; lifecycle=['CONTROLLER_START']; cli={}; cli_pidfds={}
    while time.monotonic()-start<seconds:
        if not receive.poll(max(0,seconds-(time.monotonic()-start))):break
        try: msg=receive.recv()
        except EOFError:data={'status':'CONTROLLER_LOST'};break
        if msg.get('phase'):
            lifecycle.append(msg['phase'])
            if msg['phase']=='CREATED':created=True
            if msg['phase']=='CLI_STARTED':
                ident=msg['identity']; cli[ident['pid']]=ident
                observed=_identity_result(ident)
                if (observed['result']=='ORIGINAL_STILL_ALIVE' and ident.get('controller_pid')==process.pid
                        and ident.get('ppid')==process.pid and ident.get('pgrp')==ident['pid'] and ident.get('pgid')==ident['pid'] and process.is_alive()
                        and time.monotonic()<start+seconds
                        and (ident.get('phase') not in ('create','start') or time.monotonic()<start+startup_seconds)):
                    try:
                        fd=os.pidfd_open(ident['pid'])
                        if _identity_result(ident)['result']!='ORIGINAL_STILL_ALIVE':os.close(fd);continue
                        cli_pidfds[ident['pid']]=fd
                        os.write(gate_write,name.removeprefix('rhombus-synth-').encode())
                    except (OSError,AttributeError):pass
            if msg['phase']=='CLI_FINISHED' and msg['pid'] in cli:cli[msg['pid']]['observed_returncode']=msg['returncode']
            continue
        data=msg;break
    os.close(gate_write)
    if data['status']!='TIMEOUT':process.join(timeout=.2)
    controller_forced=process.is_alive()
    if controller_forced: process.terminate()
    process.join(timeout=1)
    if process.is_alive(): process.kill();process.join(timeout=1)
    cli_results=[]
    for identity in cli.values():
        cli_results.append(_terminate_tracked_cli(identity,cli_pidfds.get(identity['pid'])))
    for fd in cli_pidfds.values():os.close(fd)
    workload_end=time.monotonic()
    cleanup_deadline=workload_end+cleanup_seconds
    def cleanup_timeout():
        left=cleanup_deadline-time.monotonic()
        if left<=0:raise subprocess.TimeoutExpired('cleanup',cleanup_seconds)
        return min(3,left)
    # Inspect and kill by the preassigned name. Docker object and cgroup evidence
    # remain separate; a late, unacknowledged create cannot be ruled out.
    before_group={'status':'NOT_OBSERVED'}; after_group={'status':'NOT_OBSERVED'}
    container_id=None; host_pid=None; pid_start=None; identity_rows=[]; event_observations=[]
    try:
        inspection=_docker(['inspect',name],cleanup_timeout())
        if inspection.returncode==0:
            item=json.loads(inspection.stdout)[0];container_id=item['Id'];host_pid=item['State']['Pid']
            if host_pid:
                try:
                    proc=Path('/proc')/str(host_pid)
                    pid_start=(proc/'stat').read_text().rsplit(') ',1)[1].split()[19]
                    binding=(proc/'cgroup').read_text()
                    if container_id in binding:
                        group_path=_find_cgroup(container_id,host_pid)
                        before_group=_cgroup_evidence(container_id,group_path)
                    else:before_group={'status':'PID_CGROUP_ID_MISMATCH'}
                except (OSError,IndexError):before_group={'status':'PID_IDENTITY_INACCESSIBLE'}
            event_fd=None; watcher=None; stop=threading.Event()
            if before_group.get('status')=='OBSERVED':
                for members in before_group['members'].values():
                    identity_rows.extend(_process_identity(pid) for pid in members)
                try:
                    event_fd=os.open(str(Path(before_group['path'])/'cgroup.events'),os.O_RDONLY)
                    if Path(before_group['path']).stat().st_ino != before_group['inode']:
                        raise OSError('CGROUP_IDENTITY_CHANGED')
                    watcher=threading.Thread(target=_watch_cgroup_events,args=(event_fd,stop,event_observations),daemon=True)
                    watcher.start()
                except OSError:event_observations.append('UNAVAILABLE')
            try:
                _docker(['kill',name],cleanup_timeout())
                after_group=_cgroup_evidence(container_id,before_group.get('path'))
            finally:
                if watcher:watcher.join(timeout=.2)
                stop.set()
                if watcher:watcher.join(timeout=.2)
                if event_fd is not None:os.close(event_fd)
    except (subprocess.TimeoutExpired,OSError,ValueError,KeyError,IndexError): pass
    remaining_cleanup=cleanup_deadline-time.monotonic()
    absent,reconciliation=(_reconcile(name,created,timeout=remaining_cleanup)
                           if remaining_cleanup>0 else (False,['CLEANUP_DEADLINE_EXPIRED']))
    events=after_group.get('cgroup_events','')
    no_members=all(not pids for pids in after_group.get('members',{}).values())
    identity_results=[_identity_result(row) if row.get('start_ticks') else {**row,'result':'UNVERIFIABLE'} for row in identity_rows]
    group_empty=(before_group.get('status')=='OBSERVED' and bool(identity_rows)
                 and ('populated 0' in event_observations or (after_group.get('status')=='OBSERVED'
                 and before_group.get('inode')==after_group.get('inode') and 'populated 0' in events and no_members))
                 and all(row['result'] in ('EXITED','EXITED_ZOMBIE','PID_REUSED') for row in identity_results))
    data.update({'workload_outcome':data['status'],'container_name':name,'container_absence_verified':absent,
                 'container_id':container_id,'host_pid':host_pid,'host_pid_start_ticks':pid_start,
                 'cgroup_before':before_group,'cgroup_after':after_group,
                 'cgroup_event_observations':event_observations,'recorded_process_identities':identity_results,
                 'tracked_docker_cli':cli_results,
                 'cli_descendant_group_cleanup':'UNVERIFIED_PIDFD_SIGNALS_RECORDED_CLI_ONLY',
                 'cli_accounting_status':'UNVERIFIED_CONTROLLER_INTERRUPTED' if controller_forced else ('UNVERIFIED' if any(x['result'] in ('UNVERIFIABLE','ORIGINAL_STILL_ALIVE') for x in cli_results) else 'OBSERVED'),
                 'descendant_cleanup_verified':group_empty,'elapsed_s':time.monotonic()-start,
                 'workload_control_elapsed_s':workload_end-start,'cleanup_elapsed_s':time.monotonic()-workload_end,
                 'configured_wall_s':seconds,'startup_ceiling_s':startup_seconds,'cleanup_ceiling_s':cleanup_seconds,'cleanup_outside_deadline':True,
                 'creation_acknowledged':created,'build_identity':build_identity,'deadline_unconditional':False,'model_compute':'DISABLED','scientific_status':'SCIENTIFIC_NO_GO_ABSTAIN',
                 'lifecycle':lifecycle,'reconciliation':reconciliation,
                 'benchmark_status':'BENCHMARK_NOT_FROZEN','production_status':'OFF','readiness':'SYNTHETIC_SUPERVISOR_BLOCKED'})
    if not absent:data['status']='CONTAINER_CLEANUP_UNVERIFIED'
    elif data['cli_accounting_status']!='OBSERVED':data['status']='CLI_PROCESS_STATUS_UNVERIFIED'
    return data
