#!/usr/bin/env python3
"""Detached, locked scheduler. Controls only subprocesses it created."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['GDAL_CACHEMAX']='64'
import sys,json,time,subprocess,signal,hashlib,argparse,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent;C=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'));O=Path(C['output']);LOG=O/'logs';G=1024**3
def js(p,a):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def tasks():
 variants=[('shared',r) for r in [1000,3000,5000,7000,10000]]+[('independent',r) for r in [1000,3000,7000,10000]]
 return [[('global_mapping',['@global','mapping'])],[(f'global_hml_{k}',['@global','hml',k]) for k in 'HML'],[(f'fit_{r}',['fit','--radius',str(r)]) for r in [5000,1000,3000,7000,10000]],[(f'generate_{s}_{r}',['generate','--scheme',s,'--radius',str(r)]) for s,r in variants],[(f'rank_{s}_{r}',['rank','--scheme',s,'--radius',str(r)]) for s,r in variants],[('analyse',['analyse'])],[('population_coverage',['@global','coverage'])],[(f'spatial_{s}_{r}',['spatial','--scheme',s,'--radius',str(r)]) for s,r in variants],[(f'global_cseoa_{s}_{r}',['@global','cseoa',s,str(r)]) for s,r in variants],[('finish',['@global','finish'])]]

def state_read():
 try:return json.loads((LOG/'state.json').read_text())
 except FileNotFoundError:return {}
def rss(p):
 try:return sum(q.memory_info().rss for q in [p,*p.children(recursive=True)] if q.is_running())
 except psutil.Error:return 0
def status():
 s=state_read();pid=s.get('supervisor_pid');s['supervisor_alive']=bool(pid and psutil.pid_exists(pid) and 'supervisor.py' in ' '.join(psutil.Process(pid).cmdline()));s['system_available_gib']=psutil.virtual_memory().available/G
 s['live_workers']=[]
 for w in s.get('running',[]):
  try:
   p=psutil.Process(w['pid']);s['live_workers'].append({**w,'status':p.status(),'rss_gib':rss(p)/G})
  except psutil.Error:s['live_workers'].append({**w,'status':'exited'})
 print(json.dumps(s,ensure_ascii=False,indent=2))
def run():
 import fcntl
 assert C['workers']==2 and C['threads_per_process']==1 and C['project_memory_gib']==32 and C['soft_memory_gib']==24 and C['reserve_available_gib']==128
 LOG.mkdir(parents=True,exist_ok=True);lock=(LOG/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert (O/'markers/prepare.json').exists() and json.loads((O/'audit/duplicate_resolution_summary.json').read_text())['all_59_groups_resolved']; codehash=hashlib.sha256(b''.join((ROOT/name).read_bytes() for name in ['pipeline.py','supervisor.py','global_outputs.py','config.json'])).hexdigest();old=state_read()
 if old and old.get('code_config_sha256')!=codehash:raise RuntimeError('Existing task belongs to different code/config; use a fresh output namespace')
 if old.get('failed'):raise RuntimeError('Previous failed tasks require explicit review; no automatic retry')
 done=list(old.get('completed',[]));active={};failed=[];started=old.get('started_unix',time.time());peak=old.get('peak_project_rss_gib',0);history=list(old.get('task_history',[]));stop=False
 def request_stop(*_):
  nonlocal stop;stop=True
 signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
 def snapshot(phase,waiting,message=''):
  nonlocal peak
  total=psutil.Process().memory_info().rss+sum(rss(x['process']) for x in active.values());peak=max(peak,total/G);memory=psutil.virtual_memory();swap=psutil.swap_memory()
  s=dict(status=phase,supervisor_pid=os.getpid(),updated_unix=time.time(),started_unix=started,elapsed_seconds=time.time()-started,code_config_sha256=codehash,completed=done,running=[dict(task=k,pid=v['process'].pid,elapsed_seconds=time.time()-v['start'],rss_gib=rss(v['process'])/G) for k,v in active.items()],waiting=waiting,failed=failed,task_history=history,peak_project_rss_gib=peak,project_rss_gib=total/G,system_available_gib=memory.available/G,swap_used_gib=swap.used/G,swap_sin_bytes=swap.sin,swap_sout_bytes=swap.sout,message=message,output=str(O),limits=C)
  js(LOG/'state.json',s);return s
 def terminate_owned():
  for v in active.values():
   p=v['process']
   try:p.send_signal(signal.SIGCONT);p.terminate()
   except psutil.Error:pass
  for v in active.values():
   try:v['process'].wait(10)
   except psutil.TimeoutExpired:v['process'].kill();v['process'].wait()
   v['handle'].close()
 try:
  for group in tasks():
   queue=[t for t in group if t[0] not in done]
   while queue or active:
    if stop:raise RuntimeError('User or session requested supervisor stop; owned workers stopped')
    for k in list(active):
     v=active[k];p=v['process'];v['peak']=max(v['peak'],rss(p)/G)
     if not p.is_running() or p.status()==psutil.STATUS_ZOMBIE:
      code=p.wait();v['handle'].close();record=dict(task=k,returncode=code,seconds=time.time()-v['start'],peak_worker_rss_gib=v['peak'],log=str(LOG/(k+'.log')));history.append(record);del active[k]
      if code:failed.append(record);raise RuntimeError(f'Task failed: {k}; inspect its log; no automatic retry')
      done.append(k);print('COMPLETE',k,flush=True)
    state=snapshot('running',[t[0] for t in queue]);avail=state['system_available_gib'];total=state['project_rss_gib']
    if total>=C['project_memory_gib'] or total>=C['soft_memory_gib'] or any(v['peak']>C['worker_memory_gib'] for v in active.values()):raise MemoryError('Project/worker memory guard reached; stop own workers, no budget increase')
    if avail<C['reserve_available_gib']:raise MemoryError('System available memory below 128 GiB reserve; stop own workers')
    paused=avail<C['reserve_available_gib']+C['worker_memory_gib']
    for v in active.values():
     if paused and not v['paused']:v['process'].suspend();v['paused']=True
     if not paused and v['paused']:v['process'].resume();v['paused']=False
    while queue and len(active)<C['workers'] and avail>=C['reserve_available_gib']+C['worker_memory_gib']*(len(active)+1) and not paused:
     task,args=queue.pop(0);h=(LOG/(task+'.log')).open('a');h.write('\nSTART '+time.strftime('%Y-%m-%d %H:%M:%S %z')+'\n');h.flush();entry='global_outputs.py' if args[0]=='@global' else 'pipeline.py'; argv=args[1:] if args[0]=='@global' else args; p=psutil.Popen([sys.executable,'-u',str(ROOT/entry),*argv],stdout=h,stderr=subprocess.STDOUT,cwd=ROOT,env=os.environ.copy());active[task]=dict(process=p,handle=h,start=time.time(),peak=0,paused=False);print('START',task,p.pid,flush=True)
    snapshot('resource_wait' if paused or (queue and not active) else 'running',[t[0] for t in queue], 'Waiting for available-memory headroom' if paused else '')
    time.sleep(3)
  snapshot('complete',[]);print('ALL COMPLETE',flush=True)
 except BaseException as e:
  for k,v in active.items():failed.append(dict(task=k,pid=v['process'].pid,stage='interrupted',reason=str(e),log=str(LOG/(k+'.log'))))
  if not failed:failed.append(dict(task='supervisor',reason=str(e)))
  terminate_owned();active.clear();snapshot('failed',[],str(e));traceback.print_exc();return 1
 return 0
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('command',choices=['run','status']);q=a.parse_args();sys.exit(run() if q.command=='run' else status())
