#!/usr/bin/env python3
"""Dependency scheduler. Controls only its own children and stores atomic per-task receipts."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['GDAL_CACHEMAX']='64';os.environ['VSI_CACHE']='FALSE';os.environ['MPLBACKEND']='Agg'
import sys,json,csv,time,hashlib,subprocess,signal,resource,fcntl,argparse,collections,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent;C=json.loads((ROOT/'config.json').read_text());O=Path(C['output']);L=O/'logs';G=1024**3
def js(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plan():
 with open(Path(C['radius_input'])/'registry/global_country_registry.csv',encoding='utf-8-sig') as f:countries=[r['country_id'] for r in csv.DictReader(f)]
 d={'base':[],'validate':['base'],'northsouth':['base'],'accessibility':['validate','northsouth'],'gini':['accessibility'],'quartiles':['accessibility'],'configuration':['accessibility'],'china':['base']}
 for kind in ['cphi','development','life','obesity','inactivity']:d['prepare_'+kind]=['accessibility']
 for kind in ['cphi','development','life','obesity','inactivity']:
  for j in range(4):d[f'model_{kind}_{j}']=['prepare_'+kind]
 for c in countries:d['urban_'+c]=['base','validate']
 for c in countries:d['sdi_country_'+c]=['urban_'+c]
 d['validate_sdi']=['sdi_country_AND']
 for c in countries:d['raw_raster_'+c]=['base','validate']
 d['settlement_global']=['northsouth']+['urban_'+c for c in countries];d['settlement_statistics']=['settlement_global','accessibility'];d['sdi_global']=['validate_sdi']+['sdi_country_'+c for c in countries];d['sdi_pca']=['sdi_global'];d['csdi']=['sdi_pca'];d['sdi_statistics']=['csdi','settlement_global','northsouth']
 for k in 'HMLC':d['sdi_map_'+k]=['csdi']
 return d
D=plan()
def sourcefiles(task):
 files=['common.py','config.json']
 if task in ['base','northsouth','accessibility','gini','quartiles','configuration']:files+=['base_tasks.py','model_adapter.py']
 elif task.startswith(('prepare_','model_')):files+=['model_adapter.py']+[str(p.relative_to(ROOT)) for p in (ROOT/'original_models').glob('*.py')]
 elif task.startswith(('urban_','sdi_country_','settlement_')):files+=['settlement_sdi.py','model_adapter.py','base_tasks.py']
 elif task.startswith(('sdi_','csdi','china')):files+=['derived_tasks.py']
 else:files+=['worker.py']
 return sorted(set(files))
def fingerprint(task,state):return hashlib.sha256(json.dumps(dict(code={n:hashfile(ROOT/n) for n in sourcefiles(task)},dependencies={d:state[d].get('fingerprint') for d in D[task]},base_source=str(C['sensitivity'])),sort_keys=True).encode()).hexdigest()
def verify_receipt(r):
 if r.get('status')!='SUCCESS' or not r.get('files'):return False
 for z in r['files']+r.get('input_sources',[]):
  p=Path(z['path'])
  if (not p.is_dir() if z.get('type')=='directory' else not p.is_file()) or (p.stat().st_size,p.stat().st_mtime_ns)!=(z['bytes'],z['mtime_ns']):return False
  if z.get('sha256') and hashfile(p)!=z['sha256']:return False
 return True
def cgroup_info():
 try:
  entry=next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'));p=Path('/sys/fs/cgroup')/entry[3:].lstrip('/');return dict(path=str(p),**{n.replace('.','_'): (p/n).read_text().strip() for n in ['memory.max','memory.high','memory.current','memory.peak','memory.events'] if (p/n).exists()})
 except Exception as e:return dict(unavailable=str(e))
def initial():
 try:s=json.loads((L/'state.json').read_text())['tasks']
 except FileNotFoundError:s={}
 for k in D:s.setdefault(k,dict(status='PENDING',attempts=0))
 return s
def brief():
 try:s=json.loads((L/'state.json').read_text())
 except FileNotFoundError:print('No scheduler state yet');return
 pid=s.get('supervisor_pid');alive=False
 try:alive=bool(pid and 'run_pipeline.py' in ' '.join(psutil.Process(pid).cmdline()))
 except psutil.Error:pass
 print(json.dumps({k:v for k,v in s.items() if k!='tasks'}|dict(supervisor_alive=alive,problem_tasks={k:v for k,v in s['tasks'].items() if v['status'] in ['FAILED','BLOCKED'] and v.get('block_type')!='dependency'}),ensure_ascii=False,indent=2))
def seal():
 from common import input_sources
 (O/'00_manifest').mkdir(exist_ok=True);js(O/'00_manifest/task_dependencies.json',D)
 state=initial();adopted=[]
 for task in D:
  f=L/'receipts'/(task+'.json')
  if not f.exists():continue
  r=json.loads(f.read_text())
  if r.get('fingerprint')!='preflight' or not verify_receipt(r) or any(state[d]['status']!='SUCCESS' for d in D[task]):continue
  r['fingerprint']=fingerprint(task,state);r['adopted_from_preflight']=True;r['input_sources']=input_sources(task);js(f,r);state[task].update(status='SUCCESS',fingerprint=r['fingerprint'],receipt=str(f),validated_preflight=True);adopted.append(task)
 js(L/'state.json',dict(status='PREPARED',tasks=state,counts=dict(collections.Counter(x['status'] for x in state.values())),supervisor_pid=None));print('Adopted validated preflight tasks',adopted)
def limits():
 resource.setrlimit(resource.RLIMIT_AS,(C['worker_address_space_gib']*G,C['worker_address_space_gib']*G))
 if os.nice(0)<10:os.nice(10-os.nice(0))
def run(args):
 L.mkdir(parents=True,exist_ok=True);(L/'receipts').mkdir(exist_ok=True);lock=(L/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);state=initial();active={};started=time.time();peak=0.;stop=False;swaplast=psutil.swap_memory();lasttime=time.monotonic();swapwindow=[]
 selected=set(D)
 if args.task:
  selected={k for k in D if k==args.task or k.startswith(args.task+'_')}
  if not selected:raise ValueError('Unknown task/group '+args.task)
  while True:
   expanded=selected|{d for k in selected for d in D[k]}
   if expanded==selected:break
   selected=expanded
 js(L/'state.json',dict(status='VALIDATING_CACHE',supervisor_pid=os.getpid(),updated_unix=time.time(),elapsed_seconds=0,counts=dict(collections.Counter(v['status'] for v in state.values())),total_tasks=len(D),running=[],peak_project_rss_gib=0,project_rss_gib=psutil.Process().memory_info().rss/G,system_available_gib=psutil.virtual_memory().available/G,output=str(O),resource_limits=C,os_cgroup=cgroup_info(),message='Checking saved receipts and input fingerprints; no recalculation',tasks=state))
 for k in D:
  if state[k]['status']=='RUNNING':
   try:
    p=psutil.Process(state[k]['pid'])
    if str(ROOT/'worker.py') in ' '.join(p.cmdline()):raise RuntimeError('Former owned worker still active; refusing duplicate: '+k)
   except psutil.NoSuchProcess:pass
   state[k].update(status='PENDING',reason='Interrupted former run; resume from verified receipt')
  if args.command=='retry-failed' and k in selected and state[k]['status'] in ['FAILED','BLOCKED']:state[k]['status']='PENDING'
  expected=fingerprint(k,state);previous=state[k].get('fingerprint');f=L/'receipts'/(k+'.json')
  if f.exists():
   r=json.loads(f.read_text())
   if r.get('fingerprint')==expected and all(state[d]['status']=='SUCCESS' for d in D[k]) and verify_receipt(r):state[k].update(status='SUCCESS',fingerprint=expected,receipt=str(f));continue
  if state[k]['status']=='SUCCESS' or (previous and previous!=expected):state[k]['status']='PENDING'
  state[k]['fingerprint']=expected
 def request_stop(*_):
  nonlocal stop;stop=True
 signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
 def rss(p):
  try:return sum(z.memory_info().rss for z in [p,*p.children(recursive=True)] if z.is_running())
  except psutil.Error:return 0
 def save(status,message=''):
  nonlocal peak
  total=rss(psutil.Process());peak=max(peak,total/G);counts=dict(collections.Counter(v['status'] for v in state.values()));running=[dict(task=k,pid=v['proc'].pid,rss_gib=rss(v['proc'])/G,seconds=time.time()-v['started']) for k,v in active.items()];snapshot=dict(status=status,supervisor_pid=os.getpid(),updated_unix=time.time(),elapsed_seconds=time.time()-started,counts=counts,total_tasks=len(D),running=running,peak_project_rss_gib=peak,project_rss_gib=total/G,system_available_gib=psutil.virtual_memory().available/G,output=str(O),resource_limits=C,os_cgroup=cgroup_info(),excluded_tasks={'formal_paper_tables':'SKIPPED','formal_paper_figures':'SKIPPED','2SFCA':'SKIPPED'},message=message,tasks=state);js(L/'state.json',snapshot)
 def abort_owned(reason):
  for k,v in active.items():
   try:v['proc'].resume();v['proc'].terminate()
   except psutil.Error:pass
   state[k].update(status='FAILED',reason=reason,resource_or_interruption=True)
  for k,v in active.items():
   try:v['proc'].wait(15)
   except psutil.TimeoutExpired:v['proc'].kill();v['proc'].wait()
   v['handle'].close()
  active.clear()
 try:
  while True:
   if stop:abort_owned('Supervisor stopped; original inputs untouched');save('INTERRUPTED');return 1
   for k in list(active):
    v=active[k];p=v['proc'];v['peak']=max(v['peak'],rss(p)/G)
    if not p.is_running() or p.status()==psutil.STATUS_ZOMBIE:
     rc=p.wait();v['handle'].close();f=L/'receipts'/(k+'.json');r=json.loads(f.read_text()) if f.exists() else dict(status='FAILED',reason='worker exited without a receipt')
     if rc==0 and verify_receipt(r):state[k].update(status='SUCCESS',receipt=str(f),fingerprint=r['fingerprint'])
     else:state[k].update(status='BLOCKED' if rc==3 else 'FAILED',reason=r.get('reason','worker exit '+str(rc)),block_type='method_or_input' if rc==3 else 'exception')
     state[k].update(seconds=time.time()-v['started'],peak_worker_rss_gib=v['peak'],returncode=rc);del active[k];print(k,state[k]['status'],flush=True)
   for k in D:
    if k not in selected:continue
    if state[k]['status']=='BLOCKED' and state[k].get('block_type')=='dependency' and all(state[d]['status']=='SUCCESS' for d in D[k]):state[k].update(status='PENDING')
    if state[k]['status']=='PENDING' and any(state[d]['status'] in ['FAILED','BLOCKED'] for d in D[k]):state[k].update(status='BLOCKED',block_type='dependency',reason='Unsuccessful dependencies: '+','.join(d for d in D[k] if state[d]['status'] in ['FAILED','BLOCKED']))
   total=rss(psutil.Process())/G;available=psutil.virtual_memory().available/G;now=time.monotonic();sw=psutil.swap_memory();rate=((sw.sin-swaplast.sin)+(sw.sout-swaplast.sout))/max(now-lasttime,.01);swapwindow.append((now,rate));swapwindow=[x for x in swapwindow if now-x[0]<=C['sustained_swap_seconds']];swaplast=sw;lasttime=now;sustained=len(swapwindow)>5 and now-swapwindow[0][0]>=C['sustained_swap_seconds']-5 and all(v>C['sustained_swap_bytes_per_second'] for _,v in swapwindow)
   if available<C['reserve_gib'] or total>=C['budget_gib']-.5 or any(v['peak']>C['worker_rss_gib'] for v in active.values()):abort_owned('Memory reserve or per-worker/project RSS guard');save('RESOURCE_STOP');return 1
   pressure=sustained or available<C['reserve_gib']+12 or total>=C['soft_gib']
   # Swap pressure stops admission; existing tasks finish to an atomic checkpoint and release memory.
   suspend=available<C['reserve_gib']+12
   for v in active.values():
    if suspend and not v['paused']:v['proc'].suspend();v['paused']=True
    elif not suspend and v['paused']:v['proc'].resume();v['paused']=False
   ready=[k for k in D if k in selected and state[k]['status']=='PENDING' and all(state[d]['status']=='SUCCESS' for d in D[k])]
   while ready and len(active)<C['workers'] and not pressure and available>=C['reserve_gib']+12*(len(active)+1):
    k=ready.pop(0);finger=fingerprint(k,state);f=L/'receipts'/(k+'.json')
    if f.exists():
     hist=L/'receipt_history';hist.mkdir(exist_ok=True);f.replace(hist/(k+'_'+str(time.time_ns())+'.json'))
    h=(L/(k+'.log')).open('a');h.write('\nSTART '+time.strftime('%Y-%m-%d %H:%M:%S %z')+'\n');h.flush();p=psutil.Popen([sys.executable,'-u',str(ROOT/'worker.py'),k,str(f),finger],stdout=h,stderr=subprocess.STDOUT,cwd=ROOT,env=os.environ.copy(),preexec_fn=limits);active[k]=dict(proc=p,handle=h,started=time.time(),peak=0,paused=False);state[k].update(status='RUNNING',pid=p.pid,fingerprint=finger,attempts=state[k].get('attempts',0)+1);print('START',k,p.pid,flush=True)
   save('RESOURCE_WAIT' if pressure else 'RUNNING','Sustained swap or memory pressure; no new work' if pressure else '')
   if not active and not any(state[k]['status']=='PENDING' for k in selected):break
   if not active and not ready and any(state[k]['status']=='PENDING' for k in selected):
    if not pressure and available>=C['reserve_gib']+12:raise RuntimeError('Unresolvable dependency graph')
   time.sleep(3)
  save('COMPLETE' if all(state[k]['status']=='SUCCESS' for k in D) else 'FINISHED_WITH_ISSUES' if selected==set(D) else 'PARTIAL');subprocess.run([sys.executable,str(ROOT/'final_report.py')],cwd=ROOT,check=True);return 0
 except BaseException:
  traceback.print_exc();abort_owned('Supervisor exception; see pipeline.log');save('SUPERVISOR_FAILED');return 1
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('command',choices=['run','resume','retry-failed','status','seal-preflight']);a.add_argument('--task');q=a.parse_args()
 if q.command=='status':brief()
 elif q.command=='seal-preflight':seal()
 else:sys.exit(run(q))
