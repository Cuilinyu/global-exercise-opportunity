"""One-at-a-time actual module verification before detached scheduling; receipts are reusable."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import os,sys,subprocess,resource,json,time
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent;C=json.loads((ROOT/'config.json').read_text());O=Path(C['output']);(O/'logs/receipts').mkdir(parents=True,exist_ok=True)
def limits():resource.setrlimit(resource.RLIMIT_AS,(15*1024**3,15*1024**3));os.nice(10)
for task in sys.argv[1:]:
 assert psutil.virtual_memory().available>=140*1024**3
 log=(O/'logs'/('preflight_'+task+'.log')).open('a');p=psutil.Popen([sys.executable,'-u',str(ROOT/'worker.py'),task,str(O/'logs/receipts'/(task+'.json')),'preflight'],stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits);peak=0
 while p.is_running() and p.status()!=psutil.STATUS_ZOMBIE:
  rss=sum(z.memory_info().rss for z in [p,*p.children(recursive=True)] if z.is_running());peak=max(peak,rss)
  if rss>12*1024**3 or psutil.virtual_memory().available<128*1024**3:p.terminate();raise MemoryError('Preflight resource guard')
  time.sleep(1)
 rc=p.wait();log.close();print(task,'returncode',rc,'peakRSS_GiB',peak/1024**3,flush=True)
 if rc:print((O/'logs'/('preflight_'+task+'.log')).read_text()[-5000:]);sys.exit(rc)
