
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import json,math,zipfile,xml.etree.ElementTree as E,sys
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'stage_20261125_v1'
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def col(c):
 s='';c+=1
 while c:c,r=divmod(c-1,26);s=chr(65+r)+s
 return s
checks=[]
for folder in sorted(P.iterdir()):
 if not folder.is_dir() or not (folder/'table_payload.json').exists():continue
 payload=json.loads((folder/'table_payload.json').read_text(encoding='utf-8'));file=folder/(folder.name+'.xlsx')
 with zipfile.ZipFile(file) as z:
  assert z.testzip() is None;root=E.fromstring(z.read('xl/worksheets/sheet1.xml'));cells={c.attrib['r']:c for c in root.findall('.//s:sheetData/s:row/s:c',NS)};strings=[]
  if 'xl/sharedStrings.xml' in z.namelist():strings=[''.join(e.itertext()) for e in E.fromstring(z.read('xl/sharedStrings.xml'))]
  def read(addr):
   c=cells.get(addr)
   if c is None:return None
   if c.get('t')=='inlineStr':return ''.join(c.find('s:is',NS).itertext())
   v=c.find('s:v',NS)
   if v is None:return None
   if c.get('t')=='s':return strings[int(v.text)]
   if c.get('t')=='str':return v.text
   if c.get('t')=='e':raise RuntimeError('Excel error at '+addr)
   return float(v.text)
  n=0
  for r,row in enumerate(payload['matrix']):
   for c,expected in enumerate(row):
    actual=read(col(c)+str(r+4))
    if expected is None:assert actual in (None,''),(folder.name,r,c,actual)
    elif isinstance(expected,(int,float)):assert isinstance(actual,(int,float)) and math.isclose(actual,expected,rel_tol=1e-14,abs_tol=1e-14),(folder.name,r,c,actual,expected)
    else:assert actual==expected,(folder.name,r,c,actual,expected)
    n+=1
  assert read('A2')==payload['version_note'];assert read('A'+str(len(payload['matrix'])+5))==payload['note']
  actual_merges={m.attrib['ref'] for m in root.findall('.//s:mergeCell',NS)};required={f'{col(b)}{a+4}:{col(d)}{c+4}' for a,b,c,d in payload['merges']};assert required<=actual_merges
 checks.append(dict(table=folder.name,cells_checked=n,numeric_precision='1e-14 relative/absolute tolerance',merged_layout_preserved=True,version_note_verified=True,errors=[]))
assert len(checks)==6
report=dict(status='PASS',tables=checks,scope='Every saved XLSX body cell, numerical precision, header merges, version and methodological footnotes; artifact preview visual review separate.')
(P/'xlsx_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report))
