"""Server fallback: value-only update of frozen Artifact Tool XLSX layout.

The server does not bundle @oai/artifact-tool. All template styles/merges/widths
are authored and visually checked with Artifact Tool on the workstation.
"""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import xml.etree.ElementTree as E
import zipfile,copy,re,math
NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
def q(s):return '{'+NS+'}'+s
def col(n):
 s='';n+=1
 while n:n,r=divmod(n-1,26);s=chr(65+r)+s
 return s
def render(template,destination,payload):
 with zipfile.ZipFile(template) as z:parts={n:z.read(n) for n in z.namelist()}
 root=E.fromstring(parts['xl/worksheets/sheet1.xml']);data=root.find(q('sheetData'));rows={int(r.attrib['r']):r for r in data};cells={c.attrib['r']:c for r in data for c in r}
 styles=E.fromstring(parts['xl/styles.xml']);xfs=styles.find(q('cellXfs'));nums=styles.find(q('numFmts'))
 if nums is None:nums=E.Element(q('numFmts'),count='0');styles.insert(0,nums)
 format_ids={x.attrib['formatCode']:int(x.attrib['numFmtId']) for x in nums};nextid=max([163]+list(format_ids.values()))+1;style_cache={}
 def write(addr,value,fmt=None):
  nonlocal nextid
  rnum=int(re.search(r'\d+',addr)[0]);row=rows.get(rnum)
  if row is None:row=E.SubElement(data,q('row'),r=str(rnum));rows[rnum]=row
  c=cells.get(addr)
  if c is None:c=E.SubElement(row,q('c'),r=addr);cells[addr]=c
  for child in list(c):c.remove(child)
  c.attrib.pop('t',None)
  if isinstance(value,(int,float)) and not isinstance(value,bool):
   if not math.isfinite(value):raise ValueError('Nonfinite table cell '+addr)
   E.SubElement(c,q('v')).text=repr(value)
  elif value is not None:
   c.set('t','inlineStr');t=E.SubElement(E.SubElement(c,q('is')),q('t'));t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');t.text=str(value)
  if fmt:
   if fmt not in format_ids:E.SubElement(nums,q('numFmt'),numFmtId=str(nextid),formatCode=fmt);format_ids[fmt]=nextid;nextid+=1
   old=int(c.get('s','0'));key=(old,fmt)
   if key not in style_cache:
    style=copy.deepcopy(xfs[old]);style.set('numFmtId',str(format_ids[fmt]));style.set('applyNumberFormat','1');xfs.append(style);style_cache[key]=len(xfs)-1
   c.set('s',str(style_cache[key]))
 write('A1',payload['key'].replace('_',' ')+'. '+payload['title']);write('A2',payload['version_note'])
 for r,row in enumerate(payload['matrix']):
  for c,v in enumerate(row):write(col(c)+str(r+4),v,payload['number_formats'].get(col(c)+str(r+1)))
  if payload['key']=='Supplementary_Table_2':rows[r+4].set('ht',str(max(31,max((len(str(v).split('\n'))*17+9 for v in row if v is not None),default=31))));rows[r+4].set('customHeight','1')
 write('A'+str(len(payload['matrix'])+5),payload['note']);nums.set('count',str(len(nums)));xfs.set('count',str(len(xfs)))
 # Keep all non-value workbook parts verbatim; no styles, widths or merges recreated.
 parts['xl/worksheets/sheet1.xml']=E.tostring(root,encoding='utf-8',xml_declaration=True);parts['xl/styles.xml']=E.tostring(styles,encoding='utf-8',xml_declaration=True)
 destination=Path(destination);tmp=destination.with_name(destination.name+'.partial')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for n,b in parts.items():z.writestr(n,b)
 with zipfile.ZipFile(tmp) as z:
  if z.testzip() is not None:raise RuntimeError('XLSX CRC error')
 tmp.replace(destination)
