#!/usr/bin/env python3
"""Scan all continents and write an editable population TIFF manifest (stdlib only)."""
import argparse
import csv
import difflib
import json
from pathlib import Path
import re
import unicodedata

# Resolve relative paths against BASE.
BASE = Path('/mnt/orico2/fyz_zrh/experience_new')
SOURCE_CSV = 'result/accessibility_colour/global_national_accessibility_combined(no grass).csv'
POP_ROOT = 'data/pop_data'
WORK_DIR = 'Codex工作区/CSEOA_country_population'
# Map table continents to population directories; Central America uses North America.
POP_CONTINENT_DIRS = {
    'Africa': 'worldpop_Africa_2022',
    'Asia': 'worldpop_Asia_2022',
    'Europe': 'worldpop_Europe_2022',
    'Central America': 'worldpop_North_America_2022',
    'North America': 'worldpop_North_America_2022',
    'South America': 'worldpop_South_America_2022',
    'Oceania': 'worldpop_Oceania_2022',
}
# Use explicit aliases; do not select files by fuzzy matching.
ALIAS_GROUPS = [
 ['Us','United States','United States of America'],
 ['Germany_Latest','Germany'], ['United_Kingdom','United Kingdom of Great Britain and Northern Ireland'],
 ['Ireland_And_Northern_Ireland','Ireland'],
 ['Bosnia_Herzegovina','Bosnia and Herzegovina'],
 ['Cape_Verde','Cabo Verde'], ['Comores','Comoros'],
 ['Congo_Brazzaville','Congo'],
 ['Congo_Democratic_Republic','Democratic Republic of the Congo'],
 ['Ivory_Coast',"Côte d'Ivoire"], ['Czech_Republic','Czechia'],
 ['East_Timor','Timor-Leste'], ['Macedonia','North Macedonia'],
 ['Russia','Russian Federation'], ['Turkey','Türkiye'],
 ['Iran','Iran (Islamic Republic of)'], ['Laos',"Lao People's Democratic Republic"],
 ['Moldova','Republic of Moldova'], ['North_Korea',"Democratic People's Republic of Korea"],
 ['South_Korea','Republic of Korea'], ['Syria','Syrian Arab Republic'],
 ['Tanzania','United Republic of Tanzania'], ['Vietnam','Viet Nam'],
 ['Bolivia','Bolivia (Plurinational State of)'],
 ['Venezuela','Venezuela (Bolivarian Republic of)'],
 ['Micronesia','Micronesia (Federated States of)'], ['Swaziland','Eswatini'],
 ['Gambia','The Gambia'], ['Bahamas','The Bahamas'], ['Brunei','Brunei Darussalam'],
 ['Netherlands','Netherlands (Kingdom of the)'],
]

def norm(s):
    return re.sub('[^a-z0-9]', '', ''.join(c for c in unicodedata.normalize('NFKD',s).lower()
                                          if not unicodedata.combining(c)))

def read_source(path):
    raw = path.read_bytes()
    for encoding in ('utf-8-sig','gb18030'):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            pass
    else:
        raise ValueError('Cannot decode source CSV')
    reader = csv.DictReader(text.splitlines())
    fields = reader.fieldnames
    if not fields or len(fields) != len(set(fields)):
        raise ValueError('Invalid CSV headers')
    rows = list(reader)
    lookup = {norm(f): f for f in fields}
    roles = {}
    for role, names in dict(country=['country'],continent=['continent'],
                            population=['totalpopulation'],type=['type','facilitytype'],
                            value=['value','nationalweightedaccess']).items():
        found = [lookup[n] for n in names if n in lookup]
        if len(found) != 1:
            raise ValueError(f'Cannot identify {role} column')
        roles[role] = found[0]
    if not rows or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('Empty/malformed source CSV')
    return raw, fields, rows, roles

def roster(rows, roles):
    result = {}
    for r in rows:
        key = (r[roles['continent']],r[roles['country']])
        if not all(key):
            raise ValueError('Blank country/continent')
        pop = r[roles['population']]
        if key in result and result[key] != pop:
            raise ValueError(f'Inconsistent original population: {key}')
        result[key] = pop
    return result

def write_csv(path, fields, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--csv',type=Path)
    p.add_argument('--pop-root',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    source=a.csv or a.base/SOURCE_CSV
    root=a.pop_root or a.base/POP_ROOT
    output=a.output or a.base/WORK_DIR/'country_population_matching.csv'
    if output.exists():
        raise FileExistsError(f'Manifest exists; preserve edits or use another --output: {output}')
    if not root.is_dir():
        raise FileNotFoundError(root)
    _,_,rows,roles=read_source(source)
    countries=roster(rows,roles)
    files=sorted(f.resolve() for f in root.rglob('*') if f.is_file() and f.suffix.lower() in ('.tif','.tiff'))
    index={}
    for f in files:
        # Remove only the trailing three-letter country code (e.g. Algeria_DZA).
        key=norm(re.sub(r'[_ -][A-Z]{3}$','',f.parent.name))
        index.setdefault(key,[]).append(f)
    aliases={norm(n):{norm(x) for x in g} for g in ALIAS_GROUPS for n in g}
    out=[]
    for (continent,country),pop in countries.items():
        key=norm(country)
        candidates=sorted({f for k in aliases.get(key,{key}) for f in index.get(k,[])})
        preferred_dir=POP_CONTINENT_DIRS.get(continent)
        if preferred_dir:
            # Search only the mapped continent directory to avoid duplicate country files.
            candidates=[f for f in candidates
                        if preferred_dir in f.relative_to(root.resolve()).parts[:-1]]
        suggestions=[]
        if not candidates:
            for k in difflib.get_close_matches(key,list(index),n=3,cutoff=0.5):
                suggestions.extend(str(f) for f in index[k]
                                   if not preferred_dir or preferred_dir in f.relative_to(root.resolve()).parts[:-1])
        out.append(dict(Continent=continent,Country=country,Population_tif=str(candidates[0]) if len(candidates)==1 else '',
                        Status='matched' if len(candidates)==1 else ('multiple_candidates' if candidates else 'unmatched'),
                        Candidates=json.dumps([str(f) for f in candidates] or suggestions,ensure_ascii=False),
                        Original_population=pop))
    owners={}
    for r in out:
        if r['Population_tif']:
            owners.setdefault(r['Population_tif'],[]).append(r)
    for group in owners.values():
        if len(group)>1:
            for r in group:
                r['Status']='duplicate_assignment'
                r['Population_tif']=''
    output.parent.mkdir(parents=True,exist_ok=True)
    write_csv(output,list(out[0]),out)
    write_csv(output.with_name(output.stem+'_inventory.csv'),['Population_tif'],[{'Population_tif':str(f)} for f in files])
    bad=[r for r in out if r['Status']!='matched']
    print(f'Countries: {len(out)}; matched: {len(out)-len(bad)}; unresolved: {len(bad)}',flush=True)
    for r in bad:
        print(f"  {r['Continent']} / {r['Country']}: {r['Status']}",flush=True)
    print(f'Manifest: {output}\nFor unresolved rows, fill Population_tif with the exact TIFF path. Suggestions are never auto-selected.')

if __name__=='__main__':
    main()
