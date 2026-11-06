#!/usr/bin/env python3
"""Calculate national CSEOA using country population TIFFs and an editable manifest."""
import argparse
import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
from check_CSEOA_country_population import BASE,SOURCE_CSV,WORK_DIR,read_source,roster,write_csv,norm

# Create a separate results directory for each run; retain the source table.
CSEOA_TIF='result/accessibility_colour/global_regional_statistics/Global_Composite_Accessibility_raw.tif'
TYPE_LABEL='Composite_Accessibility'
BLOCK_SIZE=1024
# Compute estimates wherever valid population exists; report coverage without a 99% cutoff.

def statistics(pop_path, access, block_size):
    import numpy as np
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    numerator=valid_pop=total_pop=0.0
    count=0
    with rasterio.open(pop_path) as pop:
        if pop.crs is None or pop.count!=1:
            raise ValueError('Population TIFF needs explicit CRS and one band')
        if any(v!=1 for v in pop.scales) or any(v!=0 for v in pop.offsets):
            raise ValueError('Decode population scale/offset first')
        # Retain population counts and grid; resample only CSEOA using nearest neighbours.
        with WarpedVRT(access,crs=pop.crs,transform=pop.transform,width=pop.width,height=pop.height,
                       resampling=Resampling.nearest,dtype='float64',nodata=float('nan')) as vrt:
            for y in range(0,pop.height,block_size):
                for x in range(0,pop.width,block_size):
                    win=Window(x,y,min(block_size,pop.width-x),min(block_size,pop.height-y))
                    pv=pop.read(1,window=win,masked=True).astype('float64')
                    eligible=~np.ma.getmaskarray(pv)&np.isfinite(pv.data)&(pv.data>0)
                    total_pop+=float(np.sum(pv.data[eligible],dtype='float64'))
                    if not eligible.any():
                        continue
                    av=vrt.read(1,window=win,masked=True)
                    valid=eligible&~np.ma.getmaskarray(av)&np.isfinite(av.data)
                    numerator+=float(np.sum(av.data[valid]*pv.data[valid],dtype='float64'))
                    valid_pop+=float(np.sum(pv.data[valid],dtype='float64'))
                    count+=int(valid.sum())
    value=numerator/valid_pop if valid_pop>0 else None
    if value is not None and not math.isfinite(value):
        raise ValueError('Nonfinite weighted mean')
    return value,valid_pop,total_pop,count

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--csv',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--composite',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--block-size',type=int,default=BLOCK_SIZE)
    p.add_argument('--replace-existing',action='store_true')
    a=p.parse_args()
    if a.block_size<1:
        p.error('--block-size must be positive')
    source=a.csv or a.base/SOURCE_CSV
    manifest=a.manifest or a.base/WORK_DIR/'country_population_matching.csv'
    composite=a.composite or a.base/CSEOA_TIF
    raw,fields,rows,roles=read_source(source)
    types={norm(TYPE_LABEL),'cseoa','composite','compositeaccessibility','compositesportsaccessibility','compositeseoa'}
    existing=[r for r in rows if norm(r[roles['type']]) in types]
    if existing and not a.replace_existing:
        raise ValueError('Existing composite rows; use --replace-existing to replace in the NEW output only')
    retained=[r for r in rows if norm(r[roles['type']]) not in types]
    countries=roster(retained,roles)
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        matches=list(csv.DictReader(f))
    mapping={}
    assigned={}
    for r in matches:
        key=(r['Continent'],r['Country'])
        if key in mapping:
            raise ValueError(f'Duplicate manifest country: {key}')
        path=Path(r['Population_tif'].strip()) if r['Population_tif'].strip() else None
        if path is not None:
            path=(path if path.is_absolute() else a.base/path).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            if path in assigned:
                raise ValueError(f'TIFF assigned twice: {assigned[path]} / {key}: {path}')
            assigned[path]=key
        mapping[key]=path
    if set(mapping)!=set(countries):
        raise ValueError('Manifest country roster differs from source CSV; rerun matching')
    unresolved=[key for key in countries if mapping[key] is None]
    if unresolved:
        raise ValueError(f'Fill Population_tif in manifest first: {unresolved}')
    import rasterio
    output=a.output_dir or a.base/WORK_DIR/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True,exist_ok=False)
    diagnostics=[]
    new=[]
    with rasterio.open(composite) as access:
        if access.count!=1 or access.crs is None:
            raise ValueError('CSEOA TIFF needs explicit CRS and one band')
        if any(v!=1 for v in access.scales) or any(v!=0 for v in access.offsets):
            raise ValueError('Decode CSEOA scale/offset first')
        for i,((continent,country),original_pop) in enumerate(countries.items(),1):
            d=dict(Continent=continent,Country=country,Population_tif=str(mapping[(continent,country)]),
                   Status='',CSEOA='',Valid_population='',Population_tif_total='',Coverage='',Valid_pixels='',Original_population=original_pop)
            try:
                value,vp,tp,count=statistics(mapping[(continent,country)],access,a.block_size)
                d.update(Status='ok' if value is not None else 'no_valid_population',
                         CSEOA=value if value is not None else '',Valid_population=vp,
                         Population_tif_total=tp,Coverage=vp/tp if tp>0 else 0,Valid_pixels=count)
                row={f:'' for f in fields}
                row.update({roles['continent']:continent,roles['country']:country,roles['population']:original_pop,
                            roles['type']:TYPE_LABEL,roles['value']:f'{value:.6f}' if value is not None else ''})
                new.append(row)
                print(f'[{i}/{len(countries)}] {continent} / {country}: '+
                      (f'CSEOA={value:.6f}; coverage={d["Coverage"]:.2%}' if value is not None else 'NO VALID CSEOA; value left blank'),flush=True)
            except Exception as exc:
                d['Status']=f'error: {exc}'
                print(f'[{i}/{len(countries)}] {country}: {d["Status"]}',flush=True)
            diagnostics.append(d)
            write_csv(output/'national_cseoa_audit.csv',list(diagnostics[0]),diagnostics)
    write_csv(output/'cseoa_rows.csv',fields,new)
    errors=[d for d in diagnostics if d['Status'].startswith('error:')]
    (output/'run_config.json').write_text(json.dumps(dict(source=str(source),manifest=str(manifest),
        composite=str(composite),population_rule='All positive valid pixels in country TIFF; no extra boundary clipping',
        resampling='CSEOA nearest neighbour onto original population grid',output_population='Copied from original CSV',
        missing_cseoa='Excluded from weighted mean; no zero imputation',countries=len(countries)),ensure_ascii=False,indent=2),encoding='utf-8')
    if errors:
        raise RuntimeError(f'{len(errors)} calculation errors; combined CSV not created. See {output}')
    if source.read_bytes()!=raw:
        raise RuntimeError('Source changed during calculation; combined CSV not created')
    target=output/'national_accessibility_with_CSEOA.csv'
    temp=output/'combined.tmp'
    write_csv(temp,fields,retained+new)
    _,check_fields,check_rows,_=read_source(temp)
    if check_fields!=fields or check_rows!=retained+new:
        raise RuntimeError('Output validation failed')
    os.replace(temp,target)
    missing=sum(d['Status']=='no_valid_population' for d in diagnostics)
    print(f'Done: {len(new)-missing} numeric results; {missing} blank CSEOA rows. Original CSV unchanged.\nOutput: {target}',flush=True)

if __name__=='__main__':
    main()
