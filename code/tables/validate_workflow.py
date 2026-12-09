"""Small-file workflow validation. Fixtures never modify research data."""

# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from pathlib import Path
import json,sys,time,hashlib
import numpy as np,pandas as pd
import table_pipeline as t
root=t.DEFAULT;stage=root/'11_paper_tables/stage_20261125_v1';fixtures=Path(__file__).parent/('validation_'+str(int(time.time())));fixtures.mkdir()
manifest=json.loads((stage/'source_manifest.json').read_text());bad=fixtures/'missing_health_input';changed=fixtures/'changed_settlement_input'
missing='08_health_associations/health_GAM_statistics_R05km.csv';modified='02_accessibility/settlement_accessibility_all_levels_R05km.csv'
for base in [bad,changed]:
 for name in manifest:
  if (base==bad and name==missing) or (base==changed and name==modified):continue
  f=base/name;f.parent.mkdir(parents=True,exist_ok=True);f.symlink_to(root/name)
f=changed/modified;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes((root/modified).read_bytes()+b'\n')
b=t.Build(bad,'fault_isolation_fixture')
for k in t.TABLES:b.one_table(k)
assert b.states['Supplementary_Table_3']['status']=='FAILED'
assert all(b.states[k]['status']=='SUCCESS' for k in t.TABLES if k!='Supplementary_Table_3')
sys.argv=['table_pipeline.py','--source-root',str(changed),'--version','dependency_fixture','--previous',str(stage),'--plan'];t.main()
plan=json.loads((changed/'11_paper_tables/dependency_fixture/refresh_plan.json').read_text());assert set(plan['numerically_affected_tables'])=={'Table_1','Table_2'}
def read(name):return pd.read_csv(root/name)
a=read('02_accessibility/settlement_accessibility_all_levels_R05km.csv');a=a[(a.settlement=='All')&(a.metric=='CSEOA')];continents=a[a.level=='continent'];glob=a[a.level=='global'].iloc[0];np.testing.assert_allclose(continents.effective_population.sum(),glob.effective_population,rtol=1e-12);np.testing.assert_allclose(continents.weighted_sum.sum()/continents.effective_population.sum(),glob['mean'],atol=1e-12)
g=read('04_Gini/national_composite_gini_R05km.csv');gg=read('04_Gini/gini_group_summary_R05km.csv');gv=gg[(gg.level=='global')&(gg.metric=='composite_gini')].value.iloc[0];np.testing.assert_allclose(g.composite_gini.mean(),gv,atol=1e-14);assert len(g)==186
h=read('08_health_associations/health_GAM_statistics_R05km.csv');dev=read('07_development_associations/development_GAM_statistics_R05km.csv');assert len(h)==16 and len(dev)==12 and dev.source_task.nunique()==4;assert (h.Bootstrap_Successful==300).all() and (dev.Bootstrap_Successful==300).all()
report=dict(status='PASS',failure_isolation='One deliberately absent health statistics CSV fails Supplementary Table 3; all five independent tables including later Supplementary Table 4 succeed.',source_change_detection='Changing only settlement accessibility file fingerprint selects Table 1 and Table 2, no health/development/configuration table numeric rebuild.',global_population_and_weighted_mean_reconcile=True,gini_equal_country_mean_reconciles=True,health_models=16,development_models=4,development_terms=12,all_existing_bootstrap_successful=300,fixtures=str(fixtures),no_research_data_modified=True,no_models_refitted=True)
t.dump(stage/'workflow_verification.json',report);print(json.dumps(report))
