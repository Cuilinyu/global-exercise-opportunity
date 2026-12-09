import sys
sys.argv=['verify','--only','preflight']
import run_extension as e
import numpy as np,pandas as pd
e.OUT=e.OUT/'validation_baseline';e.OUT.mkdir(exist_ok=True)
w=e.setup(5,'shared');p=w/'02_accessibility/national_accessibility_wide_R05km.csv';p.parent.mkdir(exist_ok=True)
if not p.exists():p.symlink_to(e.BASE/'02_accessibility/national_accessibility_wide_R05km.csv')
e.state['access_shared_5']={'status':'SUCCESS'}
e.health(5,'shared','cphi',0)
rel='08_health_associations/cphi/model_0_R05km/updated_R05km_model_summary.csv'
a=pd.read_csv(w/rel);b=pd.read_csv(e.BASE/rel)
for col in ['N','R2','CV_R2','P_Exposure','EDF_Exposure']:
 np.testing.assert_allclose(a[col],b[col],rtol=1e-9,atol=1e-11)
e.c.js(e.OUT/'reproduction.json',{'status':'SUCCESS','model':'5km CPHI CSEOA','matched':['N','R2','CV_R2','P_Exposure','EDF_Exposure'],'frozen_samples':True})
print('BASELINE REPRODUCTION PASSED')
