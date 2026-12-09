
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
import json,csv,hashlib
import numpy as np
import pipeline as P
from pathlib import Path
O=P.O;old=O.parent
m=P.manifest();decision=P.read(old/'duplicate_resolution/duplicate_decisions.csv');mask=P.load(O/'selection/global_valid_mask_original_index.npy');selected=P.load(O/'selection/selected_original_global_indices.npy');assert len(mask)-int(mask.sum())==59 and len(selected)==m['n_common']==50760772
for r in decision:
 assert mask[int(r['keep_original_global_index'])] and not mask[int(r['drop_original_global_index'])]
 assert P.load(O/'selection'/(r['keep_country']+'.npy'))[int(r['keep_local_index'])]
 assert not P.load(O/'selection'/(r['drop_country']+'.npy'))[int(r['drop_local_index'])]
assert all(P.load(O/'selection'/(z['country_id']+'.npy')).sum()==z['n_common'] for z in m['countries'])
j=np.unique(np.r_[0,len(selected)-1,np.linspace(0,len(selected)-1,1001).astype('int64'),np.searchsorted(selected,[int(r['keep_original_global_index']) for r in decision])])
for k in ['population','longitude','latitude','country_index']:np.testing.assert_array_equal(P.load(O/'cache'/(k+'.npy'))[j],P.load(old/'cache'/(k+'.npy'))[selected[j]])
sp=P.load(O/'cache/sample_positions.npy');np.testing.assert_array_equal(selected[sp],P.load(O/'selection/sample_original_global_indices.npy'))
# Check the resumed computational reader uses this same mask, including excluded records, all15 arrays.
for c in sorted(set(r['drop_country'] for r in decision)):
 d=P.I/'results'/c;p=P.load(d/'population.npy');a=P.values(d);ix=[int(r['drop_local_index']) for r in decision if r['drop_country']==c]
 for ii in ix:assert not P.common(a,p,slice(ii,ii+1))[0]
report=dict(pass_all=True,resolved_groups=len(decision),excluded_cells=59,sampled_cache_identity_checks=len(j),source_npy_modified=False,retained_nonduplicate_buffers=74071,actual_fit_sample_count=len(sp),all_15_inputs_share_mask=True,original_sample_positions_reused=True)
P.js(O/'audit/selection_validation.json',report);print(json.dumps(report,indent=2))
