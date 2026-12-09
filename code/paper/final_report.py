
# Resolve portable paths from the repository root.
import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_root = next(p for p in _RepoPath(__file__).resolve().parents if (p / 'repo_paths.py').is_file())
_repo_sys.path.insert(0, str(_repo_root))
from repo_paths import repository_path
from common import *
import collections,sys
def main():
 state=json.loads((O/'logs/state.json').read_text());tasks=state['tasks'];counts=collections.Counter(v['status'] for v in tasks.values());problems=[dict(task=k,**v) for k,v in tasks.items() if v['status'] in ['FAILED','BLOCKED']];csvout(O/'00_manifest/task_status_all.csv',[dict(task=k,**{a:v.get(a) for a in ['status','reason','block_type','seconds','peak_worker_rss_gib','attempts','fingerprint']}) for k,v in tasks.items()]);js(O/'audit/failed_blocked_tasks.json',problems);modelrows=[];manifest=[];notes=[]
 for task,v in tasks.items():
  if task.startswith('model_') and v['status']=='SUCCESS':
   _,kind,index=task.split('_');p=O/('07_development_associations' if kind=='development' else '08_health_associations')/kind/f'model_{index}_R05km/updated_R05km_model_summary.csv';df=read(p);df['source_task']=task;modelrows.append(df)
 if modelrows:
  df=pd.concat(modelrows,ignore_index=True);csvout(O/'10_figure_data/GAM_statistics_R05km.csv',df);csvout(O/'08_health_associations/health_GAM_statistics_R05km.csv',df[df.Analysis_Group=='Health']);csvout(O/'07_development_associations/development_GAM_statistics_R05km.csv',df[df.Analysis_Group=='Development'])
  partial=df[df.Bootstrap_Successful<df.Bootstrap_Requested]
  if len(partial):notes.append('Some model bootstrap fits failed; original requested300 and successful counts retained, no unapproved refits or changed lambdas.')
 dev=O/'01_reference_data/model_inputs/development/prepared_country_data.csv'
 if dev.exists():
  dd=read(dev);pars={}
  for k in 'HML':
   name=long_name(k);x=np.log1p(dd[name].to_numpy(float));mu=float(x.mean());sd=float(x.std(ddof=0));np.testing.assert_allclose(dd[name+'_Z'],(x-mu)/sd,rtol=1e-11,atol=1e-11);pars[k]=dict(n_country_reference=len(x),log1p_mean=mu,log1p_std_population=sd,weighting='equal country; before development-variable complete-case filtering')
  js(O/'01_reference_data/model_inputs/development/national_HML_Z_parameters_R05km.json',pars)
 if (O/'01_reference_data/settlement_coverage_R05km.csv').exists():
  cv=read(O/'01_reference_data/settlement_coverage_R05km.csv');missing=float(cv.missing_population.sum());js(O/'audit/settlement_missing_population_summary.json',dict(population_missing=missing,population_total=float(cv.population.sum()),missing_fraction=missing/float(cv.population.sum()),countries_with_missing=cv.loc[cv.missing_population>0,['country_id','missing_cells','missing_population']].to_dict('records'),policy='Unclassified retained in population/accessibility denominators; SDI NoData excluded explicitly, never reassigned to rural'))
  if missing:notes.append('Settlement coverage has explicitly reported unclassified population; inspect coverage report before publication.')
 # Historical values are used only here for comparison, never as updated exposure inputs.
 if (O/'02_accessibility/national_accessibility_wide_R05km.csv').exists():
  legacy=A/'reference_data/数据/数据来源/global_national_accessibility_combined(no grass).csv';new=national();old=read(legacy);col={k.lower():k for k in old.columns};name=col['country'];typ=col.get('type',col.get('facility_type'));value=col.get('value',col.get('national_weighted_access'));old['key']=old[name].map(norm);comp=[]
  for _,row in new.iterrows():
   for k,label in zip('HML',['High_Intensity_Sports','Medium_Intensity_Sports','Low_Intensity_Sports']):
    vv=pd.to_numeric(old.loc[(old['key']==norm(row.country))&(old[typ]==label),value],errors='coerce').dropna().unique()
    if len(vv)==1:comp.append(dict(country_id=row.country_id,country=row.country,intensity=k,legacy_value=float(vv[0]),updated_value=float(row[k]),difference=float(row[k]-vv[0]),relative_change=float(row[k]/vv[0]-1) if vv[0]!=0 else np.nan,legacy_source=str(legacy)))
  csvout(O/'audit/legacy_updated_HML_comparison_R05km.csv',comp)
 js(O/'audit/resource_report.json',{k:state.get(k) for k in ['elapsed_seconds','peak_project_rss_gib','system_available_gib','resource_limits','os_cgroup']});formal=[str(p) for d in ['11_paper_tables','12_paper_figures'] for p in (O/d).rglob('*') if p.is_file()];assert not formal,'Formal paper files must remain empty'
 integrity=dict(all_tasks_success=counts['SUCCESS']==len(tasks),task_counts=dict(counts),expected_tasks=len(tasks),failures=len([p for p in problems if p['status']=='FAILED']),blocked=len([p for p in problems if p['status']=='BLOCKED']),formal_paper_tables_created=False,formal_figures_created=False,radius_baseline_m=5000,no_2sfca_recomputed=True,sources=state.get('resource_limits',{}),review_notes=notes)
 js(O/'audit/data_integrity_report.json',integrity);report=['# 新版5 km研究数据更新运行报告','',f"任务状态：{dict(counts)}。完整数据可用性以各模块SUCCESS及审查说明为准。",'所有旧数据、多半径及敏感性结果只读复用；5km参数全精度加载，未重跑2SFCA。未生成正式论文表格、图像或修改稿件。','## 方法与数据接口','原始人口网格和敏感性统一掩膜为统计权威。原城乡分类以类别最近像元映射到人口中心；只在唯一匹配原城市边界内补缺，沿用原夜光尺度、双线性重采样、0.1/500、log1p、三类MultiOtsu、100像元和33/67备用阈值。现存分类不随新版可达性改变；冲突或缺失均保留审计。','SDI保留国家×城乡×强度正可达性参考、P95且cap>=0.01、等单位像元基准及城市重复；最终分类沿用first-city。新人口网格代替旧0.009度可达性网格，是显式数据接口适配，不声称逐位等价。CSDI按原锚定公式使三强度SDI均为1时指数为1；SDI-PCA拟合与锚定合成的不同变换角色分别记录。','Gini复用已有国家HML及新版权重组合，分组按国家等权。人口分位组沿用3000箱人口加权直方图。GAM只从新版暴露接口读取数据，原预处理、DevelopmentPC1参考样本、年份、样条、lambda、CV及300次Bootstrap函数保持不变；CPHI为固定2021健康数据构建结果，源代码与原始健康来源已归档，未因SEOA更新改变健康结局。','## 审查说明',*notes,'代表国家保留原人工24国作为候选，列出新组合覆盖不足，未擅自替换人工选择。中国/台湾范围仅以实际像元、设施和边界检查为据；发展健康标签不能证明子区域覆盖，见china_spatial_scope审计。','## 资源与续算',f"本轮调度耗时{state.get('elapsed_seconds',0):.1f}s；峰值项目RSS {state.get('peak_project_rss_gib',0):.3f}GiB。user systemd MemoryMax32GiB/MemoryHigh24GiB、CPUQuota200%，最多2工作进程，线程1，单worker地址空间15GiB及RSS12GiB监控。全系统可用内存128GiB保留；持续Swap压力暂停新任务。RSS与cgroup内存含义不同，二者均记录。",'失败/阻塞清单见audit/failed_blocked_tasks.json；完整任务状态见00_manifest/task_status_all.csv。独立任务不因另一模块失败而停止。','`python run_pipeline.py status` 查询；`resume`复用验证完成的结果；`retry-failed`显式重试失败/阻塞任务；`run --task sdi`只运行该任务组和依赖。后台通过用户systemd启动，user linger已开启，SSH和Codex关闭不会停止。服务器重启后按README重新调用启动命令，已完成任务不重算。','## 后续调用','00_manifest/research_data_file_manifest.csv列出数据文件；10_figure_data/GAM_statistics_R05km.csv及各模型目录保存曲线、置信区间、导数和散点；各空间统计均带尺度、有效人口、分母和版本。11_paper_tables、12_paper_figures保持空目录，须审核后另行生成。']
 (O/'report.md').write_text('\n\n'.join(report),encoding='utf-8')
 for p in sorted(O.rglob('*')):
  if not p.is_file() or 'logs' in p.relative_to(O).parts or '.partial' in p.name or p==O/'00_manifest/research_data_file_manifest.csv':continue
  manifest.append(dict(path=str(p),relative_path=p.relative_to(O).as_posix(),bytes=p.stat().st_size,sha256=sha(p) if p.stat().st_size<20*1024**2 else '',role='research data, not formal paper table/figure'))
 csvout(O/'00_manifest/research_data_file_manifest.csv',manifest)
 print(json.dumps(integrity,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
