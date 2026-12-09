# 新版5 km城乡未分类原因诊断

全部已知缺失像元：65,175；人口：11,032,472.288402。逐国与原coverage一致；主原因互斥且数量/人口之和守恒。

仅定位已知缺失像元；没有重跑全球分类、SDI或2SFCA，没有写入任何正式分类或指标。对命中缺失点的原城市网格进行了局部原算法反事实复现，仅用于诊断。

## 主原因（互斥）

primary_reason,issue_type,n_pixels,population,share_of_all_missing_population
buffer_only_outside_original_admin_coverage,scope_and_grid_interface,65175,11032472.288402231,1.0

## 可修复性

recoverability,n_pixels,population,share_of_all_missing_population
B,23663,4768482.452135273,0.43222247266807906
C,41512,6263989.836266958,0.5677775273319209

A类可验证恢复人口：0.000000；只保存建议标签，尚未应用。B类须先修复/明确网格或边界匹配；C类当前证据不足，保持Unknown。

## 缓冲区实际交集

历史74,130个缓冲区独有点；59个跨国重复剔除后保留74,071。本次缺失集合实际相交65,175点、11,032,472.288402人口。没有删除其他缓冲区人口。

## 原因与限制

primary_reason按“原标签可用→异常范围→仅缓冲区→原网格范围缺失→原分类文件缺失→行政重叠→名称唯一匹配门槛→几何门槛→复现失败→夜光证据不足→其他NoData未填”顺序归因，多重证据保存在reason_tags及legacy_mapping_details。边界为原2SFCA实际使用的未缓冲行政单元并集，不以其他全球显示边界替代。行政匹配数量以原行政文件/单元计，边界线上点单独记录。

implementation_matching_gate及implementation_or_grid_adapter属于适配逻辑检查项，并非直接认定数学方法错误。缓冲区与原行政范围不同、原网格范围/NoData造成空间接口限制。缺灯光/原分类文件属于来源限制。原分类器初始化为1，灯光0不会自动变Unknown；不足100有效灯光或MultiOtsu失败均返回类别，故不能把Unknown归咎于这些分支本身。有效灯光不足时原代码全乡村并非独立证据，本诊断仍要求原网格有效灯光与标签复现才能列A，未据暗光强制填充。

A的反事实恢复要求原类别直接存在，或唯一行政归属、原网格阈值复现与有效对齐夜光；B不是预计一定可恢复人数。原网格0.009度与人口30角秒网格差异由具体映射行列、NoData、范围、变换参数记录证明，未使用任意邻域查找或海岸距离推断。

## 六个重点国家

country_id,primary_reason,recoverability,n_pixels,population
CHN,buffer_only_outside_original_admin_coverage,B,1085,1054018.14599981
CHN,buffer_only_outside_original_admin_coverage,C,929,515404.87517385266
FSM,buffer_only_outside_original_admin_coverage,B,14,1693.0943794697523
FSM,buffer_only_outside_original_admin_coverage,C,21,3371.923341726281
IDN,buffer_only_outside_original_admin_coverage,B,1573,274151.938554437
IDN,buffer_only_outside_original_admin_coverage,C,4604,716467.8096166861
MDV,buffer_only_outside_original_admin_coverage,B,1,377.5007629394531
MDV,buffer_only_outside_original_admin_coverage,C,180,112901.81987875343
MHL,buffer_only_outside_original_admin_coverage,B,2,38.74200248718262
MHL,buffer_only_outside_original_admin_coverage,C,54,3999.290898957214
PHL,buffer_only_outside_original_admin_coverage,B,727,400725.2251618379
PHL,buffer_only_outside_original_admin_coverage,C,1930,941506.3876465649

## 建议与下游

建议先审核A类证据后仅恢复可靠标签；B类须逐类明确单位命名、边界和网格接口政策，禁止扩大最近邻距离；C类保留Unknown。岛国和人口大国是否同因应按重点国家主原因分布比较，不以岛国身份推断。

批准标签修复后，须更新城乡覆盖/人口统计、城乡HML/CSEOA均值与分位组、国家×城乡SDI参考与SDI、全球SDI-PCA/CSDI及其地图和汇总。原始HML/CSEOA及不依赖城乡标签的国家暴露、原国家Gini、国家类型与发展/健康GAM不需因仅修标签重算；若变更人口/研究范围则另行评估，本次未作此类变更。

耗时3092.4s；监控峰值RSS 1.738GiB。单进程/库线程1，进程RSS12GiB保护、服务MemoryHigh24GiB/Max32GiB及系统可用128GiB保护。