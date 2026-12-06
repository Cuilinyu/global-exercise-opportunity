# 表格上游依赖与推荐运行顺序

本文件仅说明未来正式计算的依赖；本阶段未执行下列计算。表号以本次NHB-2.0PDF为准，旧Excel/脚本的Table2、SupplementaryTable3–6名称只保留作历史路径。

## 七张表的依赖

| 新表 | 上游模块与关键产物 | 主要源脚本（original_scripts保留原相对目录） |
|---|---|---|
| Table1 | 新5kmH/M/L逐格值→人口对齐/单位身份→CSEOA参数与逐格综合→人口全球分位/大洲均值；LongNTL→城乡；HML→国家×城乡SDI→SDI-PCA/CSDI→人口阈值占比；新国家HML Gini→综合→等国权大洲/全球 | weight_confirm；intensity_xuanran_tif_sum；continent_country_population_accessibility_tables；urbanrural_accessibility；urbanrural_analysis_map_global；deviation_sum_tif；deviation_index_sum；urban_suburban_rural_accessibility_tables1；gini_picture |
| Table2 | 以上新CSEOA、log1p及缩尾HML、城乡有效人口→GDP2022+补充分组62/124→国家城乡汇总→组内人口加权 | tables1；reclassify；supplement_seven；turkey_settlement_accessibility；edit_table为旧写表桥接 |
| Extended Data Table2 | 新5km国家原始HML均值→ln→各强度minmax→.25/.75分级→HML组合及27理论计数→实际组合→作者选代表国家；另计算原始HML argmax | accessibility_label_stats；prepare_country_labels；旧highest inset仅显示既有计数 |
| Supplementary Table2 | 新国家HML原始均值与国家格网CSEOA均值+原发展/健康协变量→开发及健康GAM→country bootstrap→导数CI→显著连续区间→原尺度反变换 | development_conditions_to_SEO；四个SEO_to_*；公开修正版export_gam_trend_diagnostics |
| Supplementary Table3 | 同上新国家暴露；原2021CPHI、独立健康结局；DevelopmentPC1先于结局筛选→16主模型→N/样本内R²/pooled5foldCV-R²/暴露EDF/P | CPHI构建与四主模型；exporter必须统一FE且禁旧Excel同步 |
| Extended Data Table1 | 原OSM/MET规则、最终137标签表、论文引用 | classification与metadata/final_137_facility_tags.csv，仅核查 |
| Supplementary Table1 | 栅格/统计来源、年份、强度分类文献 | 已存论文表和原始元数据，仅核查 |

## 后续推荐阶段

1. **冻结输入与决策**：确认M01/M02/M03/M04等接口；记录186注册表哈希、5km源指纹、边界/夜光版本、各阶段重复政策。禁止把旧国家暴露表作为新版回退。
2. **NPY读取契约**：由metadata确定半径顺序，只取5000m那一行（当前index2）。H/M/L、population、grid_id、longitude/latitude同步读取，禁止重新排序其中一列；grid_id仅国家内部唯一，全球键必须为(ISO3,grid_id)。
3. **城市网格/城乡桥接**：在确认路线下保留city/unit身份、有效人口和重复关系；若重做原0.009度栅格化，保留原点、像元聚合平均、float32、NoData、mosaic方式及城市内筛选；不能把重采样人口近似为原人口。
4. **全局CSEOA参数**：使用已确认参考集合与抽样方式，保存q_low/high、mean/std、PC1载荷方向/权重/解释率及源哈希。对log1pH/M/L生成综合；所有下游加载同一参数，不分别重新估计或硬编码旧权重。
5. **两条空间统计支路**：一条CSEOA人口全球分位和大洲/城乡均值；另一条按国家×城乡×强度SDI基准、单SDI、SDI-PCA及锚定综合、有效人口阈值比例。分支不能相互替代共同有效掩膜。
6. **国家及类型支路**：H/M/L国家均值与Gini直接来自新5km汇总；国家CSEOA从新综合逐格人口加权；类型ln/minmax/.25/.75；综合Gini用新CSEOA权重组合三强度Gini，再按国家等权汇总。
7. **Table1/2组装**：人口均值和人口比例分别使用对应有效分母；Global从原有效分子分母汇总，不能平均大洲均值；Gini的Global例外是国家等权。Table2用已冻结62/124分组，土耳其只纳入一次。
8. **健康发展支路**：核对2021CPHI192国原健康归一化参考与独立结局年份；复用原协变量，不用新可达性挑模型。Development-PC1在SEOA覆盖的完整发展变量样本上预处理，先于结局完整案例筛选及CV；保留原流程，不改为折内PCA。
9. **GAM主统计及区间**：16主模型与开发模型按原lambda、spline、seed、控制变量拟合；独立输出原始统计。再300次bootstrap导数区间；身体活动不足全部用同一FE模型。
10. **导出和验收**：新版五表只写新结果目录；两张来源表做核查记录。检查组合总数186、国家分组62/124、16模型来源一致、不同尺度不混、bootstrap成功数、输入输出哈希。拟合N或类型组合数可随新有效数据改变，不强行复刻旧N/16组合。

## 四种不同的重复统计口径

- **Gini**：原城市内部重复人口通过multiplicity保留。
- **SDI参考**：旧代码按单位累计正可达性，重叠单元可能重复进入95%缩尾基准。
- **SDI图层拼接**：access=max、zone=first；这与人口求和不同。
- **最终城乡人口汇总**：seen[(region,country)]类作用域去重；不得去除city身份后改成全世界一套去重。

## 尺度契约

- 原始NPY及国家原始H/M/L：m²/person。
- CSEOA：格网log1p、缩尾、人口标准化和PCA所得综合指数，国家均值不再取log。
- Table2 H/M/L：格网log1p和全局缩尾后的分组人口均值。
- 国家GAM H/M/L：ln(1+国家原始H/M/L均值)，不等于Table2的均值变换顺序。
- Fig2插图：单独归一化显示，不能做Table2/GAM输入。
- 国家类型：ln原始国家均值后强度内minmax，与GAM的log1p不同。
- 综合Gini：三强度国家Gini的权重组合，不是Gini(CSEOA)。


2026-11-24补充核查：已找到 select_country_examples.py，24国为显式人工名单；代码断言无重复且覆盖全部旧类型。selected_country_examples.mjs注明目的性选取、非按类型频数抽样。相关payload及provenance已归档；M03现为新版名单复核，不再是原选择脚本缺失。
