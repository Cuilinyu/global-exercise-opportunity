# Table1 更新说明

原工作簿已直接更新；修改前备份为 Table1_global_regional_SEOA_SDI_before_bin_merge.xlsx。

Panel A 面积占比由四档改为三档：Bottom_50_pct = 原 Q1 + 原 Q2；Mid_50_75_pct = 原 Q3；Top_25_pct = 原 Q4。原 Q2 为零，因此新 Bottom_50_pct 数值等于原 Q1。全球行原有 NA 保持 NA。阈值 P25=P50，沿用源文件的并列值分配；不宣称全球面积各有固定比例。原始边界归属仍需原生成代码验证。

凝练版为 Table1_continental_condensed.xlsx，仅包含六大洲和指定六指标。Bottom_50_pct 与 Top_25_pct 不必相加等于 100%，因凝练版省略中间档。大洲行继承原命名地区的面积加权聚合覆盖，不是另行验证的完整大陆掩膜。大洲 SDI median 保留 NA，不能用地区中位数加权代替。

独立回读核验：原 Panel A 前七列和 Panel B、Panel C 数值完全保留；新三档非缺失行合计 100%（容差 0.00001 个百分点）；凝练版 42 个数据单元格逐一与原表对应核对一致。逐值更新来源见 table_data_provenance_Table1_updated.csv。旧输出目录的 provenance 代表修改前版本，应以本目录更新记录为准。

## Global 行更新

第 8 行新增 Global：CSEOA Mean=-0.1223482261；Bottom_50_pct=65.3884572768；Top_25_pct=24.9748105721；SDI median=NA；SDI <0.50=91.3417806083%；SDI >1.20=2.0008341164%。均按指标对应有效面积加权，不采用大洲简单平均。可达性分母 37,726,440.93685 km²，SDI 分母 37,115,327.294895 km²。Global 表示现有六大洲分析区域合并；全球范围完整性和不重叠性未独立验证。六大洲行原值保持不变；Global 数值已独立用 23 区域 CSV 重算对照，容差 1e-12。
