# 国家类型顺序更新

逐国 CSV 的字段顺序已改为 country、high_intensity_class、medium_intensity_class、low_intensity_class、country_label。组合标签统一按高—中—低运动强度排列；原始各等级不变。27 类数量表按新标签同步重算，总计 186 个国家。修改前原件位于 backup_before_HML_order。

Supplementary_Data2_country_types.xlsx 每组仅包含 Country、Type 两列，横向并排三组，每组 62 个国家。按英文国家名排序：先从上至下读左组，再读中组和右组。显示名称仅将下划线替换为空格，未进行其他国家更名。标签中的 L/M/H 表示可达性等级，而标签第一/二/三位对应高/中/低运动强度。

原 L/M/H 分级阈值生成代码仍未定位，本次只调整等级列与组合顺序，不推测或重新划分等级。旧地图和旧正文中的非对称标签可能仍为低—中—高顺序，引用前需同步更新；本次未重新绘图。逐国转换记录见 Supplementary_Data2_label_provenance.csv。
