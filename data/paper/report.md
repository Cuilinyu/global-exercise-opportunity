# 新版5 km研究数据更新运行报告



任务状态：{'SUCCESS': 602}。完整数据可用性以各模块SUCCESS及审查说明为准。

所有旧数据、多半径及敏感性结果只读复用；5km参数全精度加载，未重跑2SFCA。未生成正式论文表格、图像或修改稿件。

## 方法与数据接口

原始人口网格和敏感性统一掩膜为统计权威。原城乡分类以类别最近像元映射到人口中心；只在唯一匹配原城市边界内补缺，沿用原夜光尺度、双线性重采样、0.1/500、log1p、三类MultiOtsu、100像元和33/67备用阈值。现存分类不随新版可达性改变；冲突或缺失均保留审计。

SDI保留国家×城乡×强度正可达性参考、P95且cap>=0.01、等单位像元基准及城市重复；最终分类沿用first-city。新人口网格代替旧0.009度可达性网格，是显式数据接口适配，不声称逐位等价。CSDI按原锚定公式使三强度SDI均为1时指数为1；SDI-PCA拟合与锚定合成的不同变换角色分别记录。

Gini复用已有国家HML及新版权重组合，分组按国家等权。人口分位组沿用3000箱人口加权直方图。GAM只从新版暴露接口读取数据，原预处理、DevelopmentPC1参考样本、年份、样条、lambda、CV及300次Bootstrap函数保持不变；CPHI为固定2021健康数据构建结果，源代码与原始健康来源已归档，未因SEOA更新改变健康结局。

## 审查说明

Settlement coverage has explicitly reported unclassified population; inspect coverage report before publication.

代表国家保留原人工24国作为候选，列出新组合覆盖不足，未擅自替换人工选择。中国/台湾范围仅以实际像元、设施和边界检查为据；发展健康标签不能证明子区域覆盖，见china_spatial_scope审计。

## 资源与续算

本轮调度耗时3412.7s；峰值项目RSS 3.890GiB。user systemd MemoryMax32GiB/MemoryHigh24GiB、CPUQuota200%，最多2工作进程，线程1，单worker地址空间15GiB及RSS12GiB监控。全系统可用内存128GiB保留；持续Swap压力暂停新任务。RSS与cgroup内存含义不同，二者均记录。

失败/阻塞清单见audit/failed_blocked_tasks.json；完整任务状态见00_manifest/task_status_all.csv。独立任务不因另一模块失败而停止。

`python run_pipeline.py status` 查询；`resume`复用验证完成的结果；`retry-failed`显式重试失败/阻塞任务；`run --task sdi`只运行该任务组和依赖。后台通过用户systemd启动，user linger已开启，SSH和Codex关闭不会停止。服务器重启后按README重新调用启动命令，已完成任务不重算。

## 后续调用

00_manifest/research_data_file_manifest.csv列出数据文件；10_figure_data/GAM_statistics_R05km.csv及各模型目录保存曲线、置信区间、导数和散点；各空间统计均带尺度、有效人口、分母和版本。11_paper_tables、12_paper_figures保持空目录，须审核后另行生成。