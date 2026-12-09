# PE6：同一 Yelp 面板上的符号剂量与端到端对照

比较 [PE5 已训练剂量模型](../Results/PE5_符号剂量内部结果.md) 与 [PE2 官方联合训练的端到端对照](../Results/PE2_PE3_SST2_正式结果.md)。两组都只推理，不重训、不改读出和阈值，不在 Yelp 上选轮次、删样本或挑配置。

## 数据与矩阵

- 外部留出为 [Yelp Review Polarity](https://huggingface.co/datasets/fancyzhx/yelp_polarity) 官方测试分区。固定 [fast.ai 发布档案](https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz)，[TFDS 登记](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/yelp_polarity_reviews.txt)长度 166,373,201 字节、SHA-256 `528f22e286cad085948acbc3bea7e58188416546b0e364d0ae4ca0ce666abe35`。只解码匹配成员 `yelp_review_polarity_csv/test.csv`，38,000 条（19,000 负／19,000 正），原始顺序记录 ID；不读取训练成员。验证全部 checkpoint 与冻结文件后才打开档案解析标签。
- 用原 SST-2 训练词表、不新增 Yelp token。将发布格式中转义的换行替换为空格，沿用 SST-2 normalize、UNK/PAD、每篇前 64 token，保留整篇标签。报告截断、UNK、负／正计数和与 SST-2 实际训练模型输入的精确重合数，不按这些诊断过滤主结果。Yelp 是商家评论，不把此结果当作同分布 SST-2 或完整影评/长文读出的估计。
- 固定剂量族 40 个 checkpoint：种子 `0–9` 的 `k=0/1/2/4` 预定槽位，来自 PE5 的内部最佳轮。端到端族 20 个 checkpoint：同样种子的原 PE2 `MB`（双尾折叠）和 `SB`（双尾保留符号）内部最佳轮；两臂曾分别端到端训练。二者共享部分编码器来源和同一评估面板，不是两份独立实验复验，不对两个效应的差作因果归因。

## 分析

- **两个预先指定的主准确率对比**：剂量族 `k4−k0`，端到端族 `SB−MB`。以十个同种子差做固定面板的双侧 95% 配对 Student $t$ 区间，单位百分点，点态区间分别解读、未作跨主对比的家族校正。严格以 ±0.5 pp 为实用界：整区间高于 +0.5 为实用优势，低于 -0.5 为反向实用优势，完全在界内才称近似等效；其余未定。区间不包含抽样 Yelp 人群或多目标域的方差。
- **预定辅助**：`k1−k0`、`k2−k1`、`k4−k2` 和 `k2−k0` 同样报告配对点态区间，完整列出逐种子剂量序列与严格递增的种子数。解释“`k2` 不比 `k4` 实用劣”要求 `k4−k2` 的双侧区间上界低于 +0.5；解释“端到端 `MB` 追上”同样须 `SB−MB` 上界低于 +0.5，不能只看差值跨零。如所有对照在本域接近多数类 50%，应明示绝对迁移水平，不能将近似等效写成成功迁移。
- **额外指标**：同一不变 argmax（并列取负类），用未做域外校准的正类减负类原始 logits 计算 AUROC（分数并列取平均秩）、NLL、正负类召回和预测为正的比例。AUROC、召回与 NLL 用于区分排序、决策偏移、置信度，不替代主准确率裁决；同时报告对应配对差（描述）。输出逐模型对齐的原始分类 margin，以及唯一公共的样本 ID／标签键；不落盘外部文本。按完整模型提交，暂停后仅重算未提交模型。
