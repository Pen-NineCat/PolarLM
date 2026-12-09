# PE9：新留出候选的元数据核验（未锁定）

按 [PE9 候选方案 §5](PE9_同起点冻结解冻方案.md#5-全新留出候选与锁定准入)，只查公开版本、schema、来源和权利说明；没有请求评论正文、标签行、预测或榜单，也没有下载快照。以下均非已批准的正式面板。

## 首选待核验：Steam Dataset 2025 v1.0.0

- [Zenodo 版本 DOI](https://doi.org/10.5281/zenodo.17266923)与[归档元数据](https://zenodo.org/api/records/17266923)标出固定版本、2025 年 9 月数据库快照，发布者报告 **1,048,148 条混合语言评论**。所列 CSV ZIP 为 **320,368,878 字节**，发布者 MD5 `d56d18cc77e08b4ffc8ce84952b7319b`。[发布 schema](https://github.com/vintagedon/steam-dataset-2025/blob/cc34e2175dda53c46d84e99e2bfe7ea1f2085be5/work-logs/11-packaging-the-release/schema_analysis_report.md#reviews)／[导出代码](https://github.com/vintagedon/steam-dataset-2025/blob/cc34e2175dda53c46d84e99e2bfe7ea1f2085be5/work-logs/11-packaging-the-release/02-generate-csv-package.py)给出 `recommendationid`、`language`、`review_text`、布尔 `voted_up` 的字段证据，尚未校验实际成员字节、字段和值域。`voted_up` 是推荐与否，不是「有用票数」。
- [发布者后续更正](https://github.com/vintagedon/steam-dataset-2025/blob/cc34e2175dda53c46d84e99e2bfe7ea1f2085be5/docs/release-1.0.1/known-limitations.md#review-corpus-is-a-bounded-sample-not-a-complete-history)说明评论是逐应用的默认有用度排序首页、有上限，不是完整历史或全站随机样本。即使能用，外部结果也只针对这份快照的抽样框。实时 [Steamworks API](https://partner.steamgames.com/doc/webapi/IUserReviewsService#GetAppReviews) 不能代替固定可复核的快照。
- **许可仍未落实。** [发布者法律说明](https://github.com/vintagedon/steam-dataset-2025/blob/cc34e2175dda53c46d84e99e2bfe7ea1f2085be5/README.md#️-license--legal)把 CC BY 4.0 标注限定于编纂及衍生部分，Steam 原始内容仍受平台条款约束。需另确认正文取得、受控留存与推理的许可范围，不能把公开下载或 [Steam API 条款](https://steamcommunity.com/dev/apiterms) 当成对快照正文的使用授权。尚不知道原标英文、有效布尔推荐标签及无损唯一 ID 的实际每类分母是否各够 **4,000** 条。

不优先用两个派生来源：一个 [Kaggle 大档案](https://www.kaggle.com/api/v1/datasets/view/sergiodelcarpio/steam-reviews)体积约 28.8 GB，作者不主张评论正文权利；一个 [Hugging Face 英文衍生版](https://huggingface.co/datasets/SebastianHops/steam-reviews-english/tree/b5b20bc4af01fdb5531983e36b3a1b7b52f03b45) 的[默认版本 schema](https://datasets-server.huggingface.co/info?dataset=SebastianHops%2Fsteam-reviews-english) 把 ID 与标签报告为浮点型，许可与原始类型未经证实。检索系统曾自动附带这个衍生版的预览片段，未主动获取或使用，故不把它当确认留出；保管方还需独立确认拟选 Zenodo 队列未因其他访问而揭盲。

## 派生候选与替代路线（仅元数据）

| 候选 | 已核实的适配点 | 为什么还不能锁定 |
|---|---|---|
| **EmpatheticDialogues v1.0** | [论文](https://doi.org/10.18653/v1/P19-1534)报告 24,850 段对话，受试者用自己的话描述亲历情境；[版本固定的 ParlAI 构建脚本](https://github.com/facebookresearch/ParlAI/blob/9d991a24ea2437f1f1b29b46008e7db324cab3e8/parlai/tasks/empathetic_dialogues/build.py)登记发布包 SHA-256 `56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d`；[数据集许可元数据](https://huggingface.co/api/datasets/facebook/empathetic_dialogues)列 CC BY-NC 4.0。 | 最合适的替代待核验候选，但任务是**叙事中的体验效价**，不是用户推荐。须确认本用途符合非商业条件，另锁情绪→两类的标签映射和「每个情境只取一次 prompt」；近似类别均衡不能证明每类实际合格条数超过 4,000。工具曾自动返回数据卡自带示例，没有主动访问行接口或用示例决定候选；保管方须审查该暴露有无触及拟定面板。 |
| **EmoWOZ 1.0.0** | [官方归档](https://doi.org/10.5281/zenodo.6506504)标英文、CC BY-NC 4.0 及研究用途；[论文表 4](https://aclanthology.org/2022.lrec-1.436.pdf)报告满意 17,532、失望 5,117 个人工标注用户轮。 | 负类的大部分、正类的小部分分别来自不同对话来源；标签与采集子域高度缠结。按同一子域、按独立对话口径，未建立每类 4,000 的资格，不用重复轮次凑数。 |
| **DynaSent Round 2** | [作者 datasheet](https://github.com/cgpotts/dynasent/blob/707b6208978bfe7ff251a0c3263c9f0552c27b48/dynasent_datasheet.md)说明由众包作者写句，发行 II 含挑战模型诱导。 | 多数有 Yelp 句作写作提示，和既有 Yelp 来源不够独立；不能用 R2 全体计数证明无提示小子集够用。排除为本轮确认面板。 |
| **NHS Choices 患者反馈** | [英国政府数据目录](https://www.data.gov.uk/dataset/73740ffe-cecb-4cba-afb9-51ea996187a1/england-nhs-nhschoices-organisations-hospitals-patient-comments)标 OGL v3；[发布者条款](https://www.nhs.uk/our-policies/terms-and-conditions/)说明部分内容再使用范围。 | 目录的网页存档是浮动捕获，未建立固定去识别版本及逐条推荐标签；医院聚合星级不能贴给每篇评论。患者文本还需额外核查个人数据限制。 |

如果正式改用 EmpatheticDialogues，可先在**不看评论行**的条件下锁定：只用每个独立来源情境的人工 `prompt`，不用对话回复；用发布版 `context` 按预先公布的保守情绪表转二类，排除其余类别；由保管方报告审核后的实际分母并按稳定键选样。此处不改 PE9 原方案，也不默认授权该候选。

## 继续条件

由不接触模型结果的保管方、在取得相应许可后核对固定快照的包和使用成员 SHA-256、字段和 ID 唯一性、英文及两类的合格分母，再沿原固定哈希规则选样；在训练、选模与阈值流程外控制正文、逐条标签和评估结果的访问。向研究侧只交合规结论、分母、样本及标签承诺摘要。公开盐不是加密，不能以可复算承诺代替访问隔离。不能确认权限、样本量或未揭盲资格，就另选未使用且权利清楚的来源，不用 PE7 已揭盲的样本顶替。

**默认与 PE8 分开。** 若日后明确要求共用，两套完整协议、样本和所有待评模型必须在首次揭盲前锁定，再统一释放；共用面板不能算两次独立验证。这里没有锁定面板，也不构成正式训练或揭盲授权。
