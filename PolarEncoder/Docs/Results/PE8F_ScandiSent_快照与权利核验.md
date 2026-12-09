# PE8F：ScandiSent 原生英文候选的快照已核实，权利范围待确认

用户于 2026-12-09 同意核验该候选，达到准入才独立密封；本次不是正式训练或评估授权。此记录只报告公开说明、压缩档案指纹和 ZIP 中央目录。**未打开英文或其他 CSV 成员，未读取评论、标签、逐行 ID 或模型。没有抽样承诺或正式训练批准。**

| 准入项 | 已确认 | 未确认／限制 |
|---|---|---|
| 版本 | [Språkbanken 2024 发布页](https://sprakbanken.se/en/resources/scandisent)链接的原版 ZIP 与[作者固定提交](https://github.com/timpal0l/ScandiSent/blob/14088c6b71c5efdc988bb0a3b7592ce3cffc4b1a/ScandiSent.zip)下载字节相同，5,412,593 字节。成员目录有且只有一个 `ScandiSent/en.csv`，声明解压 3,640,522 字节。 | 未打开成员；成员实际 SHA-256、CSV 编码、解析结构待保管核验。不是译文档案。 |
| 资格和分母 | [作者说明](https://github.com/timpal0l/ScandiSent/blob/14088c6b71c5efdc988bb0a3b7592ce3cffc4b1a/README.md)报告每语言 10,000 条、各 5,000，原标签负 1–2 星、正 4–5 星。 | 5,000／5,000 是发布方声明，不是本项目确认的合格分母。未实施 4,000／4,000 抽样。 |
| 发布方许可 | [发布页](https://sprakbanken.se/en/resources/scandisent)在**原版 ZIP 对应一行**明确标注 CC BY 4.0；不是把代码库许可推及数据。[CC BY 4.0 §§1–2](https://creativecommons.org/licenses/by/4.0/legalcode.en#s2)仅许可授予方有权授予的权利，不覆盖第三方隐私权。 | 未取得关于英语原评论的授权范围说明：发布方是否能将原评论正文（不仅数据集汇编）许可给下游做非商业模型评测，是否附个人数据或更正／删除条件。公开 ZIP 标注是正面证据，不代表已查明全部上游权利。 |
| 平台边界 | [Trustpilot 消费者条款（2026 年 10 月版）](https://corporate.trustpilot.com/legal/for-reviewers/terms-of-use-for-consumers/oct-2026)第 4 节限制无明确许可从平台抓取或挖掘。我们没有抓取 Trustpilot；所取只为两个公开的研究发布端点。 | 不把现行平台条款倒推为 2021 年原采集的违法结论，也不推断它必然禁止对独立研究 ZIP 的再利用。仍需来源方就原评论下游使用范围书面澄清，或提供其他可审查的授权依据。 |
| 盲态 | 此次仅读公开元数据与中央目录；两个原档只在仓库外系统临时目录并在检查后清除。没有使用另一 PE 的外评分数或样本来运行 PE8。 | 在权利范围未澄清前，不解码样本，不签 `rights_reviewed=true`，不生成面板承诺。保持训练和评分都未启动。 |

独立核验还定位到[近同期网页存档的条款副本](https://tostracker.app/document/trustpilot/version/1233576/exhibit)（2021-02-05 捕获、US 版本，未证实适用于原采集时间与地区）。其 §2.1 记录平台取得用户内容许可，§3.5 有下载／数字复制限制及书面协议／强制性法律例外；没有从这一条款推导出语料发布者获得了授予下游权利的许可，也不据此判断采集是否合法。作者公布的 `text,label` 两列不保证匿名；[近同期平台隐私政策](https://corporate.trustpilot.com/legal/for-reviewers/privacy-policy-end-user/sep-2020)也将评论内容及评分纳入可能的个人信息。若继续使用，需核对可适用的处理依据、保管期限和更正／删除流程。

档案 SHA-256（双方一致）`8ce76b8c85e6d3656db481a00e1fe1b2ee31bf4c901bf58510255cfcced1c620`；作者 Git blob SHA-1（不是裸文件 SHA-1）`9ac64497e8f2413a3daece64ce6bfb8c89783071`。

[保管工具](../../polarenc/pe8_scandisent_commitment.py)已通过 10 项合成测试。真实入口目前在网络访问之前拒绝运行（尚未配置已核准的权利、协议和成员指纹）；合成测试不产生真实承诺。

## 下一步

如保留 ScandiSent，先向发布页列出的联系人 `sb-info@svenska.gu.se` 确认下述精确范围（未发送）：

> For the original English `ScandiSent/en.csv` in the public raw archive (DOI 10.23695/kvrz-d087), does the stated CC BY 4.0 license cover third-party reuse of the original review text for offline, noncommercial model evaluation, or only the dataset compilation? Are there any upstream permission, personal-data, or removal requirements applicable to such use? We would not scrape Trustpilot, redistribute text or labels, or publish per-review predictions, only publish aggregate metrics with attribution.

若得到合适证据，再由独立保管者按[候选抽样协议](../Plans/PE8F_新留出候选.md)核对实际资格、生成只含摘要的承诺。如果不能澄清则另选权利条件明确的新面板并事先锁定，不使用已揭盲数据替代。原 [PE8F 训练输入](PE8F_完整训练准备记录.md)保持不变。
