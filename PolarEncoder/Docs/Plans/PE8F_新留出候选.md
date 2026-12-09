# PE8F 主共同面板候选：ScandiSent 原生英文评论（未密封）

首选 [Språkbanken 发布的 ScandiSent](https://sprakbanken.se/en/resources/scandisent) 原生英文 Trustpilot 子集，非机器翻译版。发布方登记 CC BY 4.0；[作者版本说明](https://github.com/timpal0l/ScandiSent/blob/14088c6b71c5efdc988bb0a3b7592ce3cffc4b1a/README.md)说明实际使用平台星级：1–2 星为负、4–5 星为正，3 星排除；预期每语言 10,000 条、正负各 5,000，英文已按发布方语言识别筛选。保持其自然服务／产品评价标签，比再换情绪叙事更贴近 PE8 的问题。其平台、样本框和标注和两训练源并不相同；并非所有评价总体的随机抽样。

[固定作者提交的档案元数据](https://api.github.com/repos/timpal0l/ScandiSent/contents/ScandiSent.zip?ref=14088c6b71c5efdc988bb0a3b7592ce3cffc4b1a)预期原档 `ScandiSent.zip` 5,412,593 字节、Git blob `9ac64497e8f2413a3daece64ce6bfb8c89783071`（`SHA1("blob " + 字节数 + NUL + 档案字节)`，不是裸档 SHA-1/SHA-256）。[快照与权利核验](../Results/PE8F_ScandiSent_快照与权利核验.md)已确认[档案发布 DOI](https://doi.org/10.23695/kvrz-d087)对应的 ZIP 与作者固定提交字节一致，且目录内有 `ScandiSent/en.csv`；**原评论正文的下游许可范围、成员解析与实际分母仍待核验**。没有打开文本、逐条标签或分数。

若授权保管，先书面核对发布者许可适用的正文、平台来源和隐私条件；只验证固定版本并选原生英语，不把重新抓取、译文或机构聚合标签当作原面板。保管者独立确认本项目没有先看拟用样本或分数，从英文成员的 `text,label` 原记录号（不计表头、零起始）构成稳定键。处理前应固定成员路径、列、许可、版本、完整原档／成员 SHA-256 与严格 CSV 解码规则。对正式确定的抽样框，预定以 `SHA256(UTF-8("PE8-scandisent-en-v1:" + decimal(id)))` 各类取最小 4,000 个，并列按数值 ID，合并按 ID 排序；发布标签只接受 0/1，提前排除确为空白的正文并记录。每类不足 4,000、样本已被项目用来决策、来源或权利无法核验均不放宽，不换盐。指纹绑定有序 `[id,label]`，训练侧仅接收元数据与摘要；最终评估才在单独授权下重建全样本并统一评分。若不采用此候选，另定新协议，不使用 PE7 或 PE9 已揭盲面板替代。
