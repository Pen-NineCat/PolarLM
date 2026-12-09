# PE9：英文亲历情境已密封（未评分）

基于 [PE9-ED 盲态协议](../Plans/PE9_ED_盲态留出协议.md) 和用户确认的非商业用途，独立保管过程以发布方 [v1.0 清单](https://github.com/facebookresearch/ParlAI/blob/9d991a24ea2437f1f1b29b46008e7db324cab3e8/parlai/tasks/empathetic_dialogues/build.py)核对官方压缩包 SHA-256。此面板衡量按情绪提示写出的英文亲历情境，不是自发评论、商品推荐或原始 32 类任务。许可为 [CC BY-NC 4.0](https://github.com/facebookresearch/EmpatheticDialogues/blob/f6352667bb1547ebeac68cd07932597a49f0167d/LICENSE)，只在本项目已确认范围内使用。

| 情境资格 | 核验计数 | 按规则锁定 |
|---|---:|---:|
| 负类 | 10,179 | 4,000 |
| 正类 | 6,376 | 4,000 |
| 不在预先标签映射中 | 8,295 | 0 |
| 空白情境 | 0 | 0 |
| 合计 | 24,850 | 8,000 |

官方三分区的对话键互不交叉；每个对话只计一次 `prompt`。先验证列和重复轮一致性，再按已冻结的类内哈希排名取样，未训练、评分、修改映射或查看预测。原包只在独立保管进程的系统临时目录留存，成功后原件与临时目录已清除；项目侧只留聚合计数与摘要，无底层文本、逐条 ID 或标签。两类合格分母、面板与协议摘要经训练侧复核后，已登记训练专用授权；不绑定任何外部评分许可。

- [面板承诺（本地）](../../results/pe9-ed-custody-v1/commitment.json)的规范 JSON 摘要 `55fdff06308e50a2c917c3e6544ff9302683fe53d91d42a293110c6576de8255`。样本键与标签承诺摘要 `d9eb2048d6657297f7bef4a12ed8f854d408a671f04397f3e81e54dac7b4db11`。
- 支持记录：[许可及用户批复](../../results/pe9-ed-custody-v1/permissions_evidence.json)、[资格、分区计数与成员摘要](../../results/pe9-ed-custody-v1/eligibility_evidence.json)、[盲态及原件清理](../../results/pe9-ed-custody-v1/embargo_evidence.json)；[保管程序](../../polarenc/pe9_ed_commitment.py)只交付这些记录。
- [正式训练批准（本地）](../../results/pe9-ed-custody-v1/formal-training-approval.json)规范 JSON 摘要 `5fc183fab7ed593dea908aeb33b86858f1e2adb1e40f6dd0b554916b12b9afd2`，累计活跃预算 **18,000 秒**。后续在得到外部评估授权后，才复取同一摘要原包、重建对齐的样本和标签并评分。
