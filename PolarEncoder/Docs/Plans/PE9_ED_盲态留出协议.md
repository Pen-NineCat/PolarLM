# PE9 正式留出补件：EmpatheticDialogues v1.0 亲历情境（仅非商业）

此补件在获取数据行、拟合正式模型或查看任何 PE9 外部分数之前固定；用户明确接受用英文亲历情境代替 Steam 推荐评论，并确认本次仅非商业研究。依据 [EmpatheticDialogues 发布方许可（CC BY-NC 4.0）](https://github.com/facebookresearch/EmpatheticDialogues/blob/f6352667bb1547ebeac68cd07932597a49f0167d/LICENSE)、[原研究](https://doi.org/10.18653/v1/P19-1534)和[已完成的候选核验](PE9_留出候选元数据核验.md)，该面板测**作者为某种情绪写的亲历情境效价**，不是自发商品评论、推荐判断或原版 32 类情绪基准。与 PE8 分开，不作 PE8 留出。此前元数据检索有工具自动返回数据卡原附例子，未用于项目选择或看模型表现；保管方须审查未发生研究用的行级预览或先行评分。许可所涵盖的数据使用范围按非商业锁定；不分发样本文字、个体标签或作者信息。

## 固定数据、格式与资格

- 按 [ParlAI 固定版本构建清单](https://github.com/facebookresearch/ParlAI/blob/9d991a24ea2437f1f1b29b46008e7db324cab3e8/parlai/tasks/empathetic_dialogues/build.py)使用上游 v1.0 `empatheticdialogues.tar.gz`，预登记 SHA-256 `56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d`。允许通过原发布 HTTPS 地址或同一官方镜像取得**完全相同的压缩字节**；不接受重新导出的不同包。只读 `empatheticdialogues/train.csv`、`empatheticdialogues/valid.csv`、`empatheticdialogues/test.csv`（比较正规成员名时可去掉一个无语义 `./` 前缀，要求各恰一个常规非稀疏文件）。这是该**新语料**原版三分区的汇集，仅用于 PE9 留出；其中 “train” 不是本项目训练输入。记录各成员 SHA-256 与表头结构摘要，不打开其他成员。
- 采用[原发布解析](https://github.com/facebookresearch/ParlAI/blob/9d991a24ea2437f1f1b29b46008e7db324cab3e8/parlai/tasks/empathetic_dialogues/agents.py)的物理行分隔与逗号字段（真实标点用 `_comma_` 转回），首四列固定是 `conv_id,utterance_idx,context,prompt`，接受原版总字段数 8 或 9，忽略后续列语义。不把任何后续对话轮次、应答或候选标签加入输入。每个官方 `conv_id` 在同一分区及所有重复轮必须保持同一 `context` 与 `prompt`，并且不能同时在不同分区出现；空、带控制字符或非法字段的 ID、重复轮序、矛盾或损坏结构使锁定失败，不人工挑部分记录凑数。只取每个对话一次；正文资格按发布的原人工情境中的非空 `prompt`；空白情境在取样前排除并计数。不同对话恰好给出同正文不删、不用程序编写的内容过滤作为准入。
- 二分映射固定：**正类 1** = `joyful, content, grateful, proud, excited, hopeful, caring, confident`；**负类 0** = `afraid, terrified, anxious, ashamed, devastated, sad, disappointed, lonely, guilty, disgusted, furious, angry, annoyed`；其余原发布情绪不属于此二分任务，排除并记录总数。选的是原作者分配的情绪，不由当前模型或研究者读句判定。两类各至少 **4,000** 个合格情境，否则不锁定或改变类别集合补足。按发布英语任务视为英语，不再以新语言分类器筛样本；词汇和情绪词可能明显，属于语域限制。

## 抽样、承诺与释放

- 规范键为 `split + ":" + conv_id`，split 只取 `train/valid/test`，ID 保持源字段原值（解析只去物理行尾）。每类排序按 `(SHA256(UTF-8("PE9-ed-v1:" + key)), UTF-8(key))` 从小到大取 4,000；两类合并按 UTF-8 键升序。唯一一次规则，不换盐、不基于预测或词长删换。`sample_id_label_sha256` 为以上顺序 `[key, label]` 序列的规范 JSON SHA-256；JSON Unicode 原字符、无空白、键排序（如有）。统一由原 SST-2 词表编码首 64 token、原 `normalize` 和 PAD/UNK；保留完整情境标签。
- 独立保管执行在不运行训练和评估的代码中完成。原包暂存于保管进程的临时目录；承诺阶段退出清除原包与临时行，只向训练侧交版本、两类合格分母、入选总数、代码、成员与样本/标签摘要、权利与盲态证据摘要，**不保留或打印逐条样本/标签**。处理期间不同时启动正式训练。正式训练程序只接收这些预审核摘要，不能开外部档案。保存原文件散列不限原包路径；将来仅在外部评估明确授权后复取相同 SHA 并独立核验相同样本键与标签，再用全部已锁模型统一评分，之后才释放结果。额外诊断截断、UNK、与拟合源的确切编码重叠只记录，不改变事先锁定面板。大模型语义上的广泛先前接触或评论来源认证无法由摘要证明；此处的盲态限本项目拟合、选模和协议制订未用该队列。
- [正式方法](PE9_同起点冻结解冻方案.md#6-主交互各臂变化和判读)的四臂、十种子、5,688 步、主交互、实际意义界、内部/外部读出与活动率门槛均不改。正式训练授权只在以上资格、盲态及同版本冒烟验收通过后生效：固定累计活跃上限 **18,000 秒**（5 小时），不可动态增加；这是根据既往联合训练与冻结前缀阶段的调度记录留足期间审计及中断余量的行政上限，不是吞吐、能效或完成时间预测。外部评估需要另外批准，训练完成不会自动打开面板。
