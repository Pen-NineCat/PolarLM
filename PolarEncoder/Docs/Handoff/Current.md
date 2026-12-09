# PolarEnc 当前交接

## 稳定接口

- [算子与骨干](../../polarenc/model.py)：`PolarEncoder(d_in, width, *, steps=4, mode='binary').encode(x, valid_mask, *, diagnostics=False)` 产出 `[T,B,L,C]`。`PolarClassifier(vocab_size, embed, deep, ...)` 默认返回 `(logits, rate_loss)`，`details=True` 另返两层统计。`calibrate(ids_cpu, mask_cpu, batch_size)` 用训练校准集原位校准；`embed_spikes`、`deep_spikes`、`from_embed`、`from_deep` 是内部验证重放接缝。
- [数据准备](../../polarenc/data.py)：`prepare(path, *, stage='pilot'|'formal') -> DataBundle`，含 `train/valid/calibration`、词表、数据指纹和摘要；每一划分包含升序原始行号，以及 `tokens`、`mask`、`labels`。生产路径只接受固定哈希的官方 `train.tsv`。
- [训练与续跑](../../polarenc/runner.py)：`train(job, data, directory, identity, device, *, stop, deadline, ...)` 返回 `complete` 或 `paused`。以 `read_checkpoint(..., complete=True)` 取完整模型，同时验证冻结 identity；中断不会在半个优化器更新上创建新检查点。

## 活跃实施区

- [PE1 入口](../../polarenc/pilot.py)负责三臂计时、逐档六臂 pilot、准入判定、暂停请求和状态查询。[运行说明](../Runbooks/PE_运行说明.md)给出命令与恢复方式。
- [正式入口](../../polarenc/formal.py)负责 PE2 及可共同冻结的 PE3。未通过 PE1 或位置 pilot 不进入相应正式矩阵。[重放](../../polarenc/replay.py)只用内部验证；[占用率审计](../../polarenc/audit.py)用计数重算分母，避免把 PAD 或折叠后的符号统计为有效分支。
- [阶段导航](../阶段实验方案.md)记录实测状态；没有通过准入的阶段不标为正式结项。[独立留出入口](../../polarenc/holdout.py)验证整个冻结矩阵和 checkpoint 后才能打开官方留出，不从训练和 pilot 模块隐式调用。
- [PE4 判别入口](../../polarenc/frozen_probe.py)提供 `train`、`pause`、`evaluate`；[下游适配器](../../polarenc/frozen_probe_model.py)的 `ProbeJob.model(vocab_size)` 复用原原子续跑器，`prefix_outputs(ids, valid_mask)` 返回源编码和下游实际输入。训练不打开评估压缩包，独立评估按完整单元落盘。
- [PE4-L 入口](../../polarenc/frozen_probe_long.py)提供同名三命令；在新目录接续第 6 轮末完整状态，不改原冻结运行。独立评估固定第 6 与第 24 轮末状态；[面板加载器](../../polarenc/frozen_probe_long_panel.py)仅在准入后读 IMDb 原版 `train/{neg,pos}`，不进入拟合。
- [PE4-D 入口](../../polarenc/slot_diagnostics.py)提供 `run` 与 `pause`，以正式 `SB` 的 10 个冻结 checkpoint 和原内部验证做逐槽重放。[码本统计](../../polarenc/slot_collision.py)的 `Codebook.add(ids, valid, codes)` 按同位置去重词表 ID，`summarize()` 给出精确碰撞计数。两者均不写入原运行，不访问外部评估。
- [PE5 剂量入口](../../polarenc/sign_dose.py)提供 `smoke`、`pause` 和另行授权的 `train`。[模型适配器](../../polarenc/sign_dose_model.py)的 `DoseJob(..., signed_slots=tuple[int, ...]).model(vocab_size)` 按冻结方案重建零起始槽掩码，其他槽取绝对值；掩码不写入模型权重。冒烟仅用合成样本、全流程三个单元；实际训练和外部评估不可由冒烟自动启动。
- [PE6 Yelp 评估](../../polarenc/yelp_transfer.py)统一读取 PE5 剂量与 PE2 端到端模型；全部 checkpoint 通过冻结审核后才调用 [Yelp 测试加载器](../../polarenc/yelp_panel.py)的 `load_yelp(archive, vocab, *, should_stop)`。按完整模型原子保存 margin 与摘要，[指标实现](../../polarenc/yelp_metrics.py)统一计算准确率、AUROC 和 NLL。
- [PE6-D 入口](../../polarenc/yelp_threshold_diagnostic.py)：`python -m polarenc.yelp_threshold_diagnostic [--source …] [--output …]` 以 CPU 验证十对保存的 `MB/SB` margin、共享标签和原计数，将逐种子诊断及 ROC 写入新目录；不载入模型或估计阈值。[SST-2 源域补测](../../polarenc/sst2_threshold_diagnostic.py)用 `python -m polarenc.sst2_threshold_diagnostic --device cuda` 读取同 20 个最佳 checkpoint，只补原 `dev` 的 margin；核对全部原 argmax 后逐单元原子保存，同命令续跑；Yelp 只读取现成分数。

- [按真实标签拆分 margin](../../polarenc/label_margin_diagnostic.py)：`python -m polarenc.label_margin_diagnostic [--sst2 …] [--yelp …] [--output …]` 只读匹配的两块面板及 40 份分数，在新目录保存模型逐类分位、固定零线分段及经验累积分布；无需加载 checkpoint 或使用 GPU。

- [PE7 冻结多目标域评估](../../polarenc/new_domain_transfer.py)提供 `evaluate`、`pause` 和 `evaluate --resume`。在原 PE2/PE6 checkpoint 一致后，[数据入口](../../polarenc/new_domain_panel.py)以 `load_amazon(archive, vocab, *, stopped=…)`／`load_tweet(directory, vocab, *, stopped=…)` 固定测试面板；[统计模块](../../polarenc/new_domain_metrics.py)的 `summarize_domain(labels, margins_by_seed)` 输出逐域的默认决策、排序与分段误差。原子边界为「域 × checkpoint」，[复核入口](../../polarenc/new_domain_review.py)不重新推理。

- [PE8 一种子四格入口](../../polarenc/source_domain_pilot.py)仅提供 `pilot`／`pause`／`pilot --resume`。 [共享训练词表的数据入口](../../polarenc/source_domain_data.py)的 `prepare_sources(sst2_path, amazon_path, *, stopped=…)` 只读官方训练文本，返回两域独立训练、内部选模和校准张量；`freeze_sources`／`thaw_sources` 为无原文、校验摘要的编码缓存。首格在第 1 步提交后暂停，续跑前验证原数据、代码、环境及该 checkpoint；试跑入口不提供正式多种子或留出推理命令。[PE8F 准备入口](../../polarenc/source_domain_prepare.py)的 `load_prepared(directory, expected_digest=None, *, stopped=…)` 读取已经编码的两域和指纹，不读原档；[正式关口](../../polarenc/source_domain_gate.py)只在共同新留出密封和明确授权后把摘要交给[40 格训练器](../../polarenc/source_domain_formal.py)。[正式准备记录](../Results/PE8F_完整训练准备记录.md)不代表已开训。[PE8X 探索性分支](../Plans/PE8X_Amazon主训练与SST2跨域对照.md)先看 Amazon→SST-2，保留原四格和缓存，历史 `dev` 不能算盲态；[独立批准入口](../../polarenc/source_domain_sst2_gate.py)只收训练审批，`binding` 不训练也不生成批准。[PE8X 四十格内部结果](../Results/PE8X_Amazon主训练内部结果.md)和[已授权的历史目标评估](../Results/PE8X_SST2跨域探索结果.md)已归档。[评估入口](../../polarenc/source_domain_sst2_eval.py)只评分固定的 `dev`，全集完成后写汇总，不重训；ScandiSent 不在本轮。

- [PE9 四臂模型](../../polarenc/adaptive_probe_model.py)的 `AdaptiveProbeJob.model(vocab_size, *, suffix_state=None)` 精确复制源前缀，四臂共用新下游；`prefix_raw_events(ids, mask)` 给出可微原码与事件，折叠不走 `abs()` 反传。[PE9-S 入口](../../polarenc/adaptive_probe.py)仅提供 `smoke`／`pause`，加载源模型而不是文本；主 `UA` 首步暂停并须与不停跑对照精确相等。通过的目录和命令见[运行说明](../Runbooks/PE_运行说明.md#11-pe9-s同起点四臂合成冒烟)。[正式验收入口](../../polarenc/adaptive_formal_gate.py)只在真实批准与盲态承诺一致时调用 [40 格训练接口](../../polarenc/adaptive_formal.py)的 `train_matrix(args, stop, *, authorization)`，训练器不接收面板文件或评分；[交互统计](../../polarenc/adaptive_probe_analysis.py)仅从外部评估另行核准后产生的 10 对四臂正确数计算。[密封英文亲历情境](../Results/PE9_ED_留出锁定记录.md)由单独批准的[外评入口](../../polarenc/adaptive_eval.py)处理；全部 80 个状态完成后发布[外评汇总报告](../Results/PE9_ED_冻结解冻外部结果.md)，不公开逐条记录。训练入口不能释放评估面板。

## 耦合点

- 图形化总览见[架构图](../Review/PolarEnc_架构图.md)：模型通路、阶段流水线与数据隔离、模块分层与依赖方向。
- 配对必须共享训练/验证/校准 ID、词表、初始化和每轮排列；阈值允许随量化方式从各自的训练分布校准，深层代理窗口用同一全二值参考。统计 `denominator` 从算子传出是每步、每通道的有效 token 数；汇总到每步时乘通道宽度。
- Windows 使用仓库 `.venv` 下的确定性 CUDA FP32，禁用 TF32 和 AMP，实际运行写入设备、驱动与依赖版本。原始数据及模型位于本地 `data/`、`results/`；不同阶段的冻结清单不互改。临时中断的只读审计可重算，参数改变须新目录。
- PE2/PE3 正式留出是官方 SST-2 `dev`：独立评估器验证训练完备性和指纹后读取；PE6-D 源域补测在确认原评估完成、匹配同一批模型与面板后只读重放。正式路径不得把真实留出样本传进 `prepare()`。联合冻结复用的 `BB/SB` 两臂不是独立复验。
- PE4 `signed/abs` 共享正式 `SB` 最佳模型的冻结前缀，`mb` 源自正式 `MB`；同配对 seed 共享新下游初始化和数据排列。新留出是 IMDb 原版测试集影评前 64 token，保持 SST-2 训练词表，不从 IMDb 拟合。原联合目录、新实验目录与留出输出不混用。
