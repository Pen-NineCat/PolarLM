# PA1：SST-2 训练侧计时与准入

[PA1 协议](../Plans/PA0-2_注意力冻结实验方案.md#3-pa1只看训练与内部验证的-pilot)固定三档共享活动率正则、两种子、九臂。本文命令**只接受官方 `train.tsv`**；训练、校准和内部验证均由该成员构建。没有路径可打开官方 `dev`／`test`，也没有正式 PA2 或真实评分命令。计时和 pilot 使用独立输出目录，旧运行不可覆盖。

## 1. 真实规模计时

从仓库根目录执行，使用根锁定 `.venv` 与同一块 CUDA GPU；准备路径为已在本机取得的原始训练成员，不使用 ZIP 或扫描子目录。入口逐字节检查官方哈希，不接受替代/重导出文件。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'PolarAttention;PolarEncoder'
$fit = 'PolarEncoder/data/SST-2/train.tsv'
$timing = 'PolarAttention/results/pa1-local-timing-001'
$run = 'PolarAttention/results/pa1-local-pilot-001'
& $py -B -m polarattn.pilot time --train-tsv $fit --device cuda:0 --directory $timing
```

每臂用真实模型与张量维度，固定种子 100，分别记录冷校准、训练完整更新、内部验证、内部最佳审计的诊断成本和原子写盘成本。短计时上限 1,800 秒。在九臂分别用所测批次的最慢值做外推，尾批按整批计，含验证、内部审计、写盘和 25% 余量。`timing.json` 把估算与实测分开：`pilot_eligible=true` 才可继续，PA2 的预算试算仅供排期。计时时产生的参数、优化器和临时写盘样本**不交给 pilot**。更换模型、源文件、设备或依赖后重新在新目录计时；保持供电、功耗限制和其他 GPU 负载一致。

## 2. 逐档 pilot 和断点

```powershell
& $py -B -m polarattn.pilot pilot --train-tsv $fit --device cuda:0 --timing-directory $timing --directory $run
& $py -B -m polarattn.pilot status --directory $run
```

从最小档开始，**每档必须完整跑齐 18 格**才判准入；不根据中途准确率选臂、捡种子或跳档。训练各四轮，以最高内部正确数、并列取最早选模。先通过的一档才可选为公共正则；若全失败或耗尽累计活跃上限 57,600 秒，不启动 PA2。

可 Ctrl+C 或用另一终端发暂停标记。恢复需原目录、原计时目录、同一设备、完全匹配的冻结配方和训练数据：

```powershell
& $py -B -m polarattn.pilot pause --directory $run
& $py -B -m polarattn.pilot pilot --resume --train-tsv $fit --device cuda:0 --timing-directory $timing --directory $run
```

- 模型状态在初始校准、每 32 个完整优化步或一轮验证结束时原子落盘；协作暂停额外提交最后完整更新。中途停验证时重做该轮验证，不提交半段指标。
- `budget.json` 记录累计计费墙钟，含训练侧准备、校准、更新、验证、内部审计与写盘；断电等硬停同时保守扣减从最后打点到恢复的墙钟（可能含停机时间）。时钟后退或计费账本缺失不刷新预算。接近上限时不启动预计已放不下的一次完整诊断；不可抢占的 CUDA 或写入操作之后再次检查，不在超预算后宣布准入。
- `status.json` 记进度；每档目录的 `gate.json` 含逐槽逐头的分母、失败项、参数/步数、checkpoint 和审计的摘要。在完整档才生成准入结论。原始文本、模型、缓存和机器详单仍留本地忽略目录。

## 3. 只读复核

```powershell
& $py -B -m polarattn.pilot_review --directory $run --timing-directory $timing
```

从已完成档的内部原始计数重算准入，校验计划、计时、源文件、训练与审计摘要以及首个通过档。未完成档不评分或补算。复核不打开语料，不反序列化模型，也不重跑 CUDA 推理。
