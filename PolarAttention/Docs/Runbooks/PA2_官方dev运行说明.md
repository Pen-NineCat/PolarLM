# PA2 官方 dev：独立评分与只读复核

[正式预注册](../Plans/PA2_正式预注册.md)承诺使用同一公开开发基准；[执行绑定](../Plans/PA2_官方dev评估绑定.md)记录本次单独授权与开包闸门。以下命令从仓库根目录运行，使用 [PA2 已封存训练](../Results/PA2_SST2_训练进度.md)及根锁定 `.venv`。不修改训练目录，不评分官方 `test`，不得以往期 Encoder 预测作输入。

```powershell
$env:PYTHONPATH = 'PolarAttention;PolarEncoder'
$py = '.\.venv\Scripts\python.exe'
$training = 'PolarAttention/results/pa2-v1-run'
$evaluation = 'PolarAttention/results/pa2-v1-dev'
# 只读训练工件并冻结新目录。准备时不接受 ZIP 或 dev 路径。
& $py -B -m polarattn.dev prepare --directory $evaluation --training $training
$evalPlan = (Get-Content -LiteralPath "$evaluation/plan.json" -Raw | ConvertFrom-Json).plan_id
# 仅在独立授权已就绪时调用；这里的批准 ID 指向外评计划，不是训练计划。
& $py -B -m polarattn.dev score --directory $evaluation --training $training `
  --approve-plan $evalPlan --train-tsv PolarEncoder/data/SST-2/train.tsv --archive PolarEncoder/data/SST-2.zip
```

同一目录只准一个评分进程。可从另一个进程调用 `pause`；`status` 读取已有状态。需要恢复时复用同一 `score` 命令并追加 `--resume`（可附 `--session-minutes` 限定本次会话）。预算不会重置；整格通过并原子提交前，中途暂停的格在恢复时重算。已提交格在再次开包前复验，不覆盖。不要对已发布目录重跑 `score`；若保留现有已冻结结果，任何源码或口径修改应使用新版本和新目录。

```powershell
& $py -B -m polarattn.dev status --directory $evaluation
# 以下不重新打开原始语料，不进行模型推理：
& $py -B -m polarattn.dev verify --directory $evaluation --training $training
```

产物包括独立 `plan.json`、预算及进度、面板行号/标签/重合标志、带双 logits 的 90 个逐行输出与头级原始计数、训练曲线和只在全矩阵复算通过后写入的 `summary.json`。机器文件放在本地忽略目录；正式结论区分准确率判据、外评暴露门与同事件预算解释。
