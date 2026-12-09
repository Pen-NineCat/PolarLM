# PA2 D1-A / D1-B 冻结重放运行说明

按[执行绑定](../Plans/PA2_D1_冻结重放执行绑定.md)从正式训练封存建立独立诊断目录。只读正式 `train.tsv` 中的已冻结内部验证分区；不重新打开官方 `dev` 或 `test`、不重训或校准、不执行 D2。以下命令从仓库根目录运行，使用根锁定 `.venv` 和同一确定性 CUDA FP32 设备。

```powershell
$env:PYTHONPATH = 'PolarAttention;PolarEncoder'
$py = '.\.venv\Scripts\python.exe'
$train = 'PolarAttention/results/pa2-v1-run'
$out = 'PolarAttention/results/pa2-v1-d1'
$tsv = 'PolarEncoder/data/SST-2/train.tsv'
# 合成 CUDA 计时与训练封存检查；不接收原始数据路径。
& $py -B -m polarattn.replay prepare --directory $out --training $train
$planID = (Get-Content -LiteralPath "$out/plan.json" -Raw | ConvertFrom-Json).plan_id
& $py -B -m polarattn.replay run --directory $out --training $train --train-tsv $tsv --approve-plan $planID
```

执行中可在另一个进程调用 `status` 或 `pause`（均接受 `--directory`）。恢复时重发同一 `run` 并追加 `--resume`。可用 `--session-minutes` 约束单段时间；`--max-new-cells` 用于在固定来源格边界试验续跑，它不改总矩阵。未提交格重算，已提交格核对原始计数与计划绑定，不覆盖。预算不会因暂停重置。

```powershell
& $py -B -m polarattn.replay status --directory $out
# 只读：复核封存、各格与配对摘要，不读取语料、不读取模型用于推理。
& $py -B -m polarattn.replay verify --directory $out --training $train
# 独立算术复核：只处理聚合工件，另算秩、NLL 和主诊断的配对区间。
& $py -B -m polarattn.replay_review --directory $out
```

每格保存维度、原样／数值／掩码／共翻号／支持控制、长度桶整数与矩、硬码改变、K 置换分母、分类对错配对计数和排序后的 logit 差直方图。只有全部 30 个来源齐备、计数复算通过才写机器汇总；数值或身份失败时看状态、保留原目录，不可在同一计划下改源或删格。运行工件保留在 Git 忽略的本地 `results/`，正式报告与 PA2 公开对比独立。
