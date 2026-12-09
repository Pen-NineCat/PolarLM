# PA-F 固定前缀与新读出：运行说明

使用[执行绑定](../Plans/PA-F_固定前缀新读出执行绑定.md)固定十个已封存 `S×pow2_l1` 来源。只在正式训练源的已冻结内部划分中拟合和诊断，不读公开 `dev`／`test`。从仓库根目录用根锁定 `.venv` 执行，同一 CUDA 设备提取 FP32 context、CPU FP64 拟合。

```powershell
$env:PYTHONPATH = 'PolarAttention;PolarEncoder'
$py = '.\.venv\Scripts\python.exe'
$training = 'PolarAttention/results/pa2-v1-run'
$d1 = 'PolarAttention/results/pa2-v1-d1'
$out = 'PolarAttention/results/pa-f-v1'
# 复核 PA2 和 D1，合成 CUDA/CPU 计时，不接收语料路径。
& $py -B -m polarattn.paf prepare --directory $out --training $training --d1 $d1
$plan = (Get-Content -LiteralPath "$out/plan.json" -Raw | ConvertFrom-Json).plan_id
& $py -B -m polarattn.paf run --directory $out --training $training --d1 $d1 `
  --approve-plan $plan --train-tsv PolarEncoder/data/SST-2/train.tsv
```

`status` 与 `pause` 只接 `--directory`。有 PA-F 已初始化预算时，复用原 `run` 命令追加 `--resume`；`--session-minutes` / `--max-new-sources` 用于分段，不改变总预算或十个来源的既定顺序。每个来源先写拟合侧 FP32 聚合特征，再写 CPU 线性头，最后产生单独的内部诊断特征与预测。在未发布前可以复用身份和内容校验通过的阶段缓存。所有缓存无原始句子，不含注意力矩阵；建议预留至少 5 GiB，运行目录保留在 Git 忽略路径。

```powershell
& $py -B -m polarattn.paf status --directory $out
# 下列复核不读语料、不再提取 feature、不再拟合参数：
& $py -B -m polarattn.paf verify --directory $out --training $training --d1 $d1
# 用另一套秩与整数差算法核对发布区间（只读 JSON）：
& $py -B -m polarattn.paf_review --directory $out
```

`verify` 检查已冻结的输入与文件、重新从缓存算共同 fit 缩放和最终梯度、用已保存线性头复算 margin、每格指标和配对区间。若支持、数值收敛、拟合集或来源鉴别门失败，保留日志并停止，不用筛选种子或调整读出配方替代。只在 10 对读出完整且可复算时发布汇总。
