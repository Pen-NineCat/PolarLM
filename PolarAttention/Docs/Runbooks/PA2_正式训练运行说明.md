# PA2-v1 正式训练运行说明

本说明仅覆盖 [PA2 预注册](../Plans/PA2_正式预注册.md)的**训练侧**。官方 `dev`／`test` 不传给这里的任何命令；没有评分命令。训练全部封存后仍须另行授权并登记独立评估。PA2 复核 [PA1 训练侧准入](../Results/PA1_SST2_训练侧记录.md)并固定 $\lambda=0.50$，不复用任何历史权重。

## 1. 新运行：准备、核对、启动

在仓库根 PowerShell 用根 `.venv`、原始 `train.tsv`、准入的 PA1 与其计时目录。从原计划继续请看下一节；`prepare` 不会覆盖非空目录。正式启动前检查设备、磁盘和源码绑定，建议电源接通并避免其它 GPU 训练并发。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'PolarAttention;PolarEncoder'
$run = 'PolarAttention/results/pa2-local-run-001'
$common = @('--directory', $run,
    '--train-tsv', 'PolarEncoder/data/SST-2/train.tsv',
    '--pilot-directory', 'PolarAttention/results/pa1-v1-pilot',
    '--timing-directory', 'PolarAttention/results/pa1-v1-timing',
    '--device', 'cuda:0')
& $py -u -B -m polarattn.formal prepare @common
```

核查计划的训练源、90 格、六轮、`regularizer=0.5`、预算、配对初值摘要和历史公开成员承诺后，用**训练授权**绑定精确计划 ID。实际首个运行的 ID 与进度见[正式训练记录](../Results/PA2_SST2_训练进度.md)。不以已失配的草案重新绑定现有运行。

```powershell
$id = (Get-Content -Raw -LiteralPath "$run/plan.json" | ConvertFrom-Json).plan_id
& $py -u -B -m polarattn.formal train @common --approve-plan $id
```

允许在 `train` 添加 `--session-minutes 30` 等有限窗口；它不会改变全局预算和配方。先校准，每 128 个完整优化步、整轮验证结束或协作暂停提交。中途停验证时重做该轮验证，不重新执行已经提交的更新。不按中途指标调阈值、早停或换格子。

## 2. 进度、停止及恢复

`status` 不加载模型或数据。它区分正在运行的格、已完训审计并签证书的格数、全矩阵封存。`pause` 可在同一仓库的另一终端请求控制边界暂停；也可对训练终端发 Ctrl+C，等待写盘。训练完成或异常退出后先读状态，**不在不同进程并发写同目录**。

```powershell
& $py -B -m polarattn.formal status --directory $run
& $py -B -m polarattn.formal pause --directory $run
# 确认先前进程已经退出；恢复用同一计划、配方、数据和设备
& $py -u -B -m polarattn.formal train @common --approve-plan $id --resume
```

恢复对照源码、环境、数据、截止预算、作用域和已有证书；任何变化都不强行写旧目录。正常暂停后继续计费训练活动时间；硬停补扣最后打点到恢复的时间，可能包含停机。没有预算账本、时钟回拨或源摘要不匹配均不得刷新预算或跳过验证。全 90 格训练和逐头审计完成后才生成最终封存：

```powershell
& $py -B -m polarattn.formal verify --directory $run
```

`verify` 只读复算清单、证书、checkpoint 与内部审计摘要，不反序列化模型或打开任何语料。`exposure_passed=false` 且封存完整时，仅表示活动率／机制对照不足，不能删除该格或把训练写成未完成；缺工件则不会成为完整封存。正式公开基准依旧需要另一份授权。
