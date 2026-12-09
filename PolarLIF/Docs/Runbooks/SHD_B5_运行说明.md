# SHD B5：门控来源分离运行说明

按 [B5 方案](../Plans/SHD_B5_门控机制分离实验方案.md)，B5 复用 B1 官方缓存与训练配置，另写 `results/shd-b5/`。不改旧代码或旧实验产物。运行环境为项目自己的 Windows Python 和 CUDA PyTorch，使用 `cuda:0`、确定性 FP32 和完整 BPTT。

## 顺序与恢复

在仓库根目录执行；每个阶段独立启动，在同一个输出目录只运行一个进程。无人值守可调用[串行任务脚本](run_shd_b5.ps1)：它按同样的顺序启动独立进程，在阶段间复核产物，pilot 未通过就停止。加 `-PilotOnly` 可要求无论结果如何都在 pilot 后停止。

```powershell
pwsh -NoProfile -File Docs/Runbooks/run_shd_b5.ps1
```

也可按阶段分别执行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_shd_b5_*.py' -v
.\.venv\Scripts\python.exe -u -m ptc_lif.shd_b5 pilot --cache data/shd_train.npz
# 只在 pilot-decision.json 的 passed 为 true 时启动；入口也会复验。
.\.venv\Scripts\python.exe -u -m ptc_lif.shd_b5 formal --cache data/shd_train.npz
# 仅在正式 30 次训练、30 份验证审计及 20 份换门重放都完整后启动。
.\.venv\Scripts\python.exe -u -m ptc_lif.shd_b5 test --cache data/shd_test_3062a80e.npz
```

- `pilot` 首次冻结源码、依赖、设备、NumPy、掩码生成与完整内容、切分和配置的指纹。然后在一个真实训练批次上核对标准复位行两种签名门的逐拍前向和代理梯度。三次训练各 60 轮，共用种子 100 的投影与分类头初值和训练顺序。
- `formal` 在种子 0–9 上分别从头训练三门。`event` 不参与换门重放；其验证暴露照常审计。低暴露的正式种子不删除、不替换；若发生训练失败，阶段不封存为完整，先保留错误与可恢复进度。分离审计不通过不能作机制优势推断。
- `test` 在读取任何官方测试内容前复验 pilot 及正式封存的 checkpoint、验证和换门报告。不从测试选轮次、不生成额外掩码候选；测试结果按 2,264 个整数正确数配对计算。
- 默认每 10 个优化步和每个完整轮次原子写训练快照。Ctrl+C、`--max-minutes`、低电量保留线（默认 15%）或输出目录里存在 `PAUSE` 文件时，在安全批次边界停下；用原命令恢复，恢复前删除自行创建的 `PAUSE`。验证或测试中停机时可重做该次评估，不重做已保存的训练批。硬断电等可能损失最后一次快照后的进度。修改冻结项要换新目录；不能移除冻结文件来恢复。
- 无人值守时应接电、保持会话和设备运行。不改电源计划，训练进程仅请求 Windows 在进程存活期间不空闲休眠；不能防止人为休眠、关盖策略或重启。

## 统计口径与存档

- 暴露用各自最早达到最高验证准确率的 checkpoint，在固定验证 ID 上统计；不使用训练准确率或测试。有效通道的四格数均至少 128，每个发放符号的异号计数比和质量比均在闭区间 $[0.2,0.8]$；正、负各自有效通道的质量覆盖至少 80%。阈值邻域另报距后继拍最近阈值不超过 $1/64,1/16,1/4$ 的计数与质量，不作为额外准入条件。混合复位 `event` 最佳验证准确率下限为 25%。
- 同态重放从事实轨迹固定上一拍发放、复位后膜电位和当前输入，只换读取的分支符号。闭环重放从零态重跑同 checkpoint，仍使用同一份掩码。两者只用验证集，不代替重训对照。
- `freeze.json` 和 `standard-smoke.json` 记录冻结和真数据负对照；各子目录的 `latest.pt`、`training.json` 和 `validation.json` 保存训练历史、暴露、最佳轮次及（若适用）一步和闭环换门。`pilot-decision.json`、`formal-complete.json` 及 `test-summary.json` 封存相应阶段。日志按轮次记录活跃时间和仍可能随负载变化的全程估算。只把精简结果和可运行配置纳入版本控制，不提交缓存、checkpoint 或大体量审计。
