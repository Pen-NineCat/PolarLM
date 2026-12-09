# PA0 合成运行说明

只运行固定合成夹具。入口不接收数据集、留出包或词表路径，也没有 PA1、PA2 或生成任务命令。详细验收见[结果](../Results/PA0_E0_合成验收.md)，算子和冻结边界见[交接](../Handoff/Current.md)。

## 1. 环境和测试

在仓库根目录 PowerShell 使用仓库自己的 `.venv`。环境已就绪时不必同步；没有环境时按[根说明](../../../README.md#使用)使用原锁定依赖，不借用其他子项目环境。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'PolarAttention;PolarEncoder'
& $py -B -m unittest discover -s PolarAttention/tests -v
```

参考运行固定 FP32、无 AMP/TF32、确定性后端、单 CPU 线程；`--device cpu` 可在无 GPU 的机器上运行。使用 `cuda:0` 要求 CUDA 可用；训练、恢复、写评分及复核必须一直传同一设备。纯算子单测在 CPU 用 FP64 做解析对照，CUDA 存在时额外跑 CUDA FP32。

## 2. 单独训练、恢复、核准评分

下列是**新运行**示例；同名非空目录不会被覆写。每个配置两轮、每轮一个尾批。每次完整优化更新原子提交；每轮内部验证完成后另提交最佳轮与历史。`--step-cap 1` 是验收用的每格新增更新上限，不修改冻结预算；该例先训练到首更新，再从新进程完成剩余更新。

```powershell
$run = 'PolarAttention/results/pa0-local-cpu-001'
$device = 'cpu' # 验 CUDA 时，选新目录并全程使用 cuda:0
& $py -B -m polarattn.pa0 train --directory $run --device $device --step-cap 1
& $py -B -m polarattn.pa0 train --directory $run --device $device --resume
```

需要主动停时按 Ctrl+C，或另开 PowerShell 用相同 `$py` 与 `PYTHONPATH` 执行 `python -B -m polarattn.pa0 pause --directory ...`。使用 `train --resume` 消耗协作暂停标记；验证中途停，恢复后从该轮验证开头重做、不重复上一笔优化。配置、设备、数据或参与冻结的源码改变后应开新目录，不能强行续跑。

18 格训练与内部审计封存后，另行执行以下命令。`--approve-plan` 是**针对当前合成矩阵**的绑定，不是任何真实训练或外评授权；入口在检查整矩阵和该绑定之前不打开合成面板。`--cell-cap 1` 用于演示评分暂停，省略它可一次评分完毕。同一冻结目录以同一计划摘要重跑 `score` 即续跑；已提交的单元先复核后跳过。

```powershell
$id = & $py -B -m polarattn.pa0 plan-id --directory $run --device $device
& $py -B -m polarattn.pa0 score --directory $run --device $device --approve-plan $id --cell-cap 1
& $py -B -m polarattn.pa0 score --directory $run --device $device --approve-plan $id
& $py -B -m polarattn.pa0 verify --directory $run --device $device
```

## 3. 读哪个产物

- `plan.json`：数据划分、校准和每轮 ID、设备、源码与环境指纹、预期 18 格及每格身份。
- `cells/<seed>/<arm>/`：同一关闭边界上的模型、优化器、随机状态、游标、验证历史与最早最佳轮；完整后另有最佳轮的内部诊断。`training_seal.json` 绑定全体文件的摘要。
- `evaluation/units/`：每个完整单元的最佳与末轮预测（合成数据），评分中断可能已有部分单元结果；`evaluation/summary.json` **仅在 18 格齐全后**发布。`verify` 从逐样本计数重算汇总，不加载合成面板、不重新推理。公开汇报工程验收时不把两个种子、五条合成样本的分数当研究结果。
