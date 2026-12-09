# SHD 运行说明：分段供电也能续跑

本流程实现[实验方案的 B1](../Plans/初始实验任务.md#22-b1真实时序主实验shd)：先用训练集的验证切分选择输入增益，再按三组 × 十个配对种子训练；官方测试集只在正式训练全部结束后单独评估。B2 的幅度对照和重放、B3 的保均值重放及校准对照各有独立入口，不改写 B1/B2 的结果。

## 电量与耗时

在未接电的 RTX 4060 Laptop 上，初次记录为 76%（约 52.3 Wh），瞬时整机放电约 27.5 W，Windows 预计剩余 114 分钟；同一会话后续读数从 70%／74 分钟变为 64%／56 分钟。系统估计随负载变化，不是训练续航；以最后一次读数线性外推，到 15% 保留线约 43 分钟。保留 15% 电量时，按初次放电速率计算可用约 92 分钟，训练时通常更短。

用合成输入抽测了 5 个 `shared` 训练批次（140 步、128 样本、FP32 含反传与优化，不含数据准备或验证；第一个批次预热），其余 4 个批次中位耗时约 0.053 秒。若每轮 55 批、每次 60 轮，仅正式 30 次训练的批计算约 **1.46 小时**；加 15 次 pilot 约 **2.19 小时**。这只是当前实现上的粗估：正式数据读写、验证、暂停和不同变体的计算成本都没计入，不能当成实测总时长，也不能当能耗实测。一次电池不应计划跑完。

```powershell
uv run --locked --offline python -m ptc_lif.shd power
```

## 1. 准备本地数据（只做一次）

手动取得官方 SHD 训练文件。转换从本地 `.h5` / `.h5.gz` 读取，不会下载数据；用于转换的 `h5py` 不在基础训练锁中。基于已安装环境，可在有网或缓存可用时临时加入 `h5py`，不需要更换 PyTorch：

```powershell
uv run --locked --with h5py python -m ptc_lif.shd prepare --kind train --source data/shd_train.h5.gz --output data/shd_train.npz
```

输出包含固定输入分箱、各对照共用的样本 ID 和训练/验证划分；不修改原始文件。若转换中断，可原命令重跑；转换本身不保存逐样本进度。训练只读准备好的缓存，不再依赖 `h5py` 或网络。

## 2. 短时间运行 pilot，然后按原命令恢复

```powershell
uv run --locked --offline python -m ptc_lif.shd run --stage pilot --cache data/shd_train.npz --out results/shd --max-minutes 12 --reserve-percent 15
```

- `--max-minutes` 约束这一次进程，而不是缩短计划轮数；也可按一次 **Ctrl+C** 请求暂停。不接电且电量达到保留线时自动请求暂停。检查发生在安全的批次边界，写快照还会需要少量时间，勿把保留电量设得太低。
- 每 10 个训练批次默认原子写一次 `latest.pt`，正常暂停在安全边界补存；可用 `--checkpoint-every` 调整间隔。续跑保存模型、优化器、当前轮已完成的批次及最佳验证状态。已完成的子 run 自动跳过。突发断电可能重做最后一次落盘之后的批次；若停在验证或测试中，允许重做该次评估，不会因此重做已落盘的训练步骤。
- 重复命令须使用相同的 `--out`、缓存及设备；只调整本次时间预算、保留电量或保存频率。需要改设备、数据或模型配置时使用不同的输出目录。不要在同一输出目录同时启动两个进程。输出仅存于本地忽略目录。

## 3. 看完 pilot，再显式冻结正式计划和评测

pilot 完成后先运行[分支暴露审计](../../ptc_lif/shd_pilot_audit.py)，复核选档和最佳轮次，并在验证集上统计上一拍正、负与静默分支的占用率及绝对残差。若审计不通过，先检查实验配置，不把它当模型失效，也不要打开正式测试。

```powershell
uv run --locked --offline python -m ptc_lif.shd_pilot_audit --cache data/shd_train.npz --out results/shd
```

查看审计报告 `pilot-audit.json`，确认通过后才冻结：

```powershell
uv run --locked --offline python -m ptc_lif.shd run --stage formal --freeze-pilot --cache data/shd_train.npz --out results/shd --max-minutes 20
```

后续简化为重复同一命令（或去掉 `--freeze-pilot`）。正式训练全部完成后，再转换并评估官方测试文件：

```powershell
uv run --locked --with h5py python -m ptc_lif.shd prepare --kind test --source data/shd_test.h5.gz --output data/shd_test.npz
uv run --locked --offline python -m ptc_lif.shd test --cache data/shd_test.npz --out results/shd --max-minutes 12
```

重复评估命令会跳过已有结果的子 run。汇总输出包括配对种子的逐组准确率、主差值和 95% 配对区间；不自动把任一结果上升为模型或生物结论。

## 4. B2：补跑同参数量的幅度门控

[幅度门控入口](../../ptc_lif/shd_magnitude.py)从 B1 的冻结计划原样继承每个 `polarity` 配置，只替换变体。B1 目录保持只读；B2 另存为 `results/shd-magnitude`。沿用同一训练缓存和设备，命令可以中断并重复执行。

```powershell
uv run --locked --offline python -m ptc_lif.shd_magnitude run --cache data/shd_train.npz
```

全部十个种子完成后，先统计验证集上的幅度门控饱和度，再使用 B1 已校验的同一测试缓存（以下使用本次实际缓存名）：

```powershell
uv run --locked --offline python -m ptc_lif.shd_magnitude audit --cache data/shd_train.npz
uv run --locked --offline python -m ptc_lif.shd_magnitude test --cache data/shd_test_3062a80e.npz
```

未完成十次训练时不会打开评估缓存；测试入口会核对与 B1 的测试指纹是否相同。结论和限制见 [B2 实验记录](../Results/SHD_B2_magnitude_结果.md)。

## 5. B2：固定状态重放与闭环关门

[重放入口](../../ptc_lif/shd_replay.py)只用 B1 的最佳 `polarity` checkpoint 和同一验证切分，不训练、不评估官方测试集。它同时记录固定上一拍状态的一步反事实，以及从零初态一直关掉极性门的闭环反事实，不把二者混作新模型的训练成绩。

```powershell
uv run --locked --offline python -m ptc_lif.shd_replay --cache data/shd_train.npz
```

本地结果另存到 `results/shd-replay`。暂停后重用已完成种子，重新计算当前种子；需保持 B1 计划、checkpoint、缓存与设备不变。见[重放结果](../Results/SHD_B2_重放结果.md)。

## 6. B3：保均值重放、校准门和解析探针

按[B3 协议阅读版](../Plans/SHD_B3_实验任务.md)先跑合成验收，再锁定实际使用的代码、协议、输入、旧记录与设备。校验器读取[仓库根目录的冻结原件](../../SHD_B3_实验任务.md)。本地已有的 B1/B2 目录只读；B3 全部大文件仍在忽略目录。以下命令从仓库根目录运行，使用相同的项目 Python/PyTorch 和 CUDA 设备：

```powershell
uv run --locked --offline --with h5py python -m unittest discover -s tests -v
uv run --locked --offline python -m ptc_lif.shd_b3_probe
uv run --locked --offline python -m ptc_lif.shd_b3_freeze create
uv run --locked --offline python -m ptc_lif.shd_b3_replay --cache data/shd_train.npz --seed 0
uv run --locked --offline python -m ptc_lif.shd_b3_replay --cache data/shd_train.npz
uv run --locked --offline python -m ptc_lif.shd_b3_replay --summarize
```

首个真实重放种子与保存的 B1 验证正确数和 B2 的 `d0` 转移矩阵、闭环正确数核对后，第二条重放命令接着完成其余种子。`--summarize` 只读十个统计文件和计划，不打开缓存或模型。

```powershell
uv run --locked --offline python -m ptc_lif.shd_b3_magnitude calibrate --cache data/shd_train.npz
uv run --locked --offline python -m ptc_lif.shd_b3_magnitude pilot --cache data/shd_train.npz --max-minutes 20
# 只在 pilot 的正负号暴露审计都通过后执行，重复同一命令可续跑：
uv run --locked --offline python -m ptc_lif.shd_b3_magnitude formal --cache data/shd_train.npz --max-minutes 30
# 只在十次正式训练与审计均完整落盘后单独执行：
uv run --locked --offline python -m ptc_lif.shd_b3_magnitude test --cache data/shd_test_3062a80e.npz
uv run --locked --offline python -m ptc_lif.shd_b3_freeze verify
```

`calibrate` 只用三份训练侧 `event` pilot 的末轮模型和 1,024 个训练 ID。`pilot` 审计验证集且不读官方测试；如果失败，记录并停止，不能重新挑映射。正式种子若有审计失败则仍纳入配对结果并标注，不得声称整组已排除饱和或低暴露解释。换代码、校准或计划必须用新冻结清单和新输出目录，不覆盖本次结果。官方结果是配对复用公开过的 SHD 切分，不是新的盲测。
