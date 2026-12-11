# PTC-LIF 状态卡 · SHD B5、B3 与 A2

B0 与 A0 合成验证可独立运行。B1 已完成 CUDA pilot、分支审计、30 次冻结正式训练和独立官方测试。主对比 `polarity − event` 为 +1.54 个百分点（95% 配对区间 [+0.76, +2.31]）；逐种子结果、数据指纹和局限见[B1 实验记录](../Results/SHD_B1_结果.md)，续跑方式见[运行说明](../Runbooks/SHD_运行说明.md)。

## A. 稳定接口

| 入口 | 输入与输出 |
|---|---|
| [PTCLIF](../../ptc_lif/neuron.py) | `PTCLIF(channels, variant='shared', *, reset='soft', gate_calibration=None)(currents)`；浮点电流以时间维开头、通道维结尾，返回同形的 `pre_reset`、`post_reset` 和 `spikes`。只有 `magnitude_calibrated` 需要 `(m, h)` 固定缓冲区；旧四种变体的接口和默认值不变。 |
| [recall](../../ptc_lif/fast_weights.py) | `recall(keys, values, queries, *, encoding, rule)`；输入分别为写入键、写入值和查询矩阵，返回逐查询预测。支持 `binary`、`ternary`、探索用 `unsigned` 以及 `add`、`delta`。 |
| [A1 批量回放](../../ptc_lif/fast_weights_batch.py) | `recall_batched(keys, values, queries, *, encoding, rule)` 在 A0 形状前加独立情节维；`append_readout(predictions, similarities, probe_index, probe_values, *, rule)` 从同一情节的旧读回和单位键相似度计算一次追加后的预测。 |
| [A1 命令行](../../ptc_lif/fast_weights_a1.py) | `python -m ptc_lif.fast_weights_a1 [--output ...]`，默认写 `results/fast-weights-a1/`。用 [`plot_a1.py`](../figures/plot_a1.py) 从汇总重生成[负载曲线](../figures/a1_load.png)。 |
| [A1 事后检查](../figures/a1_checks.py) | `python Docs/figures/a1_checks.py`；同一生成器与正式读回上重算四格、把平方误差拆成「公共偏置 $16p^2$ + 类别特异 $\sum f_c^2$」、算写入键 Gram 谱半径并扫 delta 步长。不写结果文件，只打印，用于核对[结果解读](../Results/A1_结果解读.md)。 |
| [A1 解读图](../figures/plot_a1_explain.py) | `python Docs/figures/plot_a1_explain.py` 生成 `a1_explain.png`；面板 A/B/D 与 Top-1 交互均为事后量。 |
| [A2 命令行](../../ptc_lif/fast_weights_a2.py) | `python -m ptc_lif.fast_weights_a2 {smoke,run,verify,compare}`；独立冻结、生成、回放、统计和复核，默认写 `results/fast-weights-a2/v1/<run-id>/`。正式运行需 `--smoke-id`，命令与数组规格见[运行说明](../Runbooks/A2_运行说明.md)。 |
| [A2 回放](../../ptc_lif/fast_weights_a2_core.py#L83-L115) | `replay(keys, write_ids, write_labels, targets, r1_start, encoding, rule, eta)`，输入是 NumPy 批组原始键和逻辑标签，返回 `[B,N,16]` 的最终、首个 R1 前、首个 R1 后 logits；`early` 后两项为 `None`。 |
| [SHD 数据](../../ptc_lif/shd_data.py) | `prepare_cache(source, output, *, kind)` 与 `load_cache(path)`；缓存含样本、划分及内容指纹。`batch(ids, device)` 出 `[T,B,C]` FP32 输入和整数标签。 |
| [SHD 单组训练](../../ptc_lif/shd_train.py) | `run_training(config, *, cache, run_dir, device, should_stop=None, checkpoint_every=10, gate_calibration=None, run_binding=None)` 和 `evaluate_test(...)`；返回完成/暂停及指标，训练只读 train/val。只有 B3 校准变体使用两个新增关键字。 |
| [SHD 命令行](../../ptc_lif/shd.py) | `python -m ptc_lif.shd {power,prepare,run,test}`；负责电量/时限、队列、正式计划冻结与独立测试汇总。 |
| [Pilot 暴露审计](../../ptc_lif/shd_pilot_audit.py) | `python -m ptc_lif.shd_pilot_audit --cache ... --out ...`；在同一验证切分重算选定增益的九组分支占用和残差，写 `pilot-audit.json`，不更改 checkpoint 或正式计划。 |
| [B2 幅度对照](../../ptc_lif/shd_magnitude.py) | `python -m ptc_lif.shd_magnitude {run,audit,test} --cache ...`；读取冻结 B1 计划，单独保存十种子训练、验证饱和度审计及与 B1 的配对测试。 |
| [B2 重放](../../ptc_lif/shd_replay.py) | `python -m ptc_lif.shd_replay --cache ...`；调用[固定状态一步核](../../ptc_lif/replay.py)，另跑闭环 `d=0`，只对 B1 验证集按种子保存结果。 |
| [B3 冻结](../../ptc_lif/shd_b3_freeze.py) | `python -m ptc_lif.shd_b3_freeze {create,verify}`；核对代码、训练缓存与 B1/B2 输入；不打开官方测试缓存。 |
| [B3-R 保均值重放](../../ptc_lif/shd_b3_replay.py) | `python -m ptc_lif.shd_b3_replay --cache ... [--seed 0]`，只读验证；`--summarize` 只用逐种子统计 JSON 复算汇总。 |
| [B3-M 校准对照](../../ptc_lif/shd_b3_magnitude.py) | `python -m ptc_lif.shd_b3_magnitude {calibrate,pilot,formal,test} --cache ...`；阶段依次绑定配方与校准、pilot 决策、正式计划、全部验证审计。`test` 是独立入口。 |
| [B3-P 解析探针](../../ptc_lif/shd_b3_probe.py) | `trace(currents, *, gate, reset)` 用精确分数返回每拍输入、保持率、复位前电位、发放与残差；不依赖模型或 SHD 数据。 |
| [B5 神经元与骨干](../../ptc_lif/shd_b5_model.py) | `B5Neuron(channels, gate, reset)(currents, mask=None, *, gate=None)` 返回 B1 形状的三路轨迹；`B5Classifier(config)(inputs, mask, *, return_spikes=False, gate=None)` 返回 logits 或 `(logits, spikes)`。`trace` 返回 `(currents, trajectory)`，`gate=` 只允许两种签名门互换。 |
| [B5 训练与评估](../../ptc_lif/shd_b5.py) | `python -m ptc_lif.shd_b5 {pilot,formal,test} --cache ... [--out ...]`；默认写 `results/shd-b5/`，正式与测试各自复验前置封存，参见 [B5 运行说明](../Runbooks/SHD_B5_运行说明.md)。 |
| [B5 验证审计](../../ptc_lif/shd_b5_audit.py) | `audit(model, batches, *, replay=False)` 消费已放到设备上的 `(inputs, labels, mask)`，返回 `baseline`、`exposure`、`replay`；正式的两种签名门均做固定态和闭环换门。 |
| [示意图](../figures/make_figures.py) | `python Docs/figures/make_figures.py` 生成 `neuron.png` 与 `network.png`；轨迹由 `PTCLIF` 与分数递推双算并互相校验，参数量取自实际 parameter 计数。 |
| [PolarLIF v2](../../ptc_lif/neuron_v2.py) | `PolarLIFV2(channels, variant='shared', *, reset='soft', init_beta=0.8, knee_m=0.5)(currents)`；独立持续膜电位双时间常数算子，支持 2C（`shared` $1C$、`polarity` $2C$、`magnitude_pwl` $2C$ 连续奇对称对照）与 3C 锁存扩展（`event` $2C$、`polarity_latch` $3C$、`magnitude_pwl_latch` $3C$），不修改任何冻结 v1 文件。 |
| [SHD v2 诊断入口](../../ptc_lif/shd_v2.py) | `python -m ptc_lif.shd_v2 {pilot,pilot_3c,formal,test} --cache ... [--out results/shd-v2] --seeds ...`；复现 B1 骨干，内置无标签训练侧中位数 `knee_m` 校准、100% 步长暴露审计与保均值闭环重放（`pilot_3c` 显式对齐 `clip_grad_norm_(foreach=False)`）。 |

## B. 正在演进的模块

- [SHD v2 2C 3 种子正式测试](../Results/SHD_v2_2C_3种子正式测试结果.md)与 [Pilot 诊断](../Results/SHD_v2_Pilot诊断结果.md)：独立单测 [test_neuron_v2.py](../../tests/test_neuron_v2.py)（8/8）与 [test_shd_v2.py](../../tests/test_shd_v2.py)（3/3）共 11/11 全过，未修改任何冻结 v1 文件。在配对正式种子 `0–2`（`clip_foreach=False`）下完成 9/9 验证审计（100% 步长曝光 `48.2%–53.1%` 零饱和）及独立官方测试（2,264 样本）：`v2:shared` 逐样本复现冻结 B1（`64.18% / 65.15% / 62.77%`，均值 `64.03%`），`v2:magnitude_pwl` 均值 `64.93%`，**`v2:polarity` 均值 `65.74%`**，配对优势 `polarity − shared = +1.71 ± 0.44 pp`（95% $t$ 区间 `[+0.61, +2.81]`，3/3）且 **`polarity − magnitude_pwl = +0.81 ± 0.07 pp`（95% $t$ 区间 `[+0.64, +0.98]`，3/3，逐种子 `+0.80 / +0.75 / +0.88 pp`）**，首次在 SHD 官方测试集上于等参均衡曝光对照下确立清晰的极性净优势；同时在 Pilot 中证实 3/3 种子均存在跨种子稳健的逆极性权重—衰减耦合（$\operatorname{corr}(\Delta\beta, A_I) = -0.627$，$\operatorname{corr}(\Delta\beta, A_{\text{out}}) = +0.452$）及约 500 ms 处发声/拖尾极性反转。另完成 3C Seed 100 验证 Pilot：`v2:event` 79.84%（逐比特复现 B1）、`v2:magnitude_pwl_latch` 80.49%、`v2:polarity_latch` 81.47%（重放 +20.08 pp，领先 `magnitude_pwl_latch` +0.98 pp）。
- [B3 结果](../Results/SHD_B3_结果.md)：保均值重放 `on − mid` 为 +15.59 pp（95% 配对区间 [+12.81, +18.38]），`mid − d0` 为 +2.77 pp [+2.27, +3.26]；恢复 20 步后短窗仍有分歧。校准 pilot 和十个正式种子均通过双符号门暴露审计；独立官方测试 `polarity − magnitude_calibrated` 为 +0.13 pp [−0.39, +0.65]，未确立实用优势或等效。解析探针通过，真实 SHD 复位不变。B4、B6 循环骨干和流式实现尚待实施，见[阶段实验方案](../阶段实验方案.md)。
- B5 已实现标准复位负对照、混合镜像 reset 与三门配对训练，按先 pilot、再正式、最后独立测试的顺序运行。合成路由验收中正确门 4/4，另一签名门及事件门至多 2/4。种子 100 pilot 和 30 次正式训练均完成，所有暴露审计通过。两种签名门各 10 次验证重放均显示只有异号发放位置才有单步效应；闭环换门也会降低各自验证准确率。独立官方测试 `spike_sign − residual_sign` 为 −0.155 pp（95% 配对区间 [−0.535, +0.226]），没有建立实用优势或近似等效；见 [B5 实验记录](../Results/SHD_B5_结果.md)。
- [B0 测试](../../tests/test_neuron.py)锁定前向轨迹、约束退化、镜像任务判别和代理梯度。
- B1 的官方训练缓存含 6,931 条训练、1,225 条验证；15 次 pilot 选出增益 4，九组确认通过分支审计。30 次正式训练及其检查点验收完成后才准备官方测试，单次覆盖 2,264 条样本。B2 的同参数量 `magnitude` 对照已完成十次训练与同一官方测试，`polarity − magnitude` 为 +1.20 个百分点（95% 配对区间 [+0.56, +1.84]）。幅度门约 91% 的发放条件下饱和；详见 [B2 实验记录](../Results/SHD_B2_magnitude_结果.md)。[验证集重放](../Results/SHD_B2_重放结果.md)已完成：固定状态下 0.198% 的三值发放改变，闭环关门使同一 checkpoint 的验证准确率下降 18.36 个百分点。这是训练后干预，不等于重训差值，也不直接解释 B1 全部测试增益。
- [A0 测试](../../tests/test_fast_weights.py)锁定四格读回和负对照。[A1](../Results/A1_快权重结果.md)已完成八种合成负载／改写配置；主配置三值 delta 的 Top-1 为 97.08%，但绝对平方误差交互为 −0.7689（95% 配对区间 [−0.7813, −0.7565]），不支持相互增强。含 `unsigned` 同位置对照与追加改写诊断。[结果解读](../Results/A1_结果解读.md)补齐了「为什么最好的格子与负交互同时成立」：误差分解显示 −0.7098（92%）落在不影响 argmax 的公共偏置项，Top-1 侧交互（+2.35 pp）在 η=0.5 时变为 −0.05 pp，不可报为协同。Gram 谱不能判定逐键 delta 的稳定域，见 [A2 方案](../Plans/A2_实验方案.md#L78-L89)；正式 A1 数值不变。尚未接 SHD 或端到端注意力；若继续验证，应预先选定任务、指标和对照。
- [A2 结果](../Results/A2_快权重结果.md)：12 配置、54 物理格全部完成。主配置 TD 相对 TA 的严格改写提升 +58.62 pp，但旧键保持相对 BD 和 TA 的两项门槛均未达。保留同位置无符号对照、负载／步长、写序与重叠面板，不用最佳格替代预设判定。A2 不改 A0/A1 接口、不接 SHD。
- [独立验收](../../tests/test_stage_acceptance.py)锁定反向路径、负相似度下的写入顺序，以及 CPU／CUDA 一致性。没有增加依赖或生成训练产物。

## C. 耦合点

- 神经元每次前向从零开始。历史发放决定下一拍衰减，且不经门控选择或复位减项反传；电位主路径和衰减参数保留梯度。调用者需让神经元与输入位于同一设备。无全局状态或固定设备。
- 快权重每次调用从零矩阵开始；各查询读本情节同一份最终状态，不触发写入。零键跳过、零查询读零。值的浮点 dtype 决定计算精度。快权重和 PTC-LIF 不互相调用。A1 固定 CPU FP64、情节生成种子 `2026`、配对 bootstrap 种子 `2027`；输出仅包含合成结果，不依赖 SHD 缓存。
- A2 不复用 A1 随机流、缓存或输出。冻结文件为 [A2 配置](../Plans/A2_frozen.json)，CPU FP64、线程 2、batch 64；正式生成流绑定载荷与情节 ID，bootstrap 在同载荷内共用索引。`run` 从本地冒烟目录核对实现、锁文件与方案；必须用未占用的 `run-id`。正式[汇总](../../results/fast-weights-a2/v1/formal-20261206-v1/summary.json)和数组在忽略目录，能独立复核。
- 训练的 epoch 顺序由种子和轮次确定；恢复使用原设备、配置和缓存，输出目录由单进程持有。电量和信号只能请求在安全边界停机，不能拦截硬断电。
- B5 复用 B1 的 `cuda:0`、切分、初值、数据顺序与优化配置，另生成按官方来源／样本 ID 固定的 Bernoulli 掩码表。`mixed` 只反射发放残差；门选择与复位使用截断梯度，反传电位主路径斜率为 1。标准行的零残差两种符号门都读事件保持率。训练输出绑定源码、设备、切分与掩码指纹；禁止复用 B1/B3 输出。独立复算走 [B5 复核脚本](../verify_b5_results.py)。
- B3 复用 B1 的 `cuda:0`、训练指纹、切分、配对初始化和种子顺序。三个训练侧 `event` 末轮模型校准得到的 `gate_m/h` 是固定 FP32 缓冲区（1 KiB），同步保存于最佳和末轮 checkpoint；门读截断梯度的残差。B3 使用独立的[冻结清单](../../results/shd-b3/freeze.json)、[重放计划](../../results/shd-b3/replay/replay-plan.json)和[校准封存](../../results/shd-b3/magnitude/calibration-complete.json)。修改绑定项需换新目录。

### 变更与验收记录

- B5 新增 26 项单测，覆盖解析路由、CUDA FP32 轨迹与梯度、真实训练前的精确续跑验收、暴露和重放、阶段隔离；同批真实标准行冒烟通过。完成 3 次 pilot、30 次正式训练、20 次验证门交换及独立官方测试，按哈希复核封存并复算主区间。完工后全仓 148 项通过，1 项可选 HDF5 跳过。
- A2 完成 34 个快权重测试、无评分冒烟、完整矩阵和异目录复跑；129 个数组包的内容哈希及统计、验收记录一致。从正式产物独立复算全部摘要，288 个「物理格×审计情节」的 NumPy 账本核对通过。全仓 122 项通过，1 项可选 HDF5 测试跳过。
- B3 完成 10 个验证重放、1 次诊断和 10 次正式重训、独立官方测试及分数探针。共享神经元和训练工厂只扩展可选校准分支，原 B1 队列及 checkpoint 格式兼容。冻前、完工后全套 110 项单测通过；独立复算配对区间与门暴露，新旧产物按哈希核验。
- B0 将三种衰减约束实现为同一前向接口；固定输入的镜像子集中，`shared` 与 `event` 在极性教师标签上的最大正确数为 34/50，`polarity` 能复现 50/50。这只验证表达能力，不是训练收益。
- A0 的碰撞探针中，二值／加法、二值／delta、三值／加法、三值／delta 的平均逐查询平方 L2 误差依次为 1、1、0.25、0.15625。三值 delta 校正了最后写入的键，但旧键误差增加；在这个探针上，`unsigned` 也可得到与三值相同的结果，故不能把改善单独归因于负号乘加。
- 合成阶段新增两个独立接口，未更改已有契约。原 22 项 B0/A0/独立验收测试均通过。A1 新增批量读回和独立统计入口，不改动原 A0；全套 76 项通过，八组汇总与区间独立复算、87 个情节独立重放，完整复跑的两个输出 SHA-256 一致。A1 的两个解读脚本不写结果文件、不改正式产物；它们逐元素复算 `summary.json` 的主配置（最大偏差 8.9e-16），因此图与文中的事后量可追溯到同一批 1,024 个情节。
- 可中断阶段验收模拟时限、低电量、Ctrl+C 请求、正式计划冻结、训练/验证恢复和写失败保护。用极小合成缓存在本机 CUDA 上实际暂停并续跑，最终权重及验证历史与不中断一致。真实 B1 复验完整 44 项单测通过，包括 HDF5、CUDA 和分支审计；已用 30 条测试记录独立复算主对比。B1 训练代码和锁文件的运行前后指纹一致。B2 新增幅度门控的手算、配对初始化、可续跑和测试隔离校验；合成 CUDA 续跑与不中断一致。重放阶段全套 63 项单测通过；真实重放逐批复现原始前向，独立核验十个种子的结果与 128 个 B1 文件哈希。验收命令：

```powershell
uv run --locked --offline --with h5py python -m unittest discover -s tests -v
```
