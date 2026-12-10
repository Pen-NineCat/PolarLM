# PolarAttn：Q/K 极性与免 Softmax 注意力

PolarAttn 将两个常被一起改变的因素拆开：**Q/K 的双尾事件是否保留符号**，以及**把点积分数变成 V 聚合权重时，是控制绝对行质量，还是用行最大差增强竞争**。首轮先在同一轻量语言分类骨干上做等参重训，对照连续 Softmax；不以固定模型重放代替重训，也不把论文的视觉或硬件结果当成本项目已验证的结论。

## 文档入口

- [详细设计](Docs/Design/PolarAttn_详细设计.md)：张量契约、Q/K 码型、精确权重公式、代理梯度、校准、掩码与资源口径。
- [阶段实验方案](Docs/阶段实验方案.md)：推进顺序、停机、正式冻结及评估边界。
- [PA0–PA2 冻结候选](Docs/Plans/PA0-2_注意力冻结实验方案.md)：合成验收、内部 pilot、90 单元正式矩阵及固定特征补证。
- [全流程与端到端候选](Docs/Plans/PA-E2E_全流程测试方案.md)：合成恢复与评分验收、位置四格、下一 token 预测及可选 PTC-LIF。

- [PA0 运行说明](Docs/Runbooks/PA0_合成运行说明.md)与[验收记录](Docs/Results/PA0_E0_合成验收.md)：CPU/CUDA 合成训练、恢复、独立评分及复核。
- [PA1 运行说明](Docs/Runbooks/PA1_训练侧运行说明.md)与[训练侧记录](Docs/Results/PA1_SST2_训练侧记录.md)：真实规模计时、内部配对 pilot 与逐头准入。
- [PA2 正式预注册](Docs/Plans/PA2_正式预注册.md)、[训练运行说明](Docs/Runbooks/PA2_正式训练运行说明.md)与[训练封存](Docs/Results/PA2_SST2_训练进度.md)：90 格正式训练与内部审计。
- [PA2 官方 `dev` 执行绑定](Docs/Plans/PA2_官方dev评估绑定.md)、[独立运行说明](Docs/Runbooks/PA2_官方dev运行说明.md)与[正式结果](Docs/Results/PA2_SST2_官方dev结果.md)：90 格外评、配对统计及只读复核。
- [PA2 原因分析与诊断方案](Docs/Plans/PA2_原因分析与诊断实验.md)、[D1-A/B 重放结果](Docs/Results/PA2_D1_冻结重放结果.md)与[运行说明](Docs/Runbooks/PA2_D1_冻结重放运行说明.md)：固定分数和支持的内部诊断已完成；[PA-F 固定前缀新读出结果](Docs/Results/PA-F_固定前缀新读出结果.md)、[PA-F 补充分析与主干泄露诊断](Docs/Results/PA-F_补充分析与主干泄露诊断.md)、[D3-A 冻结批次梯度审计结果](Docs/Results/PA2_D3A_梯度审计结果.md)及[D3-B 单因素重训 Pilot 结果](Docs/Results/PA2_D3B_单因素重训Pilot结果.md)均已完成。
- [PolarAttn v2 干净算子设计](Docs/Design/PolarAttn_v2_干净算子设计.md)、[PA0-v2 验收与梯度检查结果](Docs/Results/PA0_v2_验收与梯度检查结果.md)、[D4 结构化绑定压力测试结果](Docs/Results/PA_v2_D4_结构化绑定压力测试结果.md)、[MNLI Seed 0 探索结果](Docs/Results/PA_v2_MNLI_Seed0探索结果.md)、[E1 Seed 0 13 臂结果](Docs/Results/PA_v2_E1_字节因果LM_Seed0结果.md)、[E1 3×2 因子 3 种子正式确认结果](Docs/Results/PA_v2_E1_核心6臂3种子正式确认结果.md)、[免 Softmax 与负权重噪声治理结果](Docs/Results/PA_v2_免Softmax与负权重噪声治理结果.md)、[E1 符号位置 8 格矩阵结果](Docs/Results/PA_v2_E1_符号位置8格矩阵结果.md)、[Route 1 全脉冲 21 臂正式训练 Seed 0 结果](Docs/Results/PA_v2_Route1_全脉冲17臂正式训练Seed0结果.md)与[Route 1 后续补充测试方案](Docs/Plans/Route1_后续多种子与深层扩展补充测试方案.md)：已完成独立 v2 算子实现、合成验收、梯度审计、D4（76 格）、MNLI 探索、免 Softmax 治理对照、E1 完整 3×2 3 种子封存外评确认（确立纯整数免 Softmax 算子 **`exp2_intshift`**）、E1 半连续 8 格位置矩阵以及真正全脉冲（零 `softmax`/零 `GELU`/零连续 `V`）21 臂 Seed 0 正式训练——确立全场第 1 构型 **`r1:S-QK`**（`QK=B`、线性通道 `E/V/F/D=S`，封存 test `1.8402 / 45.28%`），相对全单尾二值 `r1:BBBB`（`1.9830`）与全无符号双尾孪生 `r1:P-M-all-noQK`（`1.9837`）双双胜出 **`−0.143 nats / +3.9–4.1 pp`** 且反超全三值 `r1:SSSS`（`1.8684`），彻底排除了双尾梯度假象；机制验证已收口停机。
- [当前交接](Docs/Handoff/Current.md)：稳定接口、后续实施区与耦合点。

研究动机来自[项目备忘录](../备忘录.md)；工程接口与归档方式参考 [PolarEnc 交接](../PolarEncoder/Docs/Handoff/Current.md)。**PA0 合成流程已验收；PA1 仅使用训练文件，54 格已跑完，首个达标的共同 $\lambda=0.50$。PA2 90 格已封存并完成官方 `dev` 独立复核：两项主对比的实用性均未定；内部审计通过，外评活动率匹配有一组超界。** 原始数据、缓存、checkpoint 与评分明细只留本地，不改旧子项目的环境或冻结运行。
