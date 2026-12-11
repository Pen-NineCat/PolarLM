# PolarLIF 接入 Route 1 全脉冲因果 LM（站点 `E` 5 臂 5,000 步 Seed 0 正式结果）

> **实验定位**：在不修改任何已冻结文件（[neuron.py](../../../PolarLIF/ptc_lif/neuron.py) SHA-256 `a5994b53...` 与 [allspike_lm.py](../../polarattn/allspike_lm.py) 保持原封不动）的前提下，通过独立适配模块 [polarlif_lm.py](../../polarattn/polarlif_lm.py) 将 `PTCLIF` 以 **方案 A（保持 $T=1$，沿因果序列维 $L=64$ 递推）** 接入 Route 1 冠军 `r1:S-QK`（`E=S, QK=B, V=S, F=S, D=S, exp2_intshift`）的输入端站点 `E`，完整运行 B3 规范 5 臂阶梯对照：
> $$\texttt{stateless (r1:S-QK)} \;\longrightarrow\; \texttt{E\_shared} \;\longrightarrow\; \texttt{E\_event} \;\longrightarrow\; \texttt{E\_magcal} \;\longrightarrow\; \texttt{E\_polarity}$$
>
> **状态**：Seed 0 机制验证完成（单种子，正式统计置信区间待多种子补齐）。

---

## 1. 冻结配置与本地指纹

- **入口脚本**：[polarlif_lm.py](../../polarattn/polarlif_lm.py)（`VERSION = "pa-polarlif-lm-v1"`），单元测试 [test_polarlif_lm.py](../../tests/test_polarlif_lm.py)（8/8 通过）+ [test_allspike_lm.py](../../tests/test_allspike_lm.py)（7/7 通过）。
- **骨干与超参**：`T = 1, L = 64, n_layers = 2, width = 128, heads = 4, ff_width = 256`，`exp2_intshift`，`max_steps = 5000`，`eval_every = 1000`，全量 `internal_val`（36,434 窗 / 1,165,819 目标）选模，单次评估封存 `heldout_test`（29,713 窗 / 950,772 目标）；`lr = 2e-3`（余弦退火），`rate_lambda = 0.50`（目标发火率 `0.200`），`lif_module.*` 权重衰减 `0.0`，其余参数 `0.01`，确定性 FP32（RTX 4060 Laptop GPU）。
- **本地原始产物**（gitignored）：`PolarAttention/results/pa-polarlif-e-formal/summary_lif_e_full_T1_L2_s5000_seeds0.json`
  - **SHA-256**：`abc332a2a9123235aba0b7c301ebd7fdd6cfb02399f8c5b64c6ddbba37ac76f4`
  - **总耗时**：4,535.4 s（约 75.6 分钟）

---

## 2. 完整 5 臂结果（Seed 0，全量验证与封存测试）

| 臂名 | 参数量（增量） | `val_nll` | `val_ppl` | `val_acc` | **Test NLL** | **Test PPL** | **Test Acc** | 相对 `stateless` Test $\Delta$NLL | 相对 `E_shared` Test $\Delta$NLL | `E` 发火率 / 负支 | $\beta_0 / \beta_+ / \beta_-$ ($\overline{\lvert\Delta\beta\rvert}$, $\max$) | 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `lif:stateless`（`r1:S-QK`） | 371,746 (+0) | 1.7915 | 6.00 | 46.60% | 1.8402 | 6.30 | 45.28% | 0.0000 | +0.0579 | 0.200 / 50.1% | — | 455s |
| **`lif:E_shared`** | **371,874 (+128)** | **1.7275** | **5.63** | **48.25%** | **1.7823** | **5.94** | 46.75% | **−0.0579** | **0.0000** | 0.201 / 50.3% | 0.703 / 0.703 / 0.703 (0.000, 0.000) | 799s |
| `lif:E_polarity` | 372,130 (+384) | 1.7339 | 5.66 | 48.10% | 1.7895 | 5.99 | 46.65% | −0.0508 | +0.0071 | 0.201 / 50.4% | 0.692 / 0.766 / 0.759 (0.091, 0.338) | 1351s |
| `lif:E_magcal` | 372,130 (+384) | 1.7400 | 5.70 | 48.19% | 1.7933 | 6.01 | **46.83%** | −0.0469 | +0.0110 | 0.201 / 50.7% | 0.697 / 0.678 / 0.837 (0.177, 0.576) | 1009s |
| `lif:E_event` | 372,002 (+256) | 1.7400 | 5.70 | 48.23% | 1.7964 | 6.03 | 46.77% | −0.0438 | +0.0141 | 0.201 / 50.0% | 0.691 / 0.770 / 0.770 (0.000, 0.000) | 921s |

> **参考对照（同数据划分、同 Seed 0，来自 [Route 1 报告](PA_v2_Route1_全脉冲17臂正式训练Seed0结果.md)）**：
> - `r1:BBBB`（全二值全脉冲）：Test NLL `1.9830` / PPL `7.26` / Acc `41.41%`
> - `r1:SSSS`（全三值全脉冲）：Test NLL `1.8684` / PPL `6.48` / Acc `44.72%`
> - `ref:C_gelu_softmax`（稠密 FP32 连续上界）：Test NLL `1.5333` / PPL `4.63` / Acc `53.77%`

---

## 3. 健康度与对齐审计

- **基线逐位复现**：`lif:stateless` 复现 Route 1 冠军 `r1:S-QK` 至小数点后 4 位完全一致（Val `1.7915 / 46.60%`，Test `1.8402 / 45.28%`）。
- **零发火率混杂**：5 臂共 40 个（臂×站点）在全量验证集和封存测试集上**全部严格锁在 `0.1992–0.2008`**，`Q/K` 负支 0.0%，全部三值站点负支 `48.2%–51.1%`，无任何崩塌。
- **PTCLIF 动力学健康**：4 个 LIF 臂的代理梯度覆盖率 `46.5%–47.2%`（超界死区 `5.7%–5.9%`），软复位残差均值 `0.412–0.423`，零残差率 $< 4 \times 10^{-7}$；`E_polarity` 与 `E_magcal` 均学出显著通道分化（$\overline{\lvert\Delta\beta\rvert} = 0.091 / 0.177$，$\max = 0.338 / 0.576$）。

---

## 4. 两项核心机制结论

### 结论 1（重大正向突破）：沿序列维 $L$ 接入三值泄漏 LIF 使全脉冲语言模型首次跌破 `6.00 PPL`
- 仅在输入端 `E` 增加 **+128 个标量衰减参数（+0.034% 参数量、零额外矩阵乘、严格同发火率 `0.200`）**，`lif:E_shared` 就将全脉冲模型在封存 3 作者测试集上从 `1.8402 (PPL 6.30, 45.28%)` 推至 **`1.7823 (PPL 5.94, 46.75%)`**（**`−0.0579 nats / −0.36 PPL / +1.47 pp`**），相对全二值 `r1:BBBB` 累计领先 **`−0.2007 nats (+5.34 pp)`**，缩小了与稠密 FP32 `GELU+Softmax` 基线约 **19%** 的剩余差距。
- 物理机制清晰：字节流进入注意力前是孤立单字节；在 `E` 引入跨 token 因果三值 LIF 膜电位 $U_l = \beta_c V_{l-1} + I_l$（学出均保持率 $\beta_0 = 0.703$，等效局部窗口 $\tau \approx 2.8$ 字节），相当于零额外矩阵乘构建了一层脉冲多字节局部时序积分前端。

### 结论 2（关键负向/反事实归因）：在输入端 `E`，动态/极性门控衰减（`event / magcal / polarity`）未超越固定逐通道衰减（`shared`）
- 本次严格遵循 B3 阶梯对照避免了严重误判：若只对比 `stateless`（`1.8402`）与 `E_polarity`（`1.7895`），会误以为极性衰减带来 `−0.0508 nats` 收益；但完整 5 臂证明 **100% 以上的增益来自跨 token 三值 LIF 膜记忆本身（`E_shared = 1.7823`）**。
- 3 个引入离散滞后门控的变体在封存测试 NLL 上全部略劣于 `E_shared`：`E_polarity`（`+0.0071`）< `E_magcal`（`+0.0110`）< `E_event`（`+0.0141`）；且在 1,000→5,000 步的完整验证曲线上，`E_shared` 从第 2,000 步起单调甩开其余三臂。
- **机理诊断**：
  1. 在 `E` 端（嵌入空间），单通道正负号本身没有固定语义（旋转可变），输入整合最需要干净的线性时不变（LTI）多尺度指数滤波（`shared`）。
  2. `PTCLIF` 的 `event / magcal / polarity` 在前向按截断梯度的离散发放跳变切换 $\beta$（`previous_spike.detach()`），在未传梯度的状态跳变下引入了偏置 BPTT 噪声；`E_event` 强行把发放后保持率推高到 `0.770`（相对静默 `0.691`），反而劣化了 NLL（`+0.0141`）；`E_polarity` 与 `E_magcal` 虽部分缓和了 `E_event` 的损失（分别回补 `−0.0069` 和 `−0.0031`），但仍不敌干净的 `E_shared`，且 `E_polarity` vs `E_magcal` 呈交叉（NLL `−0.0038` 略优、Acc `−0.18 pp` 略劣），与 SHD B3 结论高度一致。
  3. 这同时也提示：**如果极性依赖遗忘真正在语言模型中有独立价值，它更可能出现在经过注意力/FFN 语义对齐后的深层状态位（如站点 `D` 或更深层残差状态）**，而非旋转无语义的原始嵌入端 `E`——后续可在站点 `D` 验证该假设。
