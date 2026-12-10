# PolarAttn v2 · 免 Softmax 主体算子与负权重噪声治理结果

> **定位与边界**：承接 [备忘录](../../../备忘录.md)（BSA 三值保号 + SpikingLM 免 Softmax 行最大位移）与 [E1 3 种子确认结果](PA_v2_E1_核心6臂3种子正式确认结果.md)，本报告记录 4 个**完全消去 `softmax`（零浮点 `exp`、零浮点除法）**的噪声治理算子在 [attention_v2.py](../../polarattn/attention_v2.py) 中的实现、合成验收（[test_attention_v2.py](../../tests/test_attention_v2.py) 12/12 通过）以及在 **E1 公版字节级因果 LM（Seed 0, 5,000 步 + 95.1 万封存外评字节）** 与 **D4 `d4_signed`（Seed 0, 20 轮）** 上的双线对照结果。机器汇总位于本地 gitignored 路径 `PolarAttention/results/pa-e1-v2/summary_sf4_L2_s5000_seeds0.json`（SHA-256: `37565bbae1ce0819feace30a071fe3fe5a89e6bec5d7b49b4521289d41d1afbd`）与 `PolarAttention/results/pa-d4-v2/summary_sf4.json`（SHA-256: `aef6af94b425bc222793a8a8dc3cadd96e579ce301712ffd9590f2589e69afad`）。全程未修改任何 v1 冻结源码或结果目录。

---

## 1. 四种免 Softmax 候选算子定义

统一复用 PolarAttn v2 的无参数 `QK-RMSNorm` 与三值硬量化 `S`（$q_i, k_j \in \{-1, 0, +1\}^{d_h}$，$r_0=0.20$），记整数点积 $A_{ij} = \langle q_i, k_j\rangle \in \mathbb{Z}$、共激活整数点积 $C_{ij} = \langle |q_i|, |k_j|\rangle \in \mathbb{Z}_{\ge 0}$，定义免除法的行有界 2 次幂移位归一化原语：

$$\operatorname{Shift2Max}_j(x_i) = \frac{2^{x_{ij} - M_i}}{2^{\lceil \log_2 \sum_{k\in J_i} 2^{x_{ik} - M_i} \rceil}}, \qquad M_i = \max_{k\in J_i} x_{ik}$$

行质量严格落在 $(0.5, 1.0]$（根治 v1 `max_gap2` 与 SpikingLM 无归一导致的长序列膨胀），反向采用精确平滑底-2 Softmax 导数（根治 v1 `pow2_l1` 停梯度噪声放大）。四候选为：

1. **`v2:S×exp2_intshift`**（0 增参，**100% 纯整数位移**）：$w_{ij} = \operatorname{Shift2Max}_j(A_{ij})$。前向零 `exp`、零浮点除法、零 $\tau$ 乘除；负点积 $A_{ij} < 0$ 直接被指数右移压至 0（纯键抑制，零负权重噪声）。
2. **`v2:S×polar_diff_pow2_t`**（每层增 $T\times H$ 标量门 $\lambda_{t,h}=\sigma(\alpha_{t,h})\in(0,1)$，初值 $0.15$）：$w_{ij} = \operatorname{Shift2Max}_j(+s^{(2)}_{ij}) - \lambda_{t,h}\operatorname{Shift2Max}_j(-s^{(2)}_{ij})$，$s^{(2)}=A/(\tau\ln 2)$。正负两支各自独立竞争且各自 2 次幂移位归一，弱负噪声被右移压零，强异号冲突受控减值。
3. **`v2:S×polar_diff_intshift`**（同上，**全整数位移**）：$w_{ij} = \operatorname{Shift2Max}_j(+A_{ij}) - \lambda_{t,h}\operatorname{Shift2Max}_j(-A_{ij})$。
4. **`v2:S×coact_polar_intshift`**（0 增参，纯整数共激活路由 × 极性门）：$w_{ij} = \operatorname{Shift2Max}_j(C_{ij})\cdot\frac{A_{ij}}{C_{ij}+1}$，借用 `quantize` 的双尾事件路径反传 $C_{ij}$ 梯度。

---

## 2. 双线实测全景表（Seed 0，与同种子浮点 Softmax / 早期算子并排）

| 算子 | 前向硬件形态 | E1 内部 Val NLL ↓ | **E1 封存外评 NLL ↓** | E1 外评 Acc ↑ | D4 `d4_signed` Acc ↑ | D4 NLL ↓ | E1 行 $L_1$ | E1 `cos(mV,ctx)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *参考：`v2:C×softmax`* | *连续 + 浮点 Softmax* | *1.6089* | *1.6680* | *49.84%* | *98.19%* | *0.1082* | *1.000* | *+0.696* |
| *参考：`v2:S×softmax`* | *三值 + 浮点 Softmax* | *1.7306* | *1.7842* | *46.51%* | *93.90%* | *0.2439* | *1.000* | *+0.711* |
| *参考：`v2:B×softmax`* | *二值 + 浮点 Softmax* | *1.7489* | *1.8002* | *46.20%* | *92.29% (3s)* | *0.2223* | *1.000* | *+0.713* |
| *参考：`v2:M×softmax`* | *折叠 + 浮点 Softmax* | *1.8214* | *1.8696* | *44.59%* | — | — | *1.000* | *+0.787* |
| **`v2:S×exp2_intshift`** | **纯整数位移（0 `exp`/0 除/0 $\tau$ 乘）** | **1.7416** | **1.7931** | **47.76% (val)** | **94.53%** | 0.2376 | 0.737 | +0.735 |
| **`v2:S×polar_diff_intshift`** | 纯整数位移 + $\lambda_{t,h}$ 差分门 | **1.7445** | **1.7972** | **47.76% (val)** | 83.01% | 0.4139 | 0.692 | +0.707 |
| `v2:S×exp2_pow2_t` | 温度对齐 2 次幂移位 | 1.7553 | 1.8090 | 47.45% (val) | — | — | 0.734 | +0.680 |
| **`v2:S×polar_diff_pow2_t`** | 温度对齐 2 次幂移位 + $\lambda_{t,h}$ 差分门 | 1.7626 | 1.8132 | 47.25% (val) | **97.61%** | **0.1507** | 0.696 | +0.659 |
| **`v2:S×coact_polar_intshift`** | 纯整数共激活路由 × 极性门 | 1.9819 | 2.0187 | 40.94% (val) | **99.66%** | **0.0614** | 0.182 | −0.028 |
| `v2:S×sinh_cosh_pow2_t` | 2 次幂双曲保号移位 | 1.9852 (4k) | — | 41.00% (4k) | **99.85%** | **0.0407** | 0.356 | −0.002 |
| `v1:S×pow2_l1` | v1 旧停梯度移位 | 2.0154 (4k) | — | 40.06% (4k) | 74.22% | 0.5256 | 0.614 | +0.023 |

*(注：E1 表格中 `v2:C/S/B/M×softmax` 的外评 Acc 列引自同组 3 种子均值，新 4 臂列为 Seed 0 内部验证 Acc，NLL 均为严格同 Seed 0 直接对照。)*

---

## 3. 学到的门控 $\lambda_{t,h}$ 提供的直接机制证据

对 `polar_diff` 系列（全部 $(t, h)$ 统一初始化在 $\lambda^{(0)} = 0.150$）审计训练后实测门值，得到极为清晰的分层/分任务自组织行为：

- **在 E1 真实因果语言模型上**：
  - **第 0 层（字符拼写与局部词法组合）**：全部 16 个 `(slot, head)` 门值一致**向下关闭**，均值由 `0.150` 跌至 **`0.070`**（`polar_diff_intshift`，范围 `0.051–0.102`）与 **`0.074`**（`polar_diff_pow2_t`，范围 `0.064–0.085`）——网络自主关闭浅层负权重支路以消除无关历史字符噪声！
  - **第 1 层（更高层上下文语义路由）**：门值稳定维持在 **`0.134–0.139`**（范围 `0.118–0.152`），保留轻度差分降噪。
- **在 D4 `d4_signed` 双极性对抗任务上**：
  - 全部 16 个 `(slot, head)` 门值一致**向上张开**至 **`0.174–0.175`**（范围 `0.164–0.192`），使 `v2:S×polar_diff_pow2_t` 在免 Softmax 下拉升至 **`97.61%`**（比浮点 `v2:S×softmax` 高 **+3.71 pp**）。

---

## 4. 最终算子选型结论（PolarLM 主体算子拍板依据）

1. **通用语言模型主体免 Softmax 算子首选：`v2:S×exp2_intshift`**
   - 真正做到 **100% 消去 `softmax`、零 `exp`、零浮点除法、零 $\tau$ 乘除、零额外参数**（全由三值加减 + 整数右移构成）；
   - 将 **BSA 的无偏三值保号点积**与 **SpikingLM 的行最大整数位移**合二为一，并补齐了 **2 次幂行归一化**（$L_1\in(0.5, 1.0]$）与**平滑可微反向**；
   - 在 E1 封存外评上拿到 **`1.7931` nats**，仅落后精确浮点 `S×softmax`（`1.7842`）**`+0.0089` nats**，**直接反超精确浮点 `B×softmax`（`1.8002`）与 `M×softmax`（`1.8696`）**，且在 D4 `d4_signed` 上也略胜浮点 `S×softmax`（`94.53% vs 93.90%`）。
2. **需要同时兼顾“免 Softmax 语言建模 + 受控负权对抗”时的均衡候选：`v2:S×polar_diff_pow2_t`**
   - 位于双线 Pareto 膝部：D4 `d4_signed` 达 **`97.61%`**（+3.71 pp 优于浮点 `S×softmax`），E1 封存外评 `1.8132`（仍大胜浮点 `M×softmax` −0.056 nats）。
3. **明确排除 `coact_polar_intshift` 与 `sinh_cosh` 作为通用 LM 主体算子**：两者在 D4 专用双极性任务上均可接近满分（`99.66% / 99.85%`），但前者因 $|q|^\top|k|$ 折叠半空间、后者因负点积变减法噪声，在通用语言建模上落后 `exp2_intshift` 高达 **+0.20 至 +0.23 nats**。
4. **下一步**：建议对 **`v2:S×exp2_intshift`**（及对照 `v2:B×exp2_intshift`、`v2:M×exp2_intshift`）补齐 3 种子 E1 正式确认，并直接作为 **PolarAttn v2 定型主体算子**推进 **E2（接入 PolarLIF / PTC-LIF）**。
