# PA2 D3-A：冻结训练批次逐层梯度与位移审计（预案与绑定）

本预案承接 [PA2 原因分析与诊断实验 §3 D3](PA2_原因分析与诊断实验.md#3-按-d1-结果触发的补证) 与 [PA-F 补充分析与主干泄露诊断](../Results/PA-F_补充分析与主干泄露诊断.md)，仅覆盖 **D3 第一阶段（D3-A：不重训的冻结批次逐层梯度、裁剪、位移与 AdamW 更新审计）**。**本阶段不启动任何重训，不修改任何冻结文件或运行目录，不读取官方 `dev` 或 `test`。**

## 1. 要判别的两个核心问题

[主干泄露诊断](../Results/PA-F_补充分析与主干泄露诊断.md#33-端到端三臂横向对照为什么-pa2-中-spow2_l1-反而落后于-mpow2_l1-与-smax_gap2)发现：在全部 10 个配对种子上，`S×pow2_l1` 的注意力净增量（`+3.18 pp`）显著大于 `M×pow2_l1`（`+0.97 pp`）和 `S×max_gap2`（`+1.25 pp`），但其零注意力嵌入主干 `mean(emb)` 反而落后 `4.02 / 4.52 pp`。D3-A 旨在无需重训的情况下直接区分两条竞争解释：

- **假设 H1（全局梯度裁剪导致的嵌入层梯度饥饿）**：若 `S×pow2_l1` 的 $Q/K$（或特定层）预裁剪梯度范数在 **Step 0 同初态**即显著膨胀，主导全局范数并触发强裁剪（$\kappa = \min(1, 1/\|g_{\text{tot}}\|_2)$ 远小于另外两臂），从而按比例压低传向 `token_embedding` 与 `embed_projection` 的有效梯度及累计参数位移，则支持优化/裁剪干扰。
- **假设 H2（训练轨迹中的表征分工 / 任务卸载）**：若 Step 0 同初态下各臂到达嵌入层的有效梯度与 AdamW 步长相近，差异仅在训练后期出现，且嵌入层并非被裁剪压死而是因任务梯度自身减弱（CE 梯度变小或与 $L_{fr}$ 反向抵消），则更支持轨迹期分工/卸载或代理梯度差异。

## 2. 冻结输入、快照与分组口径

- **依赖封存**：PA2 正式训练目录 `PolarAttention/results/pa2-v1-run`（`plan_id` `6dcde2fb2e3748ad7803bff512052168268ec359a8cee8aa4f4ccaae43fa7ee4`，`seal_id` `29b59d2547cc159cd442b5c85fa12d50325672e57825a2a7dff21f157d755346`）与官方 `PolarEncoder/data/SST-2/train.tsv`（严格校验 `data_binding` 与 `resume.pt` 哈希）。
- **审计矩阵**：全部 10 个配对种子（`0–9`）× 4 个冻结臂（40 格）：
  - 主对比三臂：`signed-pow2_l1`（`S×P`）、`magnitude-pow2_l1`（`M×P`）、`signed-max_gap2`（`S×X`）；
  - 单侧二值对照：`binary-pow2_l1`（`B×P`），用于在同 `pow2_l1` 映射下区分“双尾引入”与“保号引入”。
- **每个单元格检查两类冻结快照**：
  1. **`init`（Step 0 校准初态）**：按 [runner.py](../../../PolarEncoder/polarenc/runner.py#L260-L272) 精确重建同初值并用训练校准集校准，逐项核对 `resume.pt['calibration']`；在 `order_for_epoch(n_train, seed, 0)` 的前 **32 批**（批 64，共 2,048 条拟合样本）执行冻结前/反向审计。
  2. **`final`（Epoch 6 末态）**：读取 `resume.pt['model']` 与 `resume.pt['optimizer']`（仅在内存深拷贝上测算单步 AdamW 更新，不回写 checkpoint）；在 `order_for_epoch(n_train, seed, 5)` 的前 **32 批**（2,048 条拟合样本）执行同一套冻结前/反向审计。同时读取 `resume.pt['best']['model']`，计算 `init → best` 与 `init → final` 的逐组累计参数位移 $\|\Delta\theta\|_2$ 与相对位移 $\|\Delta\theta\|_2/\|\theta_{\text{init}}\|_2$。
- **15 个互斥且完备的参数组（覆盖 100% 可训练参数）**：
  `token_embedding`、`position_embedding`、`embed_proj`、`embed_rho`、`attn_ln`、`attn_q`（`qkv[0:128]`）、`attn_k`（`qkv[128:256]`）、`attn_v`（`qkv[256:384]`）、`q_rho`、`k_rho`、`attn_out`、`ffn`（`ff_norm`/`fc1`/`fc2`）、`deep_proj`、`deep_rho`、`head`。每批强校验 $\sum_g \|g_g\|_2^2 = \|g_{\text{tot}}\|_2^2$。

## 3. 逐批测量指标与数值守门

对每个固定训练批（批 64，确定性 CUDA FP32、关闭 TF32/AMP，严格使用 PA2 的 $\lambda=0.50$、裁剪上限 `1.0`、AdamW `lr=3e-4`、`betas=(0.9, 0.999)`、`eps=1e-8`、`wd=0.01/0.0`），在同一批上独立做三次零突变反向传播：`CE`、$\lambda L_{fr}$、`total = CE + \lambda L_{fr}`：

1. **线性一致性守门**：校验 $\|g_{\text{tot}} - (g_{\text{CE}} + g_{\text{fr}})\|_2 / \max(1, \|g_{\text{tot}}\|_2) \le 10^{-5}$，且所有梯度与损失均有限。
2. **裁剪与范数分解**：记录全局预裁剪范数 $\|g_{\text{tot}}\|_2$、裁剪比例 $\mathbf{1}[\|g_{\text{tot}}\|_2 > 1]$、裁剪缩放因子 $\kappa = \min(1, 1/\|g_{\text{tot}}\|_2)$；每组记录预裁剪范数（`CE`、`fr`、`tot`）、**平方范数占比** $\|g_{\text{tot},k}\|_2^2 / \|g_{\text{tot}}\|_2^2$（精确定位是谁拉爆全局范数）、**裁剪后有效范数** $\kappa\|g_{\text{tot},k}\|_2$ 与 $\kappa\|g_{\text{CE},k}\|_2$。
3. **梯度覆盖率与方向夹角**：每组记录非零梯度元素占比（`token_embedding` 另单独统计**本批实际出现词 ID 行**的非零梯度覆盖率，避免被未出现词稀释）；记录 $\cos(g_{\text{CE},k}, g_{\text{fr},k})$ 时**显式排除任一范数为零的批次并报告有效分母批数**。
4. **实际 AdamW 单步更新与二阶矩**：不拿梯度范数直接代替实际更新；在拷贝出的优化器状态（`init` 用冷启动步 1，`final` 用 `resume.pt['optimizer']` 步 5,689）上计算每组真实单步增量 $\|\Delta_{\text{AdamW}}\theta_k\|_2$ 与相对增量 $\|\Delta_{\text{AdamW}}\theta_k\|_2 / \max(\|\theta_k\|_2, 10^{-12})$，另报告 `final` 优化器保存的 `sqrt(exp_avg_sq)` RMS。
5. **量化器分支覆盖与正/负支 CE 梯度**：对 `embed`、`q`、`k`、`deep` 记录激活率与代理窗口覆盖率（`near_pos`、`near_neg`）；并在 `U_Q`、`U_K` 上分别计算 CE 回传落在**正支代理邻域**（$|U-\theta|<h$）与**负支代理邻域**（$|U+\theta|<h$）的梯度 $L_2$ 范数与非零占比（`B` 臂负支必严格为零）。

## 4. 统计口径与进入 D3-B 的准入条件

- **配对统计**：全部对比均以 10 个配对种子为重复单位，报双侧 95% Student 区间（$df=9$）及正/负种子数；32 批先在单元格内汇总，不把批数当独立样本。主对照为 `S×P − M×P`、`S×P − S×X` 及 `S×P − B×P`。
- **进入 D3-B 的准入条件**：只有当 D3-A 在 10 个种子上复核到**方向一致、可定位到具体参数组与机制的系统性梯度/裁剪/更新差异**，才单独拟定并申请授权 **D3-B 单因素小配对重训**。若查代理梯度与查裁剪帽均有线索，**必须拆成两个独立单因素实验**（固定硬前向单改代理，或固定代理单改裁剪帽/分层裁剪），不得同时改动两项。
- **产物边界**：输出落盘到全新本地目录 `PolarAttention/results/pa2-v1-d3a/`（含逐种子 JSON 与总 `summary.json`），正式结果另写 `PolarAttention/Docs/Results/PA2_D3A_梯度审计结果.md`；不改变 PA2 或 PA-F 的历史结论。
