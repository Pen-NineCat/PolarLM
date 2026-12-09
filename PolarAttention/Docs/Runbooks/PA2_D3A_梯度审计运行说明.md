# PA2 D3-A：冻结批次逐层梯度与位移审计运行说明

所有命令均在仓库根目录 `e:\Project\PolarLM` 下使用根环境 `.venv` 执行。D3-A 只读复用已封存的 `PolarAttention/results/pa2-v1-run` 与 `PolarEncoder/data/SST-2/train.tsv`，**不读取 `dev.tsv` 或 `test.tsv`，不修改任何冻结工件**。

## 1. 先跑合成单元测试与回归

```powershell
$env:PYTHONPATH='PolarAttention;PolarEncoder'
.venv\Scripts\python.exe -m unittest discover -s PolarAttention/tests -p "test_d3a_grad_audit.py"
.venv\Scripts\python.exe -m unittest discover -s PolarAttention/tests -p "test_paf*.py"
```

验收点：
- 15 个参数组（含 `qkv` 精确三等分为 `attn_q` / `attn_k` / `attn_v`）平方范数之和与全局范数完全一致；
- `g_total == g_CE + g_fr` 线性一致性相对误差 $\le 10^{-5}$；
- 零范数余弦分母显式跳过并计数、无 NaN；
- 模拟单步 AdamW 更新（冷启动步 1 与热启动续步）与真实 `AdamW.step()` 逐组 $L_2$ 吻合；
- `B×pow2_l1` 负支 CE 梯度严格为零。

## 2. 获授权后执行全量 10 种子 × 4 臂审计

按 [D3-A 绑定预案](../Plans/PA2_D3A_优化与梯度审计绑定.md)，输出至独立本地目录 `PolarAttention/results/pa2-v1-d3a/`（支持按种子续跑，已落盘的 `units/seed-*.json` 不会被覆写）：

```powershell
$env:PYTHONPATH='PolarAttention;PolarEncoder'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
.venv\Scripts\python.exe -m polarattn.d3a_grad_audit `
  --train-tsv PolarEncoder/data/SST-2/train.tsv `
  --training PolarAttention/results/pa2-v1-run `
  --output PolarAttention/results/pa2-v1-d3a `
  --batches 32
```

说明：
- 每个种子依次检查 `signed-pow2_l1`、`magnitude-pow2_l1`、`signed-max_gap2`、`binary-pow2_l1` 四臂的 `init`（Step 0 校准初态，校验与 `resume.pt['calibration']` 一致）与 `final`（Epoch 6 末态与保存的 AdamW 状态），每快照各跑 32 个固定训练批（2,048 条样本），并计算 `init → best` 与 `init → final` 累计参数位移。
- 完成后产出 `PolarAttention/results/pa2-v1-d3a/summary.json` 及 10 份逐种子 `units/seed-{0..9}.json`，再根据结果撰写 `PolarAttention/Docs/Results/PA2_D3A_梯度审计结果.md` 并决定是否另立 D3-B 单因素重训方案。
