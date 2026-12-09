# PA2 D3-B：单因素 Q/K 反向控制受控配对重训运行说明

所有命令在仓库根目录 `e:\Project\PolarLM` 下使用根环境 `.venv` 执行。D3-B 仅读取官方 `train.tsv` 的拟合/内部验证划分，输出至独立本地目录，**不修改 PA2/D1/PA-F/D3-A 冻结工件，不读取 `dev.tsv` 或 `test.tsv`**。

## 1. 先跑合成单元测试与回归

```powershell
$env:PYTHONPATH='PolarAttention;PolarEncoder'
.venv\Scripts\python.exe -m unittest discover -s PolarAttention/tests -p "test_d3b_retrain.py" -v
.venv\Scripts\python.exe -m unittest discover -s PolarAttention/tests -p "test_d3a_grad_audit.py" -v
.venv\Scripts\python.exe -m unittest discover -s PolarAttention/tests -p "test_paf*.py"
```

验收点：
- 同种子下 `D3BClassifier` 与 PA2 `FormalJob(seed, 'signed', 'pow2_l1')` 初始权重与校准逐位一致；
- 同权重下 `base`、`coact_bwd`、`qk_stop_embed` 的前向 logits、`rate_loss` 及全部硬码逐位一致；
- `coact_bwd` 对 `V`/`attn_out`/`ffn`/`deep`/`head` 梯度与 `base` 逐位一致，仅按 $D_{\text{act}}/D_{\text{coact}}\le 1$ 缩放 Q/K 梯度；
- `qk_stop_embed` 保持 `W_q`/`W_k`/`q_rho`/`k_rho` 梯度与 `base` 逐位一致，同时使 `embed_proj` 与 `token_embedding` 的 CE 梯度精确等于纯 `V+残差` 梯度；
- 通过 `polarenc.runner.train` 跑通合成 1 轮训练与原子续跑。

## 2. 获授权后执行 3 种子 Pilot（`0, 1, 2` × 2 干预臂 = 6 格）

```powershell
$env:PYTHONPATH='PolarAttention;PolarEncoder'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
.venv\Scripts\python.exe -m polarattn.d3b_retrain `
  --train-tsv PolarEncoder/data/SST-2/train.tsv `
  --pa2-training PolarAttention/results/pa2-v1-run `
  --output PolarAttention/results/pa2-v1-d3b-pilot `
  --seeds 0,1,2 `
  --variants coact_bwd,qk_stop_embed
```

说明：
- 每格训练 6 轮并自动执行内部活动率/双尾暴露审计、主干泄露线性探针（`mean_emb`、`mean_V`、`ctx_s`、`ctx_m`、`[mean_emb, ctx_s/m]`）和累计位移统计；
- 可直接与封存 `pa2-v1-run` 及 `pa-f-backbone-diag-v1` 中同种子 `0, 1, 2` 的 `S×pow2_l1`、`M×pow2_l1`、`S×max_gap2` 对照；如需在同目录另训 `base` 作复核，传 `--variants base,coact_bwd,qk_stop_embed`。
