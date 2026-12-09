"""A1 的事后探针（非预注册）：读回误差去哪儿了、delta 的步长是否越界。

A1 的协议把写入步长固定为 1，主指标是负的平方 ℓ2 误差，交互量为
$\mathcal I=(M_{\text{三元},\delta}-M_{\text{三元},+})-(M_{\text{二元},\delta}-M_{\text{二元},+})$。
本脚本不改变那个结论，只回答两个"A1 表看不懂"的问题：

1. **误差里有多少是排序中性的。** 令 $p=\frac{1}{16}\sum_c(\hat v_c-y_c)$ 为 16 类的共同偏置，
   $f_c$ 为去掉 $p$ 后的类别特异部分，则 $e=16p^2+\sum_c f_c^2$。argmax 只看 $f$：
   加法写入会让所有类一起被抬高，误差很大但排序不受影响；delta 把这个偏置整体消掉。
   于是"平方误差对 delta 收益更大"可以完全来自 $16p^2$，与 Top-1 无关。

2. **步长 1 在哪些负载下越界。** 逐键 delta 校正的误差沿写入键 Gram 的特征方向按
   $(1-\eta\lambda)$ 迭代，需要 $0<\eta\lambda<2$。键宽 64、每键 8 个非零坐标时，
   $\lambda_{\max}$ 随逻辑键数上升；$N=32$ 起 $\eta=1$ 已越界，$N=64/128$ 更明显。
   这不是 A1 的错误，而是"固定步长 + 固定键宽"下负载曲线的解读边界。

运行：$env:PYTHONPATH="E:\\Project\\PTC-LIF"; .venv\\Scripts\\python.exe Docs/figures/a1_checks.py
"""

import sys
from pathlib import Path

# 允许按 README 的方式直接执行：uv run --locked --offline python Docs/figures/<name>
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from ptc_lif.fast_weights_a1 import D_VALUE, EPISODES, generate_episodes
from ptc_lif.fast_weights_batch import recall_batched

N_KEYS, BATCH, RESAMPLES = 32, 128, 5000
torch.set_num_threads(2)
torch.set_grad_enabled(False)
LABELS = torch.eye(D_VALUE, dtype=torch.float64)


def encode(raw, encoding):
    a = {"binary": raw > 0, "ternary": raw, "unsigned": np.abs(raw)}[encoding].astype(np.float64)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def readout(episodes, encoding, rule):
    read = np.empty((EPISODES, episodes.keys.shape[1], D_VALUE))
    for start in range(0, EPISODES, BATCH):
        span = slice(start, start + BATCH)
        keys = torch.from_numpy(episodes.keys[span])
        rows = torch.arange(len(keys))
        write_keys = keys[rows[:, None], episodes.write_ids[span]]
        write_values = LABELS[episodes.write_labels[span]]
        read[span] = recall_batched(write_keys, write_values, keys,
                                    encoding=encoding, rule=rule).numpy()
    return read


def split(read, targets):
    """返回 (16p^2, sum_c f_c^2)，两者之和即 A1 的平方误差。"""
    onehot = np.zeros_like(read)
    np.put_along_axis(onehot, targets[..., None], 1.0, axis=-1)
    deviation = read - onehot
    pedestal = deviation.mean(-1)
    return 16 * pedestal**2, ((deviation - pedestal[..., None]) ** 2).sum(-1)


def top1(read):
    maxima = read.max(-1, keepdims=True)
    return np.argmax(read >= maxima - 1e-12, axis=-1)


def paired(diffs):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2027, 32, 202])))
    samples = diffs[rng.integers(len(diffs), size=(RESAMPLES, len(diffs)))].mean(1)
    return diffs.mean(), np.quantile(samples, 0.025), np.quantile(samples, 0.975)


def error_decomposition():
    episodes = generate_episodes(N_KEYS, True, EPISODES)
    targets = episodes.targets
    cells = {}
    for encoding in ("binary", "ternary", "unsigned"):
        for rule in ("add", "delta"):
            read = readout(episodes, encoding, rule)
            cells[(encoding, rule)] = (split(read, targets), (top1(read) == targets).mean(-1))
    print("平方误差 = 16p² + Σf²，p 为 16 类共同偏置（不影响 argmax）。")
    print(f"{'编码/规则':17s}{'Top-1':>8s}{'平方误差':>10s}{'16p²':>8s}{'Σf²':>8s}{'偏置占比':>9s}")
    for (encoding, rule), ((pedestal, fluct), correct) in cells.items():
        total = (pedestal + fluct).mean()
        print(f"{encoding + '/' + rule:17s}{correct.mean() * 100:7.2f}%{total:10.4f}"
              f"{pedestal.mean():8.4f}{fluct.mean():8.4f}{100 * pedestal.mean() / total:8.1f}%")

    print()
    print("交互量分解（预注册的 −0.7689 = 两行之和）：")
    for name, key in (("16p²", 0), ("Σf²", 1)):
        gain = {(e, r): (cells[(e, "add")][0][key] - cells[(e, "delta")][0][key]).mean(-1)
                for e in ("binary", "ternary") for r in ("add", "delta")}
        mean, low, high = paired(gain[("ternary", "delta")] - gain[("binary", "delta")])
        print(f"  {name:5s} 交互 {mean:+.4f} [{low:+.4f}, {high:+.4f}]")

    print()
    print("Top-1 交互（事后指标，非预注册）：")
    gain = {(e, r): (cells[(e, r)][1] - cells[(e, "add")][1])
            for e in ("binary", "ternary") for r in ("add", "delta")}
    mean, low, high = paired(gain[("ternary", "delta")] - gain[("binary", "delta")])
    print(f"  delta 使三值 Top-1 提高 {100 * gain[('ternary', 'delta')].mean():+.2f} pp，"
          f"二元提高 {100 * gain[('binary', 'delta')].mean():+.2f} pp，"
          f"交互 {100 * mean:+.2f} pp [{100 * low:+.2f}, {100 * high:+.2f}]")


def spectrum():
    print()
    print("写入键 Gram 的最大特征值（1,024 个情节平均）；步长 1 需要 λmax<2：")
    for n_keys in (8, 32, 64, 128):
        line = []
        for encoding in ("binary", "ternary"):
            keys = generate_episodes(n_keys, True, EPISODES).keys
            gram = np.einsum("ekf,ejf->ekj", encode(keys, encoding), encode(keys, encoding))
            lam = np.linalg.eigvalsh(gram)[:, -1].mean()
            line.append(f"{encoding} λmax {lam:5.2f}（{'稳定' if lam < 2 else '越界'}）")
        print(f"  N={n_keys:3d}  " + "   ".join(line))


def step_sweep():
    """同一步长只作用于 delta；加法恒为 A1 的步长 1。"""
    episodes = generate_episodes(N_KEYS, True, EPISODES)
    keys = torch.from_numpy(episodes.keys)
    rows = torch.arange(len(keys))
    write_keys = keys[rows[:, None], episodes.write_ids].numpy()
    write_values = LABELS[episodes.write_labels].numpy()
    onehot = np.zeros((EPISODES, N_KEYS, D_VALUE))
    np.put_along_axis(onehot, episodes.targets[..., None], 1.0, axis=-1)
    print()
    print(f"N={N_KEYS}、一半键改写：delta 步长的敏感性（Top-1 / 平方误差）。")
    print(f"{'η':>5s}{'binary/add':>20s}{'binary/delta':>20s}{'ternary/add':>20s}{'ternary/delta':>21s}")
    results = {}
    for step in (1.0, 0.5, 0.25):
        line = []
        for encoding in ("binary", "ternary"):
            for rule in ("add", "delta"):
                scale = step if rule == "delta" else 1.0
                a_keys = encode(episodes.keys, encoding)
                weights = np.zeros((EPISODES, D_VALUE, a_keys.shape[-1]))
                encoded_writes = encode(write_keys, encoding)
                for j in range(encoded_writes.shape[1]):
                    key, value = encoded_writes[:, j], write_values[:, j]
                    residual = (value - np.einsum("evd,ed->ev", weights, key)
                                if rule == "delta" else value)
                    weights += scale * residual[:, :, None] * key[:, None, :]
                read = np.einsum("ekd,evd->ekv", a_keys, weights)
                results[(encoding, rule, step)] = (
                    (top1(read) == episodes.targets).mean(-1),
                    ((read - onehot) ** 2).sum(-1).mean(-1),
                )
                line.append(f"{results[(encoding, rule, step)][0].mean() * 100:6.2f}%"
                            f"/{results[(encoding, rule, step)][1].mean():5.3f}")
        print(f"{step:5.2f}" + "".join(f"{item:>20s}" for item in line))

    print()
    print("同一步长下的交互量（与 A1 同向：误差侧为 Δ三值 − Δ二元，Δ 取「加法误差 − delta 误差」）：")
    for step in (1.0, 0.5, 0.25):
        top1_inter = ((results[("ternary", "delta", step)][0] - results[("ternary", "add", step)][0])
                      - (results[("binary", "delta", step)][0] - results[("binary", "add", step)][0]))
        gains = {e: results[(e, "add", step)][1] - results[(e, "delta", step)][1]
                 for e in ("binary", "ternary")}
        error_inter = gains["ternary"] - gains["binary"]
        mean, low, high = paired(top1_inter)
        err_mean, err_low, err_high = paired(error_inter)
        print(f"  η={step:4.2f}  Top-1 {100 * mean:+.2f} pp [{100 * low:+.2f}, {100 * high:+.2f}]"
              f"   误差 {err_mean:+.3f} [{err_low:+.3f}, {err_high:+.3f}]")


def rewritten_ties():
    """改写键上旧、新两类是否真的并列，以及并列规则的裁决方向。"""
    episodes = generate_episodes(N_KEYS, True, EPISODES)
    old = episodes.write_labels[:, :N_KEYS]
    new = episodes.targets
    rewritten = episodes.rewritten
    print()
    print("改写键：旧、新两类的得分差与预测去向（1,024 个情节）。")
    for encoding in ("binary", "ternary"):
        for rule in ("add", "delta"):
            read = readout(episodes, encoding, rule)
            old_score = np.take_along_axis(read, old[..., None], -1)[..., 0]
            new_score = np.take_along_axis(read, new[..., None], -1)[..., 0]
            predicted = top1(read)
            tie = np.abs(old_score - new_score)[rewritten]
            lower = (predicted == np.minimum(old, new))[rewritten]
            print(f"  {encoding:7s}/{rule:5s} 旧、新并列 {100 * (tie < 1e-12).mean():5.2f}%  "
                  f"旧分 {old_score[rewritten].mean():.3f}  新分 {new_score[rewritten].mean():.3f}  "
                  f"预测=较小索引 {100 * lower.mean():5.2f}%")


def neighbours():
    """每个键收到的最强单个干扰，以及未改写键的读回裕度。"""
    episodes = generate_episodes(N_KEYS, True, EPISODES)
    untouched = ~episodes.rewritten
    targets = episodes.targets
    print()
    print("每个键收到的最大单个 |cos|，以及未改写键的裕度（真类分数 − 最强对手）：")
    for encoding in ("binary", "ternary", "unsigned"):
        keys = encode(episodes.keys, encoding)
        gram = np.einsum("ekf,ejf->ekj", keys, keys) - np.eye(N_KEYS)
        strongest = np.abs(gram).max(-1).mean()
        if encoding == "unsigned":
            print(f"  {encoding:9s} 最大 |cos| {strongest:.3f}")
            continue
        read = readout(episodes, encoding, "delta")
        true_score = np.take_along_axis(read, targets[..., None], -1)[..., 0]
        masked = read.copy()
        np.put_along_axis(masked, targets[..., None], -np.inf, -1)
        margin = (true_score - masked.max(-1))[untouched]
        print(f"  {encoding:9s} 最大 |cos| {strongest:.3f}  裕度 {margin.mean():+.3f}  "
              f"裕度<0 {100 * (margin < 0).mean():5.2f}%")


if __name__ == "__main__":
    error_decomposition()
    rewritten_ties()
    neighbours()
    spectrum()
    step_sweep()
