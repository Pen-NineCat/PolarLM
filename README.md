# PolarLM

**Polar**ity **L**anguage **M**odel —— 一个把"符号（极性）在哪一层被承载"作为中心问题的脉冲语言模型项目。

沿用 BSA 的三值注意力、PTC-LIF 的极性依赖衰减与 FWP 的误差校正写入，试图在语言模型里回答：**网络应该在哪一层引入符号？**

详细的研究命题、证据分层、已有结果与未决问题见 **[备忘录](备忘录.md)**。

## 命名

| 名称 | 展开 | 指什么 |
|---|---|---|
| **PolarLM** | **Polarity** Language Model | 项目总名：语言模型层面的极性 |
| **PolarEnc** | Polar Encoding | 无状态三值嵌入编码器 |
| **PolarAttn** | Polar Attention | 三值 / 免 Softmax 注意力 |
| **PolarLIF** | Polar LIF | 层内神经元，技术名 **PTC-LIF** |

三者共享 `polar` 词根，与 BSA（**Bi**polar Self-attention）构成谱系：注意力层 → 神经元层 → 模型层。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `PolarEncoder/` | 无状态三值嵌入编码器（PolarEnc），目前为空 |
| `PolarAttention/` | 三值 / 免 Softmax 注意力（PolarAttn），目前为空 |
| `PolarLIF/` | PTCLIF 神经元及其 SHD、快权重研究；自带 `pyproject.toml`、`uv.lock` 与运行说明 |

各子项目自行冻结协议、自述接口。根目录只记录讨论层面的定位、命名与证据。

> **迁移未完成**：`PolarEncoder/` 与 `PolarAttention/` 尚空；`PolarLIF/` 已迁入原 PTC-LIF 仓库的全部内容。
>
> **不要移动子项目的 `pyproject.toml`、`uv.lock` 或 `.python-version`**：已冻结的结果清单按仓库相对路径对这些文件做哈希，移动会使冻结运行的复核失效。

## 使用

根环境覆盖仓库级工具链，版本与 `PolarLIF/` 对齐：

```powershell
uv sync --locked --offline --no-python-downloads
```

在 `PolarLIF/` 内工作请使用它自己的锁文件，执行其运行说明前先 `uv sync --locked`。
