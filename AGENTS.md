# PolarLM contributor guidelines

## Working in this repository

- Read the [README](README.md) and the documents relevant to the task. Treat proposals and unverified literature claims as hypotheses, not established results.
- Keep `AGENTS.md` in English. `README.md` is the Chinese-language discussion record and stays in Chinese. This does not set a language for research notes or conversations; follow the user's request.
- Use this project's `.venv` or `uv run --locked --offline`. Do not depend on a sibling project's virtual environment. Confirm before changing the pinned Python or CUDA-enabled PyTorch version.
- Use LaTeX for mathematical notation in Markdown and fenced blocks for code or pseudocode. Distinguish findings from prior work, mathematical deductions, and results from this repository.

## Repository layout

| Path | Contents |
|---|---|
| `PolarEncoder/` | Stateless ternary embedding encoder (PolarEnc), resumable SST-2 experiments, and run guides |
| `PolarAttention/` | Ternary / softmax-free attention (PolarAttn), currently empty |
| `PolarLIF/` | The PTCLIF neuron and its SHD and fast-weight studies; carries its own `pyproject.toml`, `uv.lock` and run guides |

Each subproject freezes its own protocol and states its own interfaces; the root README records only the discussion-level position, naming and evidence. Do not move a subproject's `pyproject.toml`, `uv.lock` or `.python-version`: frozen result manifests hash those files by repository-relative path, and relocation would break re-verification of already-frozen runs.

## Dependency setup

The root environment covers repository-level tooling and mirrors the pinned versions used by `PolarLIF/`:

```powershell
uv sync --locked --offline --no-python-downloads
```

Try that first on a machine with an existing uv cache. If Python is already installed and the PyTorch wheel is cached but other dependencies are missing, install PyTorch offline first, then allow uv to fetch the remaining packages without downloading PyTorch:

```powershell
uv pip install --offline --no-deps --python .venv\Scripts\python.exe --index https://download.pytorch.org/whl/cu132 'torch==2.14.1+cu132'
uv sync --locked --inexact --no-install-package torch --no-python-downloads
uv sync --locked --offline --no-python-downloads
```

Work inside `PolarLIF/` with its own lockfile; run `uv sync --locked` there before executing its run guides.

## Experiments and verification

- Compare shared decay, firing-dependent decay, and polarity-dependent decay with the same time step, thresholds, reset, and surrogate gradient. Verify that tying the decay parameters recovers the shared baseline step by step, and check the signed soft-reset residual before benchmarking.
- For the fast-weight study, run all four cells of the 2×2 comparison on the same backbone. Record configurations, seeds, metrics, and devices. Report parameter counts, state memory, and operation costs separately; distinguish estimated from measured energy.
- Keep raw data, checkpoints, and bulk outputs out of version control. Track runnable configurations and concise result summaries.
- Frozen results are only reproducible against the code and lockfile they were frozen with. Changing a hashed source file or lockfile invalidates the corresponding manifest; open a new run directory instead of editing a frozen one.

## Handoff

Once there is an implementation, maintain `Polar*/Docs/Handoff/Current.md` with three sections: stable interfaces, active implementation areas, and coupling points. Record entry points, public signatures, and shared state such as device configuration, seeds, caches, and paths. Summarize the motivation, affected interfaces, verification, and remaining work when handing off. Do not create empty handoff files before there is code to document.
