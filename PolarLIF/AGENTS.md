# PTC-LIF contributor guidelines

## Working in this repository

- Read the [README](README.md) and the documents relevant to the task. Treat proposals and unverified literature claims as hypotheses, not established results.
- Keep `README.md` and `AGENTS.md` in English. This does not set a language for research notes or conversations; follow the user's request.
- Use this project's `.venv` or `uv run --locked --offline`. Do not depend on a sibling project's virtual environment. Confirm before changing the pinned Python or CUDA-enabled PyTorch version.
- Use LaTeX for mathematical notation in Markdown and fenced blocks for code or pseudocode. Distinguish findings from prior work, mathematical deductions, and results from this repository.

## Dependency setup

Try `uv sync --locked --offline --no-python-downloads` first on a machine with an existing uv cache. If Python is already installed and the PyTorch wheel is cached but other dependencies are missing, install PyTorch offline first, then allow uv to fetch the remaining packages without downloading PyTorch:

```powershell
uv pip install --offline --no-deps --python .venv\Scripts\python.exe --index https://download.pytorch.org/whl/cu132 'torch==2.14.1+cu132'
uv sync --locked --inexact --no-install-package torch --no-python-downloads
uv sync --locked --offline --no-python-downloads
```

## Experiments and verification

- Compare shared decay, firing-dependent decay, and polarity-dependent decay with the same time step, thresholds, reset, and surrogate gradient. Verify that tying the decay parameters recovers the shared baseline step by step, and check the signed soft-reset residual before benchmarking.
- For the fast-weight study, run all four cells of the 2×2 comparison on the same backbone. Record configurations, seeds, metrics, and devices. Report parameter counts, state memory, and operation costs separately; distinguish estimated from measured energy.
- Keep raw data, checkpoints, and bulk outputs out of version control. Track runnable configurations and concise result summaries.

## Handoff

Once there is an implementation, maintain `Docs/Handoff/Current.md` with three sections: stable interfaces, active implementation areas, and coupling points. Record entry points, public signatures, and shared state such as device configuration, seeds, caches, and paths. Summarize the motivation, affected interfaces, verification, and remaining work when handing off. Do not create empty handoff files before there is code to document.
