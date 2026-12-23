---
name: verify
description: Prove a FastVideo change works without a GPU, and name the GPU evidence still needed. Use before committing or opening a PR.
---

# Verify a change

## Quick path

1. Run `scripts/check.sh` from the repository root. It lints changed files with
   pre-commit and runs the CPU tests mapped to them.
2. Read the summary and the **Not checked** section. A pass is not full
   validation.
3. Add the GPU evidence the table below asks for. On a PR, ask a maintainer to
   comment `/test <lane>` (the command needs write permission).

`scripts/check.sh --full` runs pre-commit on the whole tree and every CPU-safe
test target. `scripts/check.sh --list` prints the selected targets without
running them. `scripts/check.sh --base <ref>` compares against another ref.

## Setup (once)

macOS (CPU/MPS torch wheel from PyPI):

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
# MLX tests only:
uv pip install --python .venv/bin/python "mlx>=0.31.2,<0.33"
```

Linux without a GPU: install the CPU torch wheel first, then the extras:

```bash
uv venv .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu \
  torch==2.12.0 torchvision torchaudio
uv pip install --python .venv/bin/python -e ".[dev]"
```

`scripts/check.sh` uses `.venv/bin/python` and `.venv/bin/pre-commit` when
present. Otherwise set `FASTVIDEO_CHECK_PYTHON` and
`FASTVIDEO_CHECK_PRECOMMIT`. Missing dependencies produce a setup message and a
non-zero exit; they are not skipped silently.

## Evidence by change type

| Change | Proves it without a GPU | Still needs a GPU run |
|---|---|---|
| Docs (`docs/`, `*.md`) | `scripts/check.sh`: pre-commit runs pymarkdown and codespell on changed Markdown. Preview the page if layout or navigation changed. | Nothing for text; `/test pre-commit` on the PR. |
| Config (`fastvideo/configs/`, `fastvideo/api/`, `fastvideo/registry.py`, `fastvideo/fastvideo_args.py`) | `scripts/check.sh` runs `api`, `contract`, and `pipelines`. Add a focused test for a new config, preset, or override. | `/test unit` in the CI container; component lanes if the config changes model behavior. |
| Pipeline (`fastvideo/pipelines/`, `fastvideo/models/`) | `scripts/check.sh` runs `pipelines`, `stages`, `api`, and `loader`. Weight-free stage tests and tiny CPU tensors prove orchestration, shapes, and state. | `/test golden-gate` for Wan component goldens; `/test ssim` for visual parity; `/test encoder`, `/test vae`, `/test transformer` for component parity. |
| Attention (`fastvideo/attention/`, `fastvideo/layers/`) | `scripts/check.sh` runs `attention`, `platforms`, `api`, `layers`, and `ops`. Selector, metadata, mask, and CPU SDPA tests prove dispatch and contracts. | `/test kernel` for kernel/backend tests; `/test unit` for the CI container; GPU attention paths in `/test full`. |
| Training (`fastvideo/train/`, `fastvideo/training/`) | `scripts/check.sh` runs the modular `train` suite and the selected CPU `training` tests (`test_runner`, `test_trackers`, `test_ltx2_rope_fps`). Weight-free runner and tracker tests prove wiring. | `/test train-framework` for the modular trainer; `/test training`, `/test lora-training`, `/test distillation`, `/test self-forcing`, `/test vsa` for legacy and GPU training. |
| Kernel (`fastvideo-kernel/`) | No CPU tests. `scripts/check.sh` only checks shell syntax and pre-commit; pre-commit excludes `fastvideo-kernel/`. | `/test kernel` builds and runs the kernel tests on a GPU. |
| Serving (`fastvideo/entrypoints/`, `fastvideo/api/`) | `scripts/check.sh` runs `entrypoints`, `api`, and `contract`. Schema, route, streaming, and OpenAI-compatible server tests run on CPU. | `/test api` for the server integration lane; `/test lora-inference` or `/test vmoba` for those inference paths. |
| MLX (`fastvideo/mlx_runtime/`, `fastvideo/tests/mlx/`) | `scripts/check.sh` runs MLX tests when `mlx` is installed on Apple Silicon. | The macOS MLX workflow on CI; there is no `/test` MLX lane. |

## What `scripts/check.sh` does not prove

- No CUDA/GPU execution, SSIM, golden gates, kernel tests, component parity, or
  GPU training/inference lanes.
- It does not replace `/test unit` in the Linux CI container, which can catch
  Linux-only imports and dependency differences.
- Quote the **Not checked** section in the PR and name the `/test` lane you
  need. A green `scripts/check.sh` is not a green PR.

## Prove the check catches a regression

Break one line in a covered file, run `scripts/check.sh`, confirm it exits
non-zero and names the failing test, then revert the break. Do not weaken a
test or lint rule to make the check pass. If a check is wrong, say so in the PR.

## Stop hook (optional, not enabled)

A Stop hook that runs `scripts/check.sh` is not checked in. On a code change it
can take one to two minutes, and on a fresh clone without a Python environment
it fails with a setup error, which would block every stop. To opt in locally,
add this to `.claude/settings.local.json` (not committed):

```json
{
  "hooks": {
    "Stop": [{
      "hooks": [{
        "type": "command",
        "command": "bash",
        "args": ["-c", "cd \"$CLAUDE_PROJECT_DIR\" && scripts/check.sh >&2 || { echo 'scripts/check.sh failed' >&2; exit 2; }"]
      }]
    }]
  }
}
```

Exit 2 sends the failure back to Claude; exit 0 lets it stop. Remove the hook
if you do not want the check on every stop.

## Notes

- `fastvideo/tests/AGENTS.md` documents the test layout and CI wiring.
- `docs/contributing/testing.md` has the full testing guide and `/test`
  mappings.
- If your checkout directory is named `fastvideo` or `FastVideo` on macOS,
  running pytest directly can import the repository-root ComfyUI `__init__.py`
  instead of the package. `scripts/check.sh` avoids this by running pytest from
  a temporary directory with a `fastvideo` symlink.
