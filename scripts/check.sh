#!/usr/bin/env bash
# FastVideo no-GPU check.
#
# Default: lint changed files with pre-commit and run the CPU tests that cover
# them. --full runs pre-commit on the whole tree and every CPU-safe test target.
# This script never runs GPU tests, SSIM, golden gates, or kernel tests.

set -uo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/check.sh [--full] [--base <ref>] [--list]

  (no arguments)   Check files changed against origin/main (or main).
  --full           Run pre-commit on all files and every CPU-safe test target.
  --base <ref>     Compare against <ref> instead of origin/main/main.
  --list           Print the selected test targets and exit without running.
  -h, --help       Show this help.

Environment:
  FASTVIDEO_CHECK_PYTHON     Python with torch, pytest, and FastVideo deps.
  FASTVIDEO_CHECK_PRECOMMIT  pre-commit executable to use.

Exit status is non-zero if any check fails. Every check runs even after an
earlier one fails. GPU, SSIM, golden-gate, and kernel coverage is listed at the
end with the /test command that runs it.
EOF
}

MODE=changed
BASE=""
LIST_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --full|full) MODE=full; shift ;;
    --base)
      if [ $# -lt 2 ]; then echo "error: --base needs a ref" >&2; exit 2; fi
      BASE="$2"; shift 2 ;;
    --base=*) BASE="${1#*=}"; shift ;;
    --list) LIST_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "error: not inside a git checkout" >&2
  exit 2
}
cd "$ROOT" || exit 2

if [ ! -d "$ROOT/fastvideo" ]; then
  echo "error: $ROOT does not look like a FastVideo checkout (missing fastvideo/)" >&2
  exit 2
fi

CHANGED=()
CHANGED_ALL=()
if [ "$MODE" = changed ]; then
  if [ -z "$BASE" ]; then
    for cand in origin/main main; do
      if git rev-parse --verify --quiet "${cand}^{commit}" >/dev/null 2>&1; then
        BASE="$cand"
        break
      fi
    done
  fi
  if [ -z "$BASE" ]; then
    echo "error: cannot find origin/main or main; pass --base <ref>" >&2
    exit 2
  fi
  MERGE_BASE="$(git merge-base HEAD "$BASE" 2>/dev/null)" || {
    echo "error: no merge base between HEAD and $BASE" >&2
    exit 2
  }
  while IFS= read -r line; do
    [ -n "$line" ] && CHANGED+=("$line")
  done < <({
    git diff --name-only --diff-filter=ACMR "$MERGE_BASE" --
    git ls-files --others --exclude-standard
  } | sort -u)
  while IFS= read -r line; do
    [ -n "$line" ] && CHANGED_ALL+=("$line")
  done < <({
    git diff --name-only --diff-filter=ACMRD "$MERGE_BASE" --
    git ls-files --others --exclude-standard
  } | sort -u)
fi

TARGETS=""
add_target() {
  case " $TARGETS " in
    *" $1 "*) ;;
    *) TARGETS="${TARGETS}${TARGETS:+ }$1" ;;
  esac
}

select_for_path() {
  p="$1"
  case "$p" in
    docs/*|*.md|assets/*|examples/*|docs-site/*|.agents/*|.claude/*|.github/ISSUE_TEMPLATE/*|.github/PULL_REQUEST_TEMPLATE.md|.github/dependabot.yml|.github/mergify.yml|CONTRIBUTING.md|CODE_OF_CONDUCT.md|SECURITY.md|LICENSE|CITATION.cff|NOTICE|.gitignore|.gitattributes|.git-blame-ignore-revs)
      ;;
    .github/workflows/*|.github/scripts/*|.buildkite/*|pyproject.toml|.pre-commit-config.yaml|requirements*.txt|setup.cfg|setup.py|uv.lock)
      add_target contract ;;
    fastvideo/api/*)
      add_target api; add_target contract ;;
    fastvideo/configs/*)
      add_target api; add_target contract; add_target pipelines ;;
    fastvideo/entrypoints/*)
      add_target entrypoints; add_target api; add_target contract ;;
    fastvideo/attention/*)
      add_target attention; add_target platforms; add_target api ;;
    fastvideo/platforms/*)
      add_target platforms; add_target api; add_target contract ;;
    fastvideo/pipelines/*)
      add_target pipelines; add_target stages; add_target api ;;
    fastvideo/models/loader/*)
      add_target loader; add_target api ;;
    fastvideo/models/schedulers/*)
      add_target schedulers; add_target stages; add_target pipelines; add_target api ;;
    fastvideo/models/*)
      add_target stages; add_target pipelines; add_target api ;;
    fastvideo/train/*)
      add_target train; add_target api ;;
    fastvideo/training/*)
      add_target training; add_target api ;;
    fastvideo/worker/*)
      add_target worker; add_target contract ;;
    fastvideo/workflow/*)
      add_target workflow ;;
    fastvideo/dataset/*)
      add_target dataset; add_target workflow ;;
    fastvideo/layers/*)
      add_target layers; add_target ops ;;
    fastvideo/mlx_runtime/*|fastvideo/tests/mlx/*|fastvideo/benchmarks/mlx_*|examples/inference/basic/mlx_*)
      add_target mlx ;;
    fastvideo/benchmarks/*|fastvideo/performance/*|fastvideo/performance_dashboard/*)
      add_target contract ;;
    fastvideo/tests/api/*)
      add_target api ;;
    fastvideo/tests/contract/*)
      add_target contract ;;
    fastvideo/tests/dataset/*)
      add_target dataset ;;
    fastvideo/tests/workflow/*)
      add_target workflow ;;
    fastvideo/tests/entrypoints/*)
      add_target entrypoints ;;
    fastvideo/tests/loader/*)
      add_target loader ;;
    fastvideo/tests/pipelines/*)
      add_target pipelines ;;
    fastvideo/tests/platforms/*)
      add_target platforms ;;
    fastvideo/tests/schedulers/*)
      add_target schedulers ;;
    fastvideo/tests/train/*)
      add_target train ;;
    fastvideo/tests/stages/*)
      add_target stages ;;
    fastvideo/tests/ops/*)
      add_target ops ;;
    fastvideo/tests/worker/*)
      add_target worker ;;
    fastvideo/tests/distributed/*)
      add_target distributed ;;
    fastvideo/tests/inference/lora/*)
      add_target note_lora_inference ;;
    fastvideo/tests/inference/vmoba/*)
      add_target note_vmoba ;;
    fastvideo/tests/inference/bsa/*)
      add_target note_bsa ;;
    fastvideo/tests/inference/*)
      add_target inference ;;
    fastvideo/tests/training/VSA/*)
      add_target note_vsa ;;
    fastvideo/tests/training/Vanilla/*)
      add_target note_training ;;
    fastvideo/tests/training/lora/*)
      add_target note_lora_training ;;
    fastvideo/tests/training/distill/*)
      add_target note_distillation ;;
    fastvideo/tests/training/self-forcing/*)
      add_target note_self_forcing ;;
    fastvideo/tests/training/*)
      add_target training ;;
    fastvideo/tests/attention/*)
      add_target attention ;;
    fastvideo/tests/layers/*)
      add_target layers ;;
    fastvideo/tests/modal/*)
      add_target modal ;;
    fastvideo/tests/ssim/*)
      add_target note_ssim ;;
    fastvideo/tests/golden_gate/*)
      add_target note_golden ;;
    fastvideo/tests/encoders/*|fastvideo/tests/vaes/*|fastvideo/tests/transformers/*)
      add_target note_components ;;
    fastvideo/tests/performance/*|fastvideo/tests/nightly/*)
      add_target note_perf ;;
    fastvideo/tests/*.py)
      add_target top ;;
    fastvideo/tests/*)
      add_target api; add_target contract ;;
    fastvideo-kernel/*)
      add_target note_kernel ;;
    scripts/*.sh|.claude/hooks/*.sh)
      add_target shell ;;
    scripts/*)
      ;;
    fastvideo/*.py)
      add_target api; add_target contract; add_target platforms ;;
    fastvideo/*)
      add_target api; add_target contract ;;
    *)
      add_target contract ;;
  esac
}

if [ "$MODE" = full ]; then
  TARGETS="api contract dataset workflow entrypoints loader pipelines platforms schedulers train stages ops worker distributed training inference layers modal attention top"
  if [ "$(uname -s)" = Darwin ]; then
    TARGETS="$TARGETS mlx"
  fi
else
  if [ "${#CHANGED_ALL[@]}" -eq 0 ]; then
    echo "No changed files against $BASE."
  else
    for p in "${CHANGED_ALL[@]}"; do
      select_for_path "$p"
    done
  fi
fi

if [ "$LIST_ONLY" = 1 ]; then
  echo "mode=$MODE base=${BASE:-none}"
  echo "targets=${TARGETS:-none}"
  if [ "${#CHANGED_ALL[@]}" -gt 0 ]; then
    printf 'changed=%s\n' "${CHANGED_ALL[@]}"
  fi
  exit 0
fi

TMP_CHECK="$(mktemp -d "${TMPDIR:-/tmp}/fastvideo-check.XXXXXX")" || {
  echo "error: cannot create a temporary directory" >&2
  exit 2
}
cleanup() { rm -rf "$TMP_CHECK"; }
trap cleanup EXIT

CHECK_NAMES=()
CHECK_STATUS=()
CHECK_DETAILS=()
FAILED=0
record() {
  CHECK_NAMES+=("$1")
  CHECK_STATUS+=("$2")
  CHECK_DETAILS+=("$3")
  if [ "$2" = FAIL ]; then FAILED=1; fi
}

find_python() {
  if [ -n "${FASTVIDEO_CHECK_PYTHON:-}" ]; then
    printf '%s\n' "$FASTVIDEO_CHECK_PYTHON"
    return
  fi
  for cand in "$ROOT/.venv/bin/python" "$ROOT/venv/bin/python"; do
    if [ -x "$cand" ]; then printf '%s\n' "$cand"; return; fi
  done
  command -v python3 2>/dev/null || true
}

find_precommit() {
  if [ -n "${FASTVIDEO_CHECK_PRECOMMIT:-}" ]; then
    printf '%s\n' "$FASTVIDEO_CHECK_PRECOMMIT"
    return
  fi
  if command -v pre-commit >/dev/null 2>&1; then
    command -v pre-commit
    return
  fi
  if [ -x "$ROOT/.venv/bin/pre-commit" ]; then
    printf '%s\n' "$ROOT/.venv/bin/pre-commit"
    return
  fi
  if [ -n "$PYTHON" ] && [ -x "$(dirname "$PYTHON")/pre-commit" ]; then
    printf '%s\n' "$(dirname "$PYTHON")/pre-commit"
    return
  fi
}

PYTHON="$(find_python)"
PRECOMMIT="$(find_precommit)"

# 1. pre-commit on changed files (or all files in full mode).
if [ "$MODE" = changed ] && [ "${#CHANGED[@]}" -eq 0 ]; then
  if [ "${#CHANGED_ALL[@]}" -gt 0 ]; then
    record "pre-commit" SKIP "no existing changed files (deletions only)"
  else
    record "pre-commit" SKIP "no changed files"
  fi
elif [ -z "$PRECOMMIT" ] || [ ! -x "$PRECOMMIT" ]; then
  echo "pre-commit: not found." >&2
  echo "  Install it with: uv pip install pre-commit==4.0.1" >&2
  echo "  Or set FASTVIDEO_CHECK_PRECOMMIT=/path/to/pre-commit" >&2
  record "pre-commit" FAIL "not installed (uv pip install pre-commit==4.0.1)"
else
  echo "== pre-commit =="
  if [ "$MODE" = full ]; then
    "$PRECOMMIT" run --all-files --hook-stage manual
    rc=$?
    if [ $rc -eq 0 ]; then
      record "pre-commit" PASS "all files, manual stage"
    else
      record "pre-commit" FAIL "all files, manual stage (exit $rc)"
    fi
  else
    "$PRECOMMIT" run --files "${CHANGED[@]}"
    rc=$?
    if [ $rc -eq 0 ]; then
      record "pre-commit" PASS "${#CHANGED[@]} changed file(s)"
    else
      record "pre-commit" FAIL "${#CHANGED[@]} changed file(s) (exit $rc; hooks may have modified files)"
    fi
  fi
fi

# 2. Shell syntax for changed shell scripts (pre-commit excludes scripts/).
SHELL_FILES=()
if [ "$MODE" = full ]; then
  while IFS= read -r line; do
    [ -n "$line" ] && SHELL_FILES+=("$line")
  done < <(find "$ROOT/scripts" "$ROOT/.claude/hooks" -name '*.sh' -type f 2>/dev/null | sort)
else
  for p in "${CHANGED[@]+"${CHANGED[@]}"}"; do
    case "$p" in
      *.sh) [ -f "$ROOT/$p" ] && SHELL_FILES+=("$p") ;;
    esac
  done
fi
if [ "${#SHELL_FILES[@]}" -eq 0 ]; then
  record "shell syntax" SKIP "no changed shell scripts"
else
  echo "== shell syntax =="
  shell_bad=0
  for f in "${SHELL_FILES[@]}"; do
    case "$f" in
      /*) shell_path="$f" ;;
      *) shell_path="$ROOT/$f" ;;
    esac
    if ! bash -n "$shell_path"; then
      echo "bash -n failed: $f" >&2
      shell_bad=1
    fi
  done
  if [ $shell_bad -eq 0 ]; then
    record "shell syntax" PASS "${#SHELL_FILES[@]} file(s)"
  else
    record "shell syntax" FAIL "bash -n failed"
  fi
fi

# 3. CPU pytest targets.
TARGET_PATHS=()
add_paths_for_target() {
  case "$1" in
    api) TARGET_PATHS+=("fastvideo/tests/api") ;;
    contract) TARGET_PATHS+=("fastvideo/tests/contract") ;;
    dataset) TARGET_PATHS+=("fastvideo/tests/dataset") ;;
    workflow) TARGET_PATHS+=("fastvideo/tests/workflow") ;;
    entrypoints) TARGET_PATHS+=("fastvideo/tests/entrypoints") ;;
    loader) TARGET_PATHS+=("fastvideo/tests/loader") ;;
    pipelines) TARGET_PATHS+=("fastvideo/tests/pipelines") ;;
    platforms) TARGET_PATHS+=("fastvideo/tests/platforms") ;;
    schedulers) TARGET_PATHS+=("fastvideo/tests/schedulers") ;;
    train) TARGET_PATHS+=("fastvideo/tests/train") ;;
    stages) TARGET_PATHS+=("fastvideo/tests/stages") ;;
    ops) TARGET_PATHS+=("fastvideo/tests/ops") ;;
    worker) TARGET_PATHS+=("fastvideo/tests/worker") ;;
    distributed) TARGET_PATHS+=("fastvideo/tests/distributed/test_pyhccl_stream.py" "fastvideo/tests/distributed/test_sp_warmup_device.py") ;;
    training) TARGET_PATHS+=("fastvideo/tests/training/test_runner.py" "fastvideo/tests/training/test_trackers.py" "fastvideo/tests/training/test_ltx2_rope_fps.py") ;;
    inference) TARGET_PATHS+=("fastvideo/tests/inference/test_basic_fasth3_profile.py" "fastvideo/tests/inference/test_basic_fasth3_omniref_pdd.py" "fastvideo/tests/inference/test_basic_fasth3_token_reduction.py" "fastvideo/tests/inference/test_inference_regional_compile.py") ;;
    layers) TARGET_PATHS+=("fastvideo/tests/layers/test_pdd_linear.py" "fastvideo/tests/layers/test_lora_side_branch.py" "fastvideo/tests/layers/test_triton_fused_norm.py") ;;
    modal) TARGET_PATHS+=("fastvideo/tests/modal/test_kernel_build_cache.py" "fastvideo/tests/modal/test_pr_test.py" "fastvideo/tests/modal/test_ssim_test.py") ;;
    attention) TARGET_PATHS+=("fastvideo/tests/attention") ;;
    top) TARGET_PATHS+=("fastvideo/tests/test_logger.py" "fastvideo/tests/test_partial_hf_download.py") ;;
    mlx) TARGET_PATHS+=("fastvideo/mlx_runtime/tests" "fastvideo/tests/mlx") ;;
  esac
}

NOTES=""
add_note() {
  case "$NOTES" in
    *"$1"*) ;;
    *) NOTES="${NOTES}${NOTES:+; }$1" ;;
  esac
}

PYTEST_TARGETS=""
for t in $TARGETS; do
  case "$t" in
    note_ssim) add_note "changed SSIM tests: not run on CPU; use /test ssim" ;;
    note_golden) add_note "changed golden-gate tests: not run on CPU; use /test golden-gate" ;;
    note_components) add_note "changed component tests: not run on CPU; use /test encoder, /test vae, or /test transformer" ;;
    note_perf) add_note "changed performance/nightly tests: not run on CPU; use /test performance or /test full" ;;
    note_kernel) add_note "changed kernel files: not run on CPU; use /test kernel" ;;
    note_lora_inference) add_note "changed LoRA inference tests: not run on CPU; use /test lora-inference" ;;
    note_vmoba) add_note "changed V-MoBA inference tests: not run on CPU; use /test vmoba" ;;
    note_bsa) add_note "changed BSA inference tests: not run on CPU; use /test kernel or /test full" ;;
    note_vsa) add_note "changed VSA training tests: not run on CPU; use /test vsa" ;;
    note_training) add_note "changed vanilla training tests: not run on CPU; use /test training" ;;
    note_lora_training) add_note "changed LoRA training tests: not run on CPU; use /test lora-training" ;;
    note_distillation) add_note "changed distillation tests: not run on CPU; use /test distillation" ;;
    note_self_forcing) add_note "changed self-forcing tests: not run on CPU; use /test self-forcing" ;;
    shell) ;;
    *)
      add_paths_for_target "$t"
      PYTEST_TARGETS="${PYTEST_TARGETS}${PYTEST_TARGETS:+ }$t"
      ;;
  esac
done

if [ "${#TARGET_PATHS[@]}" -eq 0 ]; then
  if [ -n "$NOTES" ]; then
    echo "WARNING: no CPU tests ran for this change; it needs a GPU /test lane." >&2
    record "pytest" SKIP "GPU-only change; no CPU tests (see NOTE)"
  else
    record "pytest" SKIP "no CPU tests mapped to changed files"
  fi
else
  if [ -z "$PYTHON" ] || [ ! -x "$PYTHON" ]; then
    echo "pytest: no Python interpreter found." >&2
    echo "  Set FASTVIDEO_CHECK_PYTHON to a Python with torch and pytest." >&2
    record "pytest" FAIL "no Python interpreter (set FASTVIDEO_CHECK_PYTHON)"
  elif ! "$PYTHON" -c 'import torch, pytest' >/dev/null 2>&1; then
    echo "pytest: $PYTHON is missing torch or pytest." >&2
    echo "  Create an environment with:" >&2
    echo "    uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]'" >&2
    echo "  Then set FASTVIDEO_CHECK_PYTHON=.venv/bin/python (or use .venv)." >&2
    record "pytest" FAIL "Python missing torch/pytest (see setup message)"
  else
    echo "== pytest: ${PYTEST_TARGETS} =="
    for entry in "$ROOT"/* "$ROOT"/.[!.]* "$ROOT"/..?*; do
      [ -e "$entry" ] || continue
      base="$(basename "$entry")"
      [ "$base" = ".git" ] && continue
      ln -s "$entry" "$TMP_CHECK/$base"
    done
    PYTEST_ARGS=(-q -p no:cacheprovider -c "$ROOT/pyproject.toml" --rootdir="$ROOT" --tb=short -m "not gpu")
    if "$PYTHON" -c 'import pytest_timeout' >/dev/null 2>&1; then
      PYTEST_ARGS+=(--timeout=120)
    fi
    PYTEST_ARGS+=(--ignore=fastvideo/tests/entrypoints/test_openai_api_integration.py)
    PYTEST_ARGS+=(--ignore=fastvideo/tests/ops/quantization/test_nvfp4_ltx2_wiring.py)
    if [ "$(uname -s)" = Darwin ]; then
      PYTEST_ARGS+=(--ignore=fastvideo/tests/loader/test_text_encoder_unified_memory_offload.py)
      PYTEST_ARGS+=(-k "not test_wan_request_does_not_reuse_previous_cfg_delta")
      PYTEST_ARGS+=(--ignore=fastvideo/tests/attention/test_vsa_h3_blackwell_route.py)
      PYTEST_ARGS+=(--ignore=fastvideo/tests/worker/test_external_launcher_executor.py)
    fi
    (
      cd "$TMP_CHECK" || exit 1
      FASTVIDEO_FA4=0 TOKENIZERS_PARALLELISM=false PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
        "$PYTHON" -m pytest "${PYTEST_ARGS[@]}" "${TARGET_PATHS[@]}"
    )
    rc=$?
    if [ $rc -eq 0 ]; then
      record "pytest" PASS "${PYTEST_TARGETS}"
    else
      record "pytest" FAIL "${PYTEST_TARGETS} (exit $rc)"
    fi
  fi
fi

# 4. Summary and what was not checked.
echo
echo "== summary =="
i=0
while [ $i -lt "${#CHECK_NAMES[@]}" ]; do
  printf '  %-4s %-14s %s\n' "${CHECK_STATUS[$i]}" "${CHECK_NAMES[$i]}" "${CHECK_DETAILS[$i]}"
  i=$((i + 1))
done
if [ -n "$NOTES" ]; then
  echo "  NOTE $NOTES"
fi
echo
echo "Not checked by this script:"
echo "  - GPU tests, SSIM, golden gates, kernel tests, component parity, and GPU training/inference lanes."
echo "  - On a PR, ask a maintainer to run the matching /test command:"
echo "      /test unit          CPU unit lane in the CI container (Linux)"
echo "      /test kernel        fastvideo-kernel tests (GPU)"
echo "      /test ssim          SSIM regressions (4 GPUs)"
echo "      /test golden-gate   component golden gates (GPU)"
echo "      /test encoder       encoder component parity (GPU)"
echo "      /test vae           VAE component parity (GPU)"
echo "      /test transformer   transformer component parity (GPU)"
echo "      /test training      legacy training lane (GPU)"
echo "      /test lora-training LoRA training lane (GPU)"
echo "      /test distillation  distillation lane (GPU)"
echo "      /test self-forcing  self-forcing lane (GPU)"
echo "      /test vsa           VSA training lane (GPU)"
echo "      /test lora-inference LoRA inference lane (GPU)"
echo "      /test vmoba         V-MoBA inference lane (GPU)"
echo "      /test api           OpenAI-compatible server lane (GPU)"
echo "      /test performance   performance benchmarks (GPU)"
echo "      /test full          full suite; /test fastcheck runs the six fast lanes"
echo "  - MLX tests run only on Apple Silicon with mlx installed; /test has no MLX lane."
echo "  - See docs/contributing/testing.md for the evidence each change needs."

if [ "$FAILED" -ne 0 ]; then
  exit 1
fi
exit 0
