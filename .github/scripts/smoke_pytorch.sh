#!/usr/bin/env bash
# Portable CPU smoke. Evidence is separate from the disposable virtualenvs.
set -euo pipefail

output_dir="${1:?usage: smoke_pytorch.sh <empty-evidence-directory>}"
mkdir -p "$output_dir"
if [ -n "$(ls -A "$output_dir")" ]; then
  echo '::error::The PyTorch evidence directory must be empty.'
  exit 2
fi
output_dir="$(cd "$output_dir" && pwd -P)"
temp_root="$(cd "${RUNNER_TEMP:?set RUNNER_TEMP for disposable virtualenvs}" && pwd -P)"
environment_root="$(mktemp -d "$temp_root/buddy-pytorch-smoke-XXXXXX")"

cleanup() {
  local status="$?"
  trap - EXIT
  case "$environment_root" in
    "$temp_root"/buddy-pytorch-smoke-*) rm -rf -- "$environment_root" ;;
    *) echo '::error::Unexpected PyTorch temporary directory.'; exit 2 ;;
  esac
  exit "$status"
}
trap cleanup EXIT

run_logged() {
  local name="$1"
  shift
  "$@" 2>&1 | tee "$output_dir/$name"
}

verify_torch() {
  local interpreter="$1"
  local series="$2"
  local result="$3"
  "$interpreter" - "$series" "$result" <<'PY'
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".github/scripts").resolve()))
from pytorch_versions import matches_series, validate_series

series = validate_series(sys.argv[1])
result_path = Path(sys.argv[2])
result = {
    "requested_series": series,
    "actual_torch": None,
    "python": sys.version,
    "system": platform.system(),
    "machine": platform.machine(),
    "checks": [],
    "passed": False,
}
try:
    import torch

    actual = str(torch.__version__)
    result["actual_torch"] = actual
    if not matches_series(actual, series):
        raise RuntimeError(f"Expected stable PyTorch {series}.*, found {actual}")

    a = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    b = torch.arange(20, dtype=torch.float64).reshape(4, 5)
    expected = torch.tensor(
        [[sum((4 * i + k) * (5 * k + j) for k in range(4)) for j in range(5)]
         for i in range(3)],
        dtype=torch.float64,
    )
    torch.testing.assert_close(a @ b, expected, rtol=0, atol=0)
    result["checks"].append("float64 matmul against independent integer sums")

    values = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float32)
    compiled = torch.compile(
        lambda value: torch.relu(2 * value + 1),
        backend="aot_eager",
        fullgraph=True,
    )
    torch.testing.assert_close(
        compiled(values), torch.tensor([0.0, 1.0, 7.0]), rtol=0, atol=0
    )
    result["checks"].append("Dynamo/AOT eager affine + ReLU")

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    (x * x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([2.0, 4.0, 6.0]), rtol=0, atol=0)
    result["checks"].append("autograd square gradient")
    result["passed"] = True
except Exception as error:
    result["error"] = f"{type(error).__name__}: {error}"
    raise
finally:
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
PY
}

full_env="$environment_root/full"
run_logged bootstrap.log uv venv --python 3.12 "$full_env"
python="$full_env/bin/python"
run_logged version-contract-tests.log "$python" -m unittest discover \
  -s .github/scripts/tests -p test_pytorch_versions.py -v
override="${PYTORCH_VERSIONS_OVERRIDE:-}"
"$python" .github/scripts/pytorch_versions.py --override "$override" --format json \
  | tee "$output_dir/series.json"
"$python" .github/scripts/pytorch_versions.py --override "$override" --format lines \
  > "$environment_root/series.txt"
IFS= read -r first < "$environment_root/series.txt"
printf 'torch==%s.*\n' "$first" > "$environment_root/constraint.txt"

# --torch-backend cpu selects official CPU wheels on Ubuntu and native macOS.
# Refresh only torch and reject its prereleases without changing other packages.
failed=0
if ! run_logged full-requirements-install.log uv pip install \
  --python "$python" --torch-backend cpu --upgrade-package torch \
  --reinstall-package torch --prerelease-package torch=disallow -r requirements.txt \
  --constraint "$environment_root/constraint.txt"; then
  failed=1
elif ! run_logged full-requirements-verify.log verify_torch \
  "$python" "$first" "$output_dir/full-requirements.json"; then
  failed=1
fi
# Do not retain duplicate environments while checking the individual series.
rm -rf -- "$full_env"

while IFS= read -r series; do
  venv="$environment_root/torch-${series}"
  if ! run_logged "venv-${series}.log" uv venv --python 3.12 "$venv"; then
    failed=1
    continue
  fi
  if ! run_logged "install-${series}.log" uv pip install \
    --python "$venv/bin/python" --torch-backend cpu --upgrade-package torch \
    --reinstall-package torch --prerelease-package torch=disallow "torch==${series}.*" 'numpy>=2,<2.5'; then
    failed=1
  elif ! run_logged "verify-${series}.log" verify_torch \
    "$venv/bin/python" "$series" "$output_dir/torch-${series}.json"; then
    failed=1
  fi
  rm -rf -- "$venv"
done < "$environment_root/series.txt"
exit "$failed"
