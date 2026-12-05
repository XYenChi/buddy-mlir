#!/usr/bin/env bash
set -euo pipefail

sw_vers
uname -sm
if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "::error::macOS CI requires a native Darwin arm64 runner."
  exit 1
fi
macos_version="$(sw_vers -productVersion)"
if (( ${macos_version%%.*} < 14 )); then
  echo "::error::macOS ARM64 CI requires macOS 14 or newer (found ${macos_version})."
  exit 1
fi
