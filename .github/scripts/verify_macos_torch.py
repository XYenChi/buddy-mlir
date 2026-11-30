#!/usr/bin/env python3
"""Run small native PyTorch checks for the branch-scoped macOS CI validation."""

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "system": platform.system(),
        "machine": platform.machine(),
        "macos_version": platform.mac_ver()[0],
        "python": sys.version,
        "torch": str(torch.__version__),
        "expected_torch": args.expected_version,
        "checks": [],
        "passed": False,
    }
    try:
        assert result["system"] == "Darwin", result["system"]
        assert result["machine"] == "arm64", result["machine"]
        assert int(result["macos_version"].split(".")[0]) >= 14
        assert str(torch.__version__).split("+")[0] == args.expected_version

        a = torch.arange(12, dtype=torch.float64).reshape(3, 4)
        b = torch.arange(20, dtype=torch.float64).reshape(4, 5)
        expected = torch.tensor(
            [
                [
                    sum((4 * i + k) * (5 * k + j) for k in range(4))
                    for j in range(5)
                ]
                for i in range(3)
            ],
            dtype=torch.float64,
        )
        torch.testing.assert_close(a @ b, expected, rtol=0, atol=0)
        result["checks"].append(
            "float64 matmul matches independent integer sums"
        )

        values = torch.tensor([0.0, 1.0], dtype=torch.float32)
        expected_trig = torch.tensor(
            [math.sin(x) + math.cos(x) for x in (0.0, 1.0)],
            dtype=torch.float32,
        )
        compiled = torch.compile(
            lambda x: torch.sin(x) + torch.cos(x),
            backend="aot_eager",
            fullgraph=True,
        )
        torch.testing.assert_close(
            compiled(values), expected_trig, rtol=1e-6, atol=1e-6
        )
        result["checks"].append("TorchDynamo/AOT eager sincos matches math")

        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        (x * x).sum().backward()
        torch.testing.assert_close(
            x.grad, torch.tensor([2.0, 4.0, 6.0]), rtol=0, atol=0
        )
        result["checks"].append("autograd square gradient")
        result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
