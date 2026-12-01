#!/usr/bin/env python3
"""Run the pinned sincos checks with installed LLVM tools, without an LLVM build.

The tool version is recorded separately from the pinned test-source revision.
This exercises three sincos functions, not the complete LLVM or Buddy test suite.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path


def focused_test(source):
    start = source.index("// CHECK-LABEL: @sincos_fold_f32")
    end = source.index("// CHECK-LABEL: @cbrt_fold", start)
    focused = source[start:end]
    names = re.findall(r"^func\.func @(\w+)\(", focused, re.MULTILINE)
    if names != ["sincos_fold_f32", "sincos_fold_f64", "sincos_fold_vec"]:
        raise ValueError(f"Unexpected sincos test functions: {names}")
    return focused


def scalar_variant(ir, value=None, swap_returns=False):
    pattern = r"(^\s*func\.func @sincos_fold_f32\(\)[^{]*\{)(.*?)(^\s*\})"
    match = re.search(pattern, ir, re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError("Missing folded f32 sincos function")
    body = match.group(2)
    if value is not None:
        body, count = re.subn(
            r"(arith\.constant )\S+( : f32)",
            lambda number: number.group(1) + value + number.group(2),
            body,
            count=1,
        )
    else:
        body, count = re.subn(
            r"return (\S+), (\S+) : f32, f32",
            lambda result: (
                f"return {result.group(2)}, {result.group(1)} : f32, f32"
            ),
            body,
            count=1 if swap_returns else 0,
        )
    if count != 1:
        raise ValueError(
            "Could not construct exactly one scalar sincos variant"
        )
    return ir[: match.start(2)] + body + ir[match.end(2) :]


class Verification:
    def __init__(self, args):
        self.args = args
        self.repo = Path(__file__).resolve().parents[2]
        self.output = args.output_dir.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.summary = {
            "scope": "Three pinned sincos functions; not full LLVM or Buddy CI",
            "toolchain": "Installed LLVM tools; the pinned LLVM source is not rebuilt",
            "system": platform.system(),
            "machine": platform.machine(),
            "macos_version": platform.mac_ver()[0],
            "python_version": platform.python_version(),
            "checks": [],
            "status": "running",
        }

    def save(self):
        (self.output / "summary.json").write_text(
            json.dumps(self.summary, indent=2) + "\n", encoding="utf-8"
        )

    def run(self, name, argv, input_text=None, allowed=(0,), env=None):
        proc = subprocess.run(
            [str(arg) for arg in argv],
            input=input_text,
            text=True,
            capture_output=True,
            timeout=120,
            env=env,
            check=False,
        )
        (self.output / f"{name}.stdout.log").write_text(
            proc.stdout, encoding="utf-8"
        )
        (self.output / f"{name}.stderr.log").write_text(
            proc.stderr, encoding="utf-8"
        )
        self.summary["checks"].append(
            {
                "name": name,
                "exit_code": proc.returncode,
                "passed": proc.returncode in allowed,
            }
        )
        self.save()
        if proc.returncode not in allowed:
            raise RuntimeError(
                f"{name} exited {proc.returncode}: {proc.stderr[-2000:]}"
            )
        return proc

    def download(self, url):
        for attempt in range(3):
            try:
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "buddy-mlir-sincos-verification"},
                )
                with urllib.request.urlopen(request, timeout=45) as response:
                    content = response.read(1024 * 1024 + 1)
                if len(content) > 1024 * 1024:
                    raise ValueError("Pinned test download exceeded 1 MiB")
                return content.decode("utf-8")
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        raise AssertionError("Unreachable download state")

    def verify(self):
        if self.args.require_macos_arm64 and (
            platform.system() != "Darwin" or platform.machine() != "arm64"
        ):
            raise RuntimeError("This run requires a native macOS ARM64 host")
        tools = self.args.llvm_bin.resolve()
        optimizer, checker = tools / "mlir-opt", tools / "FileCheck"
        self.summary["mlir_opt_version"] = self.run(
            "mlir-opt-version", [optimizer, "--version"]
        ).stdout.strip()
        self.summary["filecheck_version"] = self.run(
            "filecheck-version", [checker, "--version"]
        ).stdout.strip()
        tree = self.run(
            "pinned-gitlink",
            ["git", "-C", self.repo, "ls-tree", "HEAD", "llvm"],
        )
        match = re.fullmatch(
            r"160000 commit ([0-9a-f]{40})\s+llvm\s*", tree.stdout
        )
        if match is None:
            raise ValueError("HEAD does not contain the expected LLVM gitlink")
        revision = match.group(1)
        remote = self.run(
            "llvm-submodule-url",
            [
                "git",
                "config",
                "-f",
                self.repo / ".gitmodules",
                "--get",
                "submodule.llvm.url",
            ],
        ).stdout.strip()
        parsed = urllib.parse.urlparse(remote)
        repository = parsed.path.removeprefix("/").removesuffix(".git")
        if (
            parsed.scheme != "https"
            or parsed.netloc != "github.com"
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", repository)
        ):
            raise ValueError(
                "Expected a public HTTPS GitHub LLVM submodule URL"
            )
        source_url = (
            f"https://raw.githubusercontent.com/{repository}/{revision}"
            "/mlir/test/Dialect/Math/canonicalize.mlir"
        )
        original = self.download(source_url)
        self.summary.update(
            pinned_llvm_revision=revision,
            pinned_test_url=source_url,
            pinned_test_sha256=hashlib.sha256(original.encode()).hexdigest(),
        )
        (self.output / "canonicalize-original.mlir").write_text(
            original, encoding="utf-8"
        )
        with tempfile.TemporaryDirectory(prefix="sincos-llvm-") as temp:
            fixture = Path(temp)
            (fixture / "llvm").mkdir()
            test_file = fixture / "mlir/test/Dialect/Math/canonicalize.mlir"
            test_file.parent.mkdir(parents=True)
            test_file.write_text(original, encoding="utf-8")
            self.run(
                "fixture-git-init", ["git", "-C", fixture, "init", "--quiet"]
            )
            patch_script = self.repo / "scripts/apply_llvm_patches.sh"
            # The fixture contains only the file touched by the sincos patch.
            patches = fixture / "patches"
            patches.mkdir()
            patch_name = "0001-math-sincos-fold-printing.patch"
            (patches / patch_name).symlink_to(
                self.repo / "patches/llvm" / patch_name
            )
            patch_env = dict(os.environ, LLVM_PATCH_DIR=str(patches))
            self.run(
                "patch-first-application",
                ["bash", patch_script, fixture],
                env=patch_env,
            )
            patched = test_file.read_text(encoding="utf-8")
            if patched == original:
                raise RuntimeError(
                    "The LLVM patch did not modify the pinned test"
                )
            self.run(
                "patch-idempotent-application",
                ["bash", patch_script, fixture],
                env=patch_env,
            )
            if test_file.read_text(encoding="utf-8") != patched:
                raise RuntimeError(
                    "Applying LLVM patches twice changed the result"
                )
        (self.output / "canonicalize-patched.mlir").write_text(
            patched, encoding="utf-8"
        )
        original_focus, patched_focus = (
            focused_test(original),
            focused_test(patched),
        )
        strip_comments = lambda text: "\n".join(  # noqa: E731
            line
            for line in text.splitlines()
            if not line.lstrip().startswith("//")
        )
        if strip_comments(original_focus) != strip_comments(patched_focus):
            raise RuntimeError(
                "The patch unexpectedly changed the sincos function inputs"
            )
        original_path = self.output / "sincos-original.mlir"
        patched_path = self.output / "sincos-patched.mlir"
        original_path.write_text(original_focus, encoding="utf-8")
        patched_path.write_text(patched_focus, encoding="utf-8")
        folded = self.run(
            "native-sincos-fold",
            [optimizer, original_path, "--canonicalize=test-convergence"],
        ).stdout
        (self.output / "sincos-native-output.mlir").write_text(
            folded, encoding="utf-8"
        )
        if re.search(r"\bmath\.sincos\b", folded):
            raise RuntimeError("Installed LLVM did not fold math.sincos")
        print("Native folded sincos output:\n" + folded)
        original_check = self.run(
            "original-check-native-output",
            [checker, original_path],
            folded,
            allowed=(0, 1),
        )
        self.summary["original_check_accepts_native_output"] = (
            original_check.returncode == 0
        )
        self.summary["original_failure_required"] = False
        self.run("patched-check-native-output", [checker, patched_path], folded)
        for name, ir in (
            ("decimal-notation-variant", scalar_variant(folded, "0.841470957")),
            (
                "scientific-notation-variant",
                scalar_variant(folded, "8.414710e-01"),
            ),
        ):
            self.run(name, [checker, patched_path], ir)
        for name, ir in (
            ("reject-wrong-value", scalar_variant(folded, "8.514710e-01")),
            ("reject-wrong-exponent", scalar_variant(folded, "8.414710e+01")),
            (
                "reject-swapped-returns",
                scalar_variant(folded, swap_returns=True),
            ),
        ):
            self.run(name, [checker, patched_path], ir, allowed=(1,))
        self.summary["status"] = "passed"
        self.summary["limitation"] = (
            "The native result uses the installed LLVM version, not the pinned source build. "
            "Notation variants are modified native IR; only sincos-native-output.mlir is "
            "the unmodified native optimizer output."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llvm-bin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--require-macos-arm64", action="store_true")
    verification = Verification(parser.parse_args())
    try:
        verification.verify()
    except Exception as error:
        verification.summary.update(status="failed", error=str(error))
        print(f"sincos verification failed: {error}", file=sys.stderr)
        return 1
    finally:
        verification.save()
        print(json.dumps(verification.summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
