# RUN: %PYTHON %s
"""Check catalog generation and CLI selection without a native build."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aten_coverage_worker as worker
import coverage_native as native
import run_aten_coverage as cli
import run_unique_numeric_isolated as unique_cli
from coverage_reporting import make_manifest, prepare_result_file, result_record
from generate_aten_coverage_catalog import (
    CATALOG,
    PROVENANCE,
    SUITE,
    UNIQUE_OPS,
    _curated_names,
    _read_native_schemas,
    _refresh_rows,
    refresh,
)


def _key(row):
    return f"{row['op']}.{row['overload']}"


class CatalogRefreshTests(unittest.TestCase):
    def test_refresh_requires_a_verifiable_git_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "torchgen").mkdir()
            (source / "torchgen/gen.py").touch()
            with self.assertRaisesRegex(ValueError, "PyTorch Git checkout"):
                refresh(source, "a" * 40)

    def test_refresh_rejects_a_preloaded_torchgen_cache(self):
        with (
            patch.dict(sys.modules, {"torchgen.gen": SimpleNamespace()}),
            self.assertRaisesRegex(ValueError, "fresh Python process"),
        ):
            _read_native_schemas(Path("."))

    def test_refresh_includes_new_names_and_preserves_curated_metadata(self):
        old_rows = [
            {
                "op": "old",
                "overload": "default",
                "schema": "legacy schema",
                "notes": "view_like",
            },
            {"op": "existing", "overload": "Tensor", "notes": "input_ready"},
            {"op": "removed", "overload": "default"},
        ]
        schemas = {
            "_new.default": "aten::_new(Tensor self) -> Tensor",
            "existing.Tensor": "aten::existing.Tensor(Tensor self) -> Tensor",
        }
        rows = _refresh_rows(
            old_rows, schemas, {"old.default", "existing.Tensor"}
        )
        by_key = {_key(row): row for row in rows}

        self.assertEqual(
            set(by_key), {"_new.default", "existing.Tensor", "old.default"}
        )
        self.assertEqual(
            by_key["_new.default"]["schema_origin"], "pytorch_native"
        )
        self.assertIsNone(by_key["_new.default"]["has_decomp"])
        self.assertEqual(
            by_key["existing.Tensor"]["schema"], schemas["existing.Tensor"]
        )
        self.assertEqual(by_key["existing.Tensor"]["notes"], "input_ready")
        self.assertEqual(by_key["old.default"]["schema"], "legacy schema")
        self.assertEqual(
            by_key["old.default"]["schema_origin"], "legacy_fixture"
        )

    def test_all_scope_plans_new_entries_and_preserves_curated_templates(self):
        with tempfile.TemporaryDirectory() as temporary:
            batch = Path(temporary) / "curated.py"
            batch.write_text(
                'OPS = ["existing.Tensor", "old.default"]\n',
                encoding="utf-8",
            )
            plan = cli._plan_all_batches(
                [batch], {"existing.Tensor", "_new.default"}
            )

        self.assertEqual(
            plan, [(batch, ["existing.Tensor"]), (None, ["_new.default"])]
        )

    def test_worker_loads_packages_from_selected_build_directories(self):
        probe = """
import json
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import aten_coverage_worker as worker
worker.REPO_ROOT = Path(sys.argv[2])
worker._bootstrap_pythonpath()
import buddy
import mlir
print(json.dumps({"buddy": buddy.BUILD_ORIGIN, "mlir": mlir.BUILD_ORIGIN}))
"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            builds = {
                "BUDDY_MLIR_BUILD_DIR": {
                    "default": repo / "build",
                    "selected": root / "selected buddy",
                },
                "LLVM_MLIR_BUILD_DIR": {
                    "default": repo / "llvm/build",
                    "selected": root / "selected llvm",
                },
            }
            for variable, paths in builds.items():
                package = (
                    "buddy" if variable == "BUDDY_MLIR_BUILD_DIR" else "mlir"
                )
                suffix = (
                    Path("python_packages")
                    if package == "buddy"
                    else Path("tools/mlir/python_packages/mlir_core")
                )
                for origin, build in paths.items():
                    directory = build / suffix / package
                    directory.mkdir(parents=True)
                    (directory / "__init__.py").write_text(
                        f"BUILD_ORIGIN = {origin!r}\n", encoding="utf-8"
                    )

            variables = tuple(builds)
            for selected in ((), variables[:1], variables[1:], variables):
                with self.subTest(selected=selected):
                    env = dict(os.environ)
                    for variable in variables:
                        env.pop(variable, None)
                    env.update(
                        {
                            variable: str(builds[variable]["selected"])
                            for variable in selected
                        }
                    )
                    completed = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-c",
                            probe,
                            str(SUITE),
                            str(repo),
                        ],
                        env=env,
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    self.assertEqual(
                        json.loads(completed.stdout),
                        {
                            "buddy": (
                                "selected"
                                if variables[0] in selected
                                else "default"
                            ),
                            "mlir": (
                                "selected"
                                if variables[1] in selected
                                else "default"
                            ),
                        },
                    )

    def test_numeric_worker_uses_a_fresh_compiler_for_every_overload(self):
        @dataclass
        class Result:
            name: str
            status: str

        def run(name, entry, compiler, templates):
            compiler.append(name)
            return Result(name, "pass" if len(compiler) == 1 else "skip")

        names = ["first.default", "second.default", "third.default"]
        runner = SimpleNamespace(
            _make_compiler=list,
            _reset_dynamo_and_compiler=list,
            _resolve_entries=lambda requested, coverage: [
                (name, coverage[name]) for name in requested
            ],
            load_coverage_map=lambda _: dict.fromkeys(names),
            run_aten_op=run,
            run_aten_coverage_numeric=run,
        )
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(sys.modules, {"aten_coverage_runner": runner}),
            patch.object(sys, "stdin", io.StringIO(json.dumps(names))),
            patch.object(worker, "_bootstrap_pythonpath"),
        ):
            output = Path(temporary) / "frames.jsonl"
            self.assertEqual(
                worker._run_batch("numeric", Path(CATALOG), None, output), 0
            )
            frames = [
                json.loads(line) for line in output.read_text().splitlines()
            ]

        self.assertEqual(frames[::2], names)
        self.assertEqual(
            [record["status"] for record in frames[1::2]], ["pass"] * len(names)
        )

    def test_manifest_tracks_curated_templates_and_dtype(self):
        with tempfile.TemporaryDirectory() as temporary:
            template = Path(temporary) / "curated.py"
            template.write_text("CUSTOM_TEMPLATES = {}\n", encoding="utf-8")
            with patch.dict(os.environ, {"BUDDY_OC_DTYPE_VARIANT": "float16"}):
                before = make_manifest(
                    SUITE, ["add.Tensor"], "numeric", template_paths=[template]
                )
                template.write_text(
                    'CUSTOM_TEMPLATES = {"add.Tensor": None}\n',
                    encoding="utf-8",
                )
                after = make_manifest(
                    SUITE, ["add.Tensor"], "numeric", template_paths=[template]
                )
            with patch.dict(os.environ, {"BUDDY_OC_DTYPE_VARIANT": "bfloat16"}):
                dtype = make_manifest(
                    SUITE, ["add.Tensor"], "numeric", template_paths=[template]
                )
            self.assertNotEqual(
                before["template_sha256"], after["template_sha256"]
            )
            self.assertEqual(after["template_sha256"], dtype["template_sha256"])
            self.assertEqual(
                after["environment"]["BUDDY_OC_DTYPE_VARIANT"], "float16"
            )
            self.assertEqual(
                dtype["environment"]["BUDDY_OC_DTYPE_VARIANT"], "bfloat16"
            )

    def test_isolated_batch_recovers_after_an_overload_crashes(self):
        first = result_record({"name": "first.default", "status": "pass"})
        last = result_record({"name": "last.default", "status": "skip"})
        responses = iter(
            [
                (-11, ["first.default", first, "crash.default"]),
                (0, ["last.default", last]),
            ]
        )

        def completed(argv, **kwargs):
            code, frames = next(responses)
            Path(argv[-1]).write_text(
                "".join(json.dumps(frame) + "\n" for frame in frames)
                + ("{" if code else ""),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv, code, "native output", "")

        with patch.object(
            cli.subprocess,
            "run",
            side_effect=completed,
        ) as run:
            results = cli._run_isolated_batch(
                ["first.default", "crash.default", "last.default"],
                Path(CATALOG),
                "graph",
            )
        self.assertEqual(
            [(row.name, row.status) for row in results],
            [
                ("first.default", "pass"),
                ("crash.default", "fail"),
                ("last.default", "skip"),
            ],
        )
        self.assertEqual(results[1].reason, "coverage_worker_exit:-11")
        self.assertEqual(
            json.loads(run.call_args_list[1].kwargs["input"]), ["last.default"]
        )

    def test_single_worker_cannot_pass_after_a_native_exit(self):
        passed = result_record({"name": "add.Tensor", "status": "pass"})
        emitted = (json.dumps(passed) + "\n").encode()
        completed = subprocess.CompletedProcess([], 0, emitted, b"")
        crashed = subprocess.CompletedProcess([], -11, emitted, b"")
        with patch.object(
            unique_cli.subprocess, "run", side_effect=[completed, crashed]
        ):
            self.assertEqual(
                unique_cli._run_worker("add.Tensor")["status"], "pass"
            )
            self.assertEqual(
                unique_cli._run_worker("add.Tensor")["status"], "fail"
            )

    def test_worker_startup_failure_does_not_blame_the_first_overload(self):
        failed = subprocess.CompletedProcess([], 1, "", "import failed")
        with (
            patch.object(cli.subprocess, "run", return_value=failed),
            self.assertRaisesRegex(RuntimeError, "exited outside an overload"),
        ):
            cli._run_isolated_batch(["first.default"], Path(CATALOG), "graph")

    def test_checked_in_indexes_match_catalog_and_curated_batches(self):
        rows = json.loads((SUITE / CATALOG).read_text(encoding="utf-8"))
        unique = json.loads((SUITE / UNIQUE_OPS).read_text(encoding="utf-8"))
        source = json.loads((SUITE / PROVENANCE).read_text(encoding="utf-8"))
        keys = {_key(row) for row in rows}
        curated = _curated_names(SUITE)
        origins = Counter(row["schema_origin"] for row in rows)

        self.assertEqual(len(keys), len(rows))
        self.assertLessEqual(curated, keys)
        self.assertTrue(
            {
                _key(row)
                for row in rows
                if row["schema_origin"] == "legacy_fixture"
            }
            <= curated
        )
        self.assertEqual(
            {row["op"]: row["overload_count"] for row in unique},
            Counter(row["op"] for row in rows),
        )
        self.assertEqual(
            origins["pytorch_native"], source["pytorch_native_overloads"]
        )
        self.assertEqual(
            origins["legacy_fixture"], source["legacy_fixture_overloads"]
        )
        self.assertEqual(
            origins["pytorch_native"] + origins["legacy_fixture"], len(rows)
        )


class NativeFingerprintTests(unittest.TestCase):
    @contextmanager
    def runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            buddy = root / "selected buddy"
            llvm = root / "selected llvm"
            site = root / "selected site"
            shadowed = root / "shadowed site"
            runner = root / "selected runners"
            loader = root / "loader"
            packages = {
                "buddy": buddy / "python_packages/buddy",
                "buddy_mlir": buddy / "python_packages/buddy_mlir",
                "mlir": llvm / "tools/mlir/python_packages/mlir_core/mlir",
                "torch": site / "torch",
            }
            for name, package in packages.items():
                for directory in (package, shadowed / name):
                    directory.mkdir(parents=True)
                    (directory / "__init__.py").write_text(
                        'raise RuntimeError("Fingerprinting must not import this package")\n',
                        encoding="utf-8",
                    )
            (packages["buddy"] / "compiler").mkdir()
            files = {
                "buddy_binding": packages["buddy_mlir"] / "_mlir_libs/_mlir.so",
                "llvm_binding": packages["mlir"] / "_mlir_libs/_mlir.so",
                "buddy_runtime": buddy / "lib/libbuddy_external_rng.so",
                "buddy_versioned": buddy
                / "lib/libBuddyMLIRPythonCAPI.so.24.0git",
                "llvm_core": llvm / "lib/libMLIR.so.21.0",
                "runner": runner / "libmlir_runner_utils.so.24.0git",
                "torch_binding": packages["torch"] / "_C.so",
                "torch_core": packages["torch"] / "lib/libtorch_cpu.so",
                "torch_vendor": site / "torch.libs/libgomp.so.1",
                "openmp": loader / "libomp.so.5",
            }
            ignored = [
                shadowed / "buddy_mlir/_mlir_libs/_mlir.so",
                shadowed / "mlir/_mlir_libs/_mlir.so",
                shadowed / "torch/lib/libtorch_cpu.so",
            ]
            for library in (*files.values(), *ignored):
                library.parent.mkdir(parents=True, exist_ok=True)
                library.write_bytes(b"original native bytes")
            environment = dict.fromkeys(
                (*native.LOADER_DIRS, *native.PRELOADS), ""
            )
            environment.update(
                {
                    "BUDDY_MLIR_BUILD_DIR": str(buddy),
                    "LLVM_MLIR_BUILD_DIR": str(llvm),
                    "LLVM_LIBS_DIR": str(runner),
                    "LD_LIBRARY_PATH": str(loader),
                }
            )
            with (
                patch.dict(os.environ, environment),
                patch.object(
                    sys, "path", [str(site), str(shadowed), *sys.path]
                ),
                patch.object(
                    native.ctypes.util, "find_library", return_value=None
                ),
                patch(
                    "coverage_reporting.importlib.metadata.version",
                    return_value="2.15.0",
                ),
            ):
                yield SimpleNamespace(
                    root=root,
                    buddy=buddy,
                    llvm=llvm,
                    files=files,
                    ignored=ignored,
                )

    def manifest(self):
        return make_manifest(SUITE, ["add.Tensor"], "numeric")

    def save_result(self, output, manifest):
        prepare_result_file(output, manifest)
        output.write_text(
            json.dumps(result_record({"name": "add.Tensor", "status": "pass"}))
            + "\n",
            encoding="utf-8",
        )

    def assert_stale_resume(self, output, manifest):
        contents = output.read_bytes()
        identity = output.with_suffix(output.suffix + ".manifest.json")
        identity_contents = identity.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "manifest mismatch"):
            prepare_result_file(output, manifest)
        self.assertEqual(output.read_bytes(), contents)
        self.assertEqual(identity.read_bytes(), identity_contents)

    def test_native_manifest_uses_selected_builds_and_unshadowed_packages(self):
        with self.runtime() as runtime:
            manifest = self.manifest()
            fingerprint = manifest["native_build"]
            self.assertEqual(fingerprint["buddy_build"], str(runtime.buddy))
            self.assertEqual(fingerprint["llvm_build"], str(runtime.llvm))
            libraries = fingerprint["libraries"]
            for library in runtime.files.values():
                with self.subTest(library=library):
                    self.assertIn(str(library), libraries)
                    self.assertEqual(
                        libraries[str(library)]["resolved_path"],
                        str(library.resolve()),
                    )
            for library in runtime.ignored:
                self.assertNotIn(str(library), libraries)

    def test_same_path_size_and_mtime_rebuilds_reject_stale_resume(self):
        with self.runtime() as runtime:
            for name, library in runtime.files.items():
                with self.subTest(library=name):
                    before = self.manifest()
                    output = runtime.root / f"{name}.jsonl"
                    self.save_result(output, before)
                    previous = library.stat()
                    library.write_bytes(b"modified native bytes")
                    os.utime(
                        library, ns=(previous.st_atime_ns, previous.st_mtime_ns)
                    )
                    self.assertEqual(library.stat().st_size, previous.st_size)
                    self.assertEqual(
                        library.stat().st_mtime_ns, previous.st_mtime_ns
                    )
                    after = self.manifest()
                    self.assertEqual(
                        before["code_sha256"], after["code_sha256"]
                    )
                    self.assertEqual(
                        before["torch_distribution"],
                        after["torch_distribution"],
                    )
                    self.assertNotEqual(
                        before["native_build"], after["native_build"]
                    )
                    self.assert_stale_resume(output, after)

    def test_frontend_only_rebuild_rejects_stale_resume(self):
        with self.runtime() as runtime:
            frontend = (
                runtime.buddy / "python_packages/buddy/compiler/frontend.py"
            )
            frontend.write_text("marker = 1\n", encoding="utf-8")
            before = self.manifest()
            output = runtime.root / "results.jsonl"
            self.save_result(output, before)
            frontend.write_text("marker = 2\n", encoding="utf-8")
            after = self.manifest()
            self.assertEqual(
                before["native_build"]["libraries"],
                after["native_build"]["libraries"],
            )
            self.assert_stale_resume(output, after)

    def test_native_library_addition_and_removal_reject_stale_resume(self):
        with self.runtime() as runtime:
            library = runtime.llvm / "lib/libLLVM.so.21"
            for change in ("add", "remove"):
                with self.subTest(change=change):
                    before = self.manifest()
                    output = runtime.root / f"{change}.jsonl"
                    self.save_result(output, before)
                    if change == "add":
                        library.write_bytes(b"new runtime library")
                    else:
                        library.unlink()
                    after = self.manifest()
                    self.assertEqual(
                        str(library) in after["native_build"]["libraries"],
                        change == "add",
                    )
                    self.assertNotEqual(
                        before["native_build"], after["native_build"]
                    )
                    self.assert_stale_resume(output, after)

    def test_versioned_library_symlink_retarget_rejects_stale_resume(self):
        with self.runtime() as runtime:
            first = runtime.files["llvm_core"]
            second = runtime.llvm / "lib/libMLIR.so.22.0"
            second.write_bytes(first.read_bytes())
            link = runtime.llvm / "lib/libMLIR.so"
            try:
                link.symlink_to(first.name)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Symbolic links unavailable: {error}")
            before = self.manifest()
            output = runtime.root / "symlink.jsonl"
            self.save_result(output, before)
            self.assertEqual(
                before["native_build"]["libraries"][str(link)]["resolved_path"],
                str(first.resolve()),
            )
            link.unlink()
            link.symlink_to(second.name)
            after = self.manifest()
            self.assertEqual(
                before["native_build"]["libraries"][str(link)]["sha256"],
                after["native_build"]["libraries"][str(link)]["sha256"],
            )
            self.assertEqual(
                after["native_build"]["libraries"][str(link)]["resolved_path"],
                str(second.resolve()),
            )
            self.assert_stale_resume(output, after)


if __name__ == "__main__":
    unittest.main()
