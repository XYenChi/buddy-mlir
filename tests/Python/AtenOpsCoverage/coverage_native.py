"""Locate and fingerprint native libraries used by ATen coverage workers."""

from __future__ import annotations

import ctypes.util
import hashlib
import importlib.machinery
import importlib.util
import os
import re
import sys
from pathlib import Path

SHARED_LIBRARY = re.compile(
    r"(?:\.so(?:\.[0-9][\w.-]*)?|\.dylib|\.dll|\.pyd)$", re.I
)
LOADER_DIRS = (
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
)
PRELOADS = ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES")
RUNTIME_PREFIXES = (
    "libllvm",
    "libmlir",
    "libbuddy",
    "libomp",
    "libgomp",
    "libiomp",
    "libtorch",
    "libc10",
)


def build_directories(repo: Path) -> tuple[Path, Path]:
    buddy = Path(os.environ.get("BUDDY_MLIR_BUILD_DIR") or repo / "build")
    llvm = Path(os.environ.get("LLVM_MLIR_BUILD_DIR") or repo / "llvm/build")
    return buddy.absolute(), llvm.absolute()


def worker_python_paths(buddy: Path, llvm: Path) -> list[str]:
    return [
        str(llvm / "tools/mlir/python_packages/mlir_core"),
        str(buddy / "python_packages"),
    ]


def _package_dirs(name: str, paths: list[str]) -> list[Path]:
    spec = importlib.machinery.PathFinder.find_spec(name, paths)
    if spec is None and name not in sys.modules:
        # Support editable installs registered through a custom import finder.
        spec = importlib.util.find_spec(name)
    if spec is None or spec.submodule_search_locations is None:
        return []
    return [Path(path).absolute() for path in spec.submodule_search_locations]


def _libraries(directory: Path, *, recursive=False, prefixes=()):
    if not directory.is_dir():
        return
    entries = directory.rglob("*") if recursive else directory.iterdir()
    for entry in entries:
        if (
            SHARED_LIBRARY.search(entry.name)
            and (not prefixes or entry.name.lower().startswith(prefixes))
            and entry.is_file()
        ):
            yield entry


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint_files(files) -> dict:
    resolved_hashes = {}
    fingerprints = {}
    for path in sorted(files):
        target = path.resolve(strict=True)
        if target not in resolved_hashes:
            resolved_hashes[target] = _sha256(target)
        fingerprints[str(path)] = {
            "resolved_path": str(target),
            "sha256": resolved_hashes[target],
        }
    return fingerprints


def native_build_fingerprint(suite: Path) -> dict:
    """Hash native Python extensions and libraries in the selected runtime."""
    buddy, llvm = build_directories(suite.parents[2])
    paths = [str(suite), *worker_python_paths(buddy, llvm), *sys.path]
    files = set(_libraries(buddy / "lib"))
    files.update(_libraries(llvm / "lib"))

    # These packages may come from PYTHONPATH or an installed wheel when the
    # default build tree is absent. Do not fingerprint a shadowed package.
    for name in ("buddy_mlir", "mlir", "torch"):
        for package in _package_dirs(name, paths):
            files.update(_libraries(package))
            if name == "torch":
                files.update(_libraries(package / "lib", recursive=True))
                files.update(
                    _libraries(package.parent / "torch.libs", recursive=True)
                )
            else:
                files.update(_libraries(package / "_mlir_libs", recursive=True))

    # Match the frontend's lexical fallbacks, including out-of-tree builds.
    frontends = [
        package / "compiler" for package in _package_dirs("buddy", paths)
    ]
    for frontend in frontends:
        lib_dir = Path(os.path.abspath(frontend / "../../../lib"))
        files.update(_libraries(lib_dir))
    explicit_runner_dir = os.environ.get("LLVM_LIBS_DIR")
    runner_dirs = (
        [Path(explicit_runner_dir).absolute()]
        if explicit_runner_dir
        else [
            Path(os.path.abspath(frontend / "../../../../llvm/build/lib"))
            for frontend in frontends
        ]
    )
    for directory in runner_dirs:
        files.update(_libraries(directory, prefixes=RUNTIME_PREFIXES))
    for root in {llvm, *(directory.parent for directory in runner_dirs)}:
        files.update(
            _libraries(
                root / "runtimes/runtimes-bins/openmp/runtime/src",
                prefixes=("libomp",),
            )
        )

    # The JIT can reuse the OpenMP runtime provided by Torch or the loader.
    openmp = ctypes.util.find_library("omp")
    if openmp and Path(openmp).is_absolute() and Path(openmp).is_file():
        files.add(Path(openmp))
    for key in LOADER_DIRS:
        for directory in os.environ.get(key, "").split(os.pathsep):
            if directory:
                files.update(
                    _libraries(
                        Path(directory).absolute(), prefixes=RUNTIME_PREFIXES
                    )
                )
    preloads = (
        *os.environ.get("LD_PRELOAD", "").replace(os.pathsep, " ").split(),
        *os.environ.get("DYLD_INSERT_LIBRARIES", "").split(os.pathsep),
    )
    for entry in preloads:
        path = Path(entry).absolute()
        if path.is_file():
            files.add(path)

    return {
        "buddy_build": str(buddy),
        "llvm_build": str(llvm),
        "libraries": _fingerprint_files(files),
        "frontend_python": _fingerprint_files(
            path
            for frontend in frontends
            for path in frontend.rglob("*.py")
            if path.is_file()
        ),
    }
