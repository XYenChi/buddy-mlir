# BUDDY MLIR

An MLIR-based compiler framework designed for a co-design ecosystem from DSL (domain-specific languages) to DSA (domain-specific architectures). ([Project page](https://buddy.ruyiai.org/))

## Quick Start with PyTorch (`torch.compile` / `torch.export`)

### Online Installation via `pip`

Install PyTorch and the latest prebuilt `buddy` wheel (Python >= 3.12, Linux `x86_64` or `riscv64`) directly from [GitHub Releases](https://github.com/buddy-compiler/buddy-mlir/releases):

```bash
# Linux x86_64: install PyTorch (CPU index) and the latest prebuilt buddy wheel
pip install "torch>=2.10.0" numpy --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install --no-index --no-deps --find-links "$(curl -fsSLI -o /dev/null -w '%{url_effective}' https://github.com/buddy-compiler/buddy-mlir/releases/latest | sed 's|/releases/tag/|/releases/expanded_assets/|')" buddy
```

On a native Linux `riscv64` host, fetch `torch` from the Ruyi package index alongside the `riscv64` wheel from GitHub Releases:

```bash
uv pip install --index-strategy unsafe-best-match --extra-index-url https://ruyirepo.ruyicommunity.cn/pypi/simple/ "torch>=2.10.0" numpy
uv pip install --no-index --no-deps --find-links "$(curl -fsSLI -o /dev/null -w '%{url_effective}' https://github.com/buddy-compiler/buddy-mlir/releases/latest | sed 's|/releases/tag/|/releases/expanded_assets/|')" buddy
```

### 1. In-Process JIT Compilation (`torch.compile`)

Use `dynamo_compiler` (`buddy.compiler.frontend`) as a plug-and-play `torch.compile` backend to lower captured FX graphs through MLIR and execute them in-process:

```python
import torch
from buddy.compiler.frontend import dynamo_compiler


class MatrixMultiply(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


model = MatrixMultiply()
compiled_model = torch.compile(model, backend=dynamo_compiler)

a = torch.randn(256, 256, dtype=torch.float32)
b = torch.randn(256, 256, dtype=torch.float32)
out = compiled_model(a, b)
assert torch.allclose(out, model(a, b), atol=1e-4, rtol=1e-4)
```

> **Note:** When running in-process JIT execution outside a local `buddy-mlir` source build tree, point `LLVM_LIBS_DIR` to the directory containing `libmlir_runner_utils.so`, `libmlir_c_runner_utils.so`, and `libomp.so` (e.g., `llvm/build/lib` or the `lib/` directory extracted from the release `buddy-*.tar.zst` archive).

### 2. Ahead-of-Time Graph & MLIR Export (`torch.export`)

Use `DynamoCompiler.importer_by_export` (powered by `torch.export.export`) to export a `torch.nn.Module` and lower it into MLIR dialects (`tosa` / `linalg`):

```python
import torch
from torch._inductor.decomposition import decompositions as inductor_decomp
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa


class MatMulRelu(torch.nn.Module):
    def forward(self, a, b):
        return torch.relu(torch.matmul(a, b))


model = MatMulRelu().eval()
a = torch.randn(64, 64, dtype=torch.float32)
b = torch.randn(64, 64, dtype=torch.float32)

compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)
with torch.no_grad():
    graphs = compiler.importer_by_export(model, a, b)

graphs[0].lower_to_top_level_ir()
print(graphs[0]._imported_module)
```

For parameterized `torch.nn.Module` models (with weights and biases), use `compiler.importer(model, *inputs)` to extract both the MLIR graph and flat model parameters (`compiler.imported_params[graphs[0]]`). See [`examples/BuddyJIT/README.md`](examples/BuddyJIT/README.md) for executing exported graphs via `compiler.dynamo_run()`, and [Building and running the model](#building-and-running-the-model) for compiling full HuggingFace models into standalone `.rax` packages for `buddy-cli`.

## Getting Started

### Dependencies

- **LLVM/MLIR dependencies**

Please make sure [the dependencies](https://llvm.org/docs/GettingStarted.html#requirements) are available
on your machine.

- **Other dependencies**

```
sudo apt install flatbuffers-compiler libflatbuffers-dev libnuma-dev
```

### Clone and Initialize

```
git clone git@github.com:buddy-compiler/buddy-mlir.git
cd buddy-mlir
git submodule update --init llvm
```

### Prepare Python Environment

pip

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

uv

```
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

conda

```
conda activate <your virtual environment name>
cd buddy-mlir
pip install -r requirements.txt
```

On a RISC-V host, add the Ruyi package index for the riscv64 wheels, see
[docs/RVVEnvironment.md](docs/RVVEnvironment.md).

### Build and Test LLVM/MLIR/CLANG

```
cd buddy-mlir
cmake -G Ninja -S llvm/llvm -B llvm/build \
    -DLLVM_ENABLE_PROJECTS="mlir;clang" \
    -DLLVM_ENABLE_RUNTIMES="openmp" \
    -DLLVM_TARGETS_TO_BUILD="host;RISCV" \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DOPENMP_ENABLE_LIBOMPTARGET=OFF \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DPython3_EXECUTABLE="$(which python)" \
    -DPython_EXECUTABLE="$(which python)"
ninja -C llvm/build check-clang check-mlir check-openmp
```

If your target machine includes an NVIDIA GPU, you can add the following configuration:

```
-DLLVM_TARGETS_TO_BUILD="host;RISCV;NVPTX" \
-DMLIR_ENABLE_CUDA_RUNNER=ON \
```

### Build buddy-mlir

```
cd buddy-mlir
cmake -G Ninja -S . -B build \
    -DMLIR_DIR=$PWD/llvm/build/lib/cmake/mlir \
    -DLLVM_DIR=$PWD/llvm/build/lib/cmake/llvm \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=ON \
    -DPython3_EXECUTABLE="$(which python)" \
    -DPython_EXECUTABLE="$(which python)"
ninja -C build
ninja -C build check-buddy
```

Set the `PYTHONPATH` environment variable to include both the LLVM/MLIR Python bindings and `buddy-mlir` Python packages:

```
export BUDDY_MLIR_BUILD_DIR=$PWD/build
export LLVM_MLIR_BUILD_DIR=$PWD/llvm/build
export PYTHONPATH=${BUDDY_MLIR_BUILD_DIR}/python_packages:${PYTHONPATH}
```

If you want to test your model end-to-end conversion and inference, you can add the following configuration

```
cmake -G Ninja -S . -B build -DBUDDY_ENABLE_E2E_TESTS=ON
ninja -C build check-e2e
```

### Building and running the model

Use the following to build:

```bash
cd buddy-mlir
python3 tools/buddy-codegen/build_model.py \
  --spec models/deepseek_r1/specs/f32.json \
  --build-dir build
```

For Whisper, use the same build entry point with the Whisper spec:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/whisper/specs/base.json \
  --build-dir build
```

DeepSeek R1, Whisper, and Qwen3-VL support template-based layer-partitioned compilation. It is disabled by default. Enable it explicitly by passing
`--cmake-args=-DBUDDY_MODEL_LAYER_PARTITION=ON` to `build_model.py`. DeepSeek R1 also retains the existing `PartitionedGraphDriver` workflow. See [Layer Partitioning](docs/LayerPartitioning.md) for details.

For example, enable template-based layer partitioning for Whisper with:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/whisper/specs/base.json \
  --build-dir build \
  --cmake-args=-DBUDDY_MODEL_LAYER_PARTITION=ON
```

To import weights from a **local** HuggingFace style directory (offline or a custom path), pass `--local-model` to that directory (it must contain `config.json` and the weight files). If you omit `--hf-config`, `build_model.py` uses `<local-model>/config.json` for codegen when present:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/deepseek_r1/specs/f32.json \
  --build-dir build \
  --local-model /path/to/DeepSeek-R1-Distill-Qwen-1.5B
```

If CMake is configured with `-DBUDDY_BUILD_DEEPSEEK_R1_MODEL=ON`, you can build the model with:

```bash
ninja deepseek_r1_model_so deepseek_r1_rax
```

To build the DeepSeek R1 f32 tiered KV cache variant for use with `buddy-cli`,
use the dedicated spec:

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/deepseek_r1/specs/f32_tiered_kv_cache.json \
  --build-dir build
```

For DeepSeek R1, we recommend `--temperature 0.6 --top-p 0.95`.
Use a temperature in `[0.5, 0.7]`, preferably `0.6`; greedy decoding
(`--temperature 0`) may increase repetition.

```bash
./build/bin/buddy-cli \
  --model ./build/models/deepseek_r1/deepseek_r1.rax \
  --temperature 0.6 --top-p 0.95 \
  --prompt "Tell me a joke in 200 words."

# Equivalent to: numactl --cpunodebind=0,1,2,3 --interleave=0,1,2,3 taskset -c 0-47
./build/bin/buddy-cli \
  --numa 0,1,2,3 \
  --cpus 0-47 \
  --model ./build/models/deepseek_r1/deepseek_r1.rax \
  --temperature 0.6 --top-p 0.95 \
  --prompt "Tell me a joke in 200 words."
```

Whisper uses the same `.rax` / `buddy-cli` deployment path, with an audio input:

```bash
./build/bin/buddy-cli \
  --model ./build/models/whisper/whisper.rax \
  --audio ./build/models/whisper/audio.wav
```

#### Qwen3-VL (vision-language OCR)

`models/qwen3_vl` is a self-contained vision-language model (ViT + DeepStack
encoder feeding a dense Qwen3 decoder) that runs end-to-end on buddy-compiled
kernels via `buddy-cli`. Use the same `tools/buddy-codegen/build_model.py` entry
point with the Qwen3-VL spec (a local HuggingFace snapshot is required):

```bash
python3 tools/buddy-codegen/build_model.py \
  --spec models/qwen3_vl/specs/instruct_2b.json \
  --build-dir build \
  --local-model /path/to/Qwen3-VL-2B-Instruct

./build/bin/buddy-cli \
  --model ./build/models/qwen3_vl/qwen3_vl.rax \
  --image ./models/qwen3_vl/test_text.png \
  --prompt "Read all the text in the image."
```

See [`models/qwen3_vl/README.md`](models/qwen3_vl/README.md) for prerequisites and
details.

## Build Python Package

We use `setuptools` to bundle CMake outputs (Python packages, `bin/`, and
`lib/`) into a single wheel.

Build x86_64 artifacts:

```bash
./scripts/release.sh cp312 0.0.0 x86_64
```

Build riscv64 artifacts:

```bash
./scripts/release.sh cp312 0.0.0 riscv64
```

This script calls `docker run` internally to enter the official manylinux container,
builds LLVM and buddy_mlir, and writes artifacts to:

- `./build-docker/x86_64/buddy/<py_tag>-abi3/<buddy_hash>/target`
- `./build-docker/riscv64/buddy/<py_tag>-abi3/<buddy_hash>/target`

See the [manylinux build workflow](.github/workflows/build-manylinux.yml) for the
current build and release steps.

Install and test the wheel:

```bash
pip install buddy-*.whl --no-deps
python -c "import buddy; import buddy_mlir; print('ok')"
buddy-opt --help
```

## Releases & Cadence

`buddy-mlir` follows an automated release schedule managed by the [`build-manylinux` workflow](.github/workflows/build-manylinux.yml) (running daily at `18:30 UTC` / `02:30 Asia/Shanghai` after passing the `check-buddy` test suite inside official `manylinux` containers):

- **Weekly Stable Releases (`release/v*`)**: Published automatically **every Sunday** as `release/v<MAJOR>.<MINOR>.<PATCH>` and marked as the latest release on [GitHub Releases](https://github.com/buddy-compiler/buddy-mlir/releases).
- **Nightly Pre-releases (`nightly/v*`)**: Published **Monday through Saturday** as `nightly/v<MAJOR>.<MINOR>.<PATCH>.dev<YYYYMMDD>` whenever new commits have landed on `main` since the previous release.
- **On-Demand Releases**: Manual `patch`, `minor`, and `major` releases can also be triggered via workflow dispatch when needed.

Each release publishes prebuilt Linux `x86_64` and `riscv64` artifacts:

- `buddy-<version>-cp312-abi3-manylinux_*.whl`: Prebuilt Python wheel targeting the CPython 3.12+ Stable ABI (`abi3`), bundling `buddy`, `buddy_mlir` Python bindings, and CLI entry points (`buddy-opt`, `buddy-translate`, `buddy-llc`, `buddy-cli`, `rax-pack`, `rax-inspect`).
- `buddy-<version>-cp312-abi3-manylinux_*.tar.zst` and `llvm-<llvm_version>-cp312-abi3-manylinux_*.tar.zst`: Self-contained binary and library archives (including MLIR runner libraries and OpenMP runtime).
- `buddy-cli-<version>.<arch>`: Standalone native CLI binary for executing `.rax` model bundles on `x86_64` and `riscv64`.

## Examples

We provide examples to demonstrate how to use the passes and interfaces in `buddy-mlir`, including IR-level transformations, domain-specific applications, and testing demonstrations.

For more details, please see the [examples documentation](./examples/README.md).

### Triton FPGA frontend boundary

Triton AST/TTIR compilation is provided by the external triton-riscv AOT
frontend. Buddy consumes verified standard buffer Contracts and owns BOSCAME
planning, emission and firmware construction. All Triton Python examples and the
ViT model live in `triton-riscv/examples/BOSCAMEFPGA`. Buddy's three standalone
examples live in `examples/BOSCAMEFPGA` and start at `kernel.frontend.mlir`.
See [Kernel Contract v1](docs/KernelContract.md).

BOSCAME reading map:

- Board examples / upload: [examples/BOSCAMEFPGA/README.md](examples/BOSCAMEFPGA/README.md)
- Host dialect demos: [examples/BOSCAMEDialect/README.md](examples/BOSCAMEDialect/README.md)
- Firmware runtime: [runtime/boscame/README.md](runtime/boscame/README.md)
- Pipeline: [docs/BOSCAMEKernelContractPipeline.md](docs/BOSCAMEKernelContractPipeline.md)

## Contributions

We welcome contributions to our open-source project!

Before contributing, please read the [Contributor Guide](https://buddy.ruyiai.org/Pages/ContributorGuide.html) and [Code Style](https://buddy.ruyiai.org/Pages/Documentation/CodeStyle.html).

To maintain code quality, this project provides pre-commit checks:

```
pre-commit install
```

## How to Cite

If you find our project and research useful or refer to it in your own work, please cite the survey paper in which the Buddy Compiler design was first proposed:

```
@article{zhang2023compiler,
  title={Compiler Technologies in Deep Learning Co-Design: A Survey},
  author={Zhang, Hongbin and Xing, Mingjie and Wu, Yanjun and Zhao, Chen},
  journal={Intelligent Computing},
  year={2023},
  publisher={AAAS}
}
```

For direct access to the paper, please visit [Compiler Technologies in Deep Learning Co-Design: A Survey](https://spj.science.org/doi/10.34133/icomputing.0040).
