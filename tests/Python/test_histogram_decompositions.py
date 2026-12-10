# ===----------------------------------------------------------------------=== #
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------=== #
#
# aten.histogram and aten.histogramdd lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
    compile_native,
)


def _compile_fn(fn):
    return compile_native(fn, use_inductor=False)


def test_histograms():
    # histogram & histogramdd
    h_in = torch.tensor([-1.5, -0.5, 0.25, 0.75, 1.5, 2.0])
    h_edges = torch.tensor([-2.0, 0.0, 1.0, 2.0])
    h_w = torch.tensor([1.0, 2.0, 0.5, 1.5, 1.0, 3.0])
    check_native(lambda x, b: torch.histogram(x, b), h_in, h_edges)
    check_native(
        lambda x, w: torch.histogram(
            x, bins=4, range=(-2.0, 2.0), weight=w, density=True
        ),
        h_in,
        h_w,
    )
    check_native(lambda x: torch.histogram(x, bins=3), h_in)

    compiled_h, _ = _compile_fn(lambda x: torch.histogram(x, bins=3))
    try:
        compiled_h(torch.tensor([0.0, float("nan"), 1.0]))
        raise AssertionError("expected histogram NaN range RuntimeError")
    except RuntimeError as exc:
        assert "histogram" in str(exc)

    hdd_in = torch.tensor(
        [[-0.5, 0.1], [0.2, 0.8], [0.9, 0.4], [1.0, 1.0]], dtype=torch.float32
    )
    e0 = torch.tensor([-1.0, 0.0, 1.0])
    e1 = torch.tensor([0.0, 0.5, 1.0])
    check_native(
        lambda x, a, b: torch.histogramdd(x, bins=[a, b], density=True),
        hdd_in,
        e0,
        e1,
    )
    print("assertions_hist: OK")


if __name__ == "__main__":
    test_histograms()
    print("PASS: test_histogram_decompositions")
