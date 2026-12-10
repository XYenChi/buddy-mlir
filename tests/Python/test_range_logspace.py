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
# aten.logspace, aten.range, aten.arange and FFT frequency lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
)


def test_range_logspace():
    # Logspace, range, arange, fftfreq, rfftfreq
    for steps in (0, 1, 6):
        check_native(
            lambda steps=steps: torch.logspace(
                -2.0, 3.0, steps=steps, base=10.0, dtype=torch.float32
            )
        )
        check_native(
            lambda steps=steps: torch.logspace(
                0.0, 4.0, steps=steps, base=-2.0, dtype=torch.float64
            )
        )
    out_ls = torch.empty(5, dtype=torch.float32)
    check_native(
        lambda o: torch.ops.aten.logspace.out(0.0, 2.0, 5, 2.0, out=o), out_ls
    )

    check_native(
        lambda: torch.ops.aten.range.step(1.0, 4.0, 0.5, dtype=torch.float32)
    )
    check_native(lambda: torch.ops.aten.range.default(1, 5, dtype=torch.int64))
    check_native(lambda: torch.arange(0.5, 3.0, 0.5, dtype=torch.float32))
    check_native(lambda: torch.arange(5, 5, 1, dtype=torch.int64))

    for n in (4, 5):
        check_native(lambda n=n: torch.fft.fftfreq(n, d=0.25))
        check_native(lambda n=n: torch.fft.rfftfreq(n, d=0.5))
    print("windows_range_logspace: OK")


if __name__ == "__main__":
    test_range_logspace()
    print("PASS: test_range_logspace")
