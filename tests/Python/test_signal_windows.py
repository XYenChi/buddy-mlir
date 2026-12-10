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
# Kaiser, Bartlett, Blackman, Hamming and Hann window lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
)


def test_windows():
    # Windows
    for n in (0, 1, 8):
        for periodic in (False, True):
            check_native(
                lambda n=n, periodic=periodic: torch.kaiser_window(
                    n, periodic=periodic, beta=6.0, dtype=torch.float32
                )
            )
            check_native(
                lambda n=n, periodic=periodic: torch.bartlett_window(
                    n, periodic=periodic, dtype=torch.float32
                )
            )
            check_native(
                lambda n=n, periodic=periodic: torch.blackman_window(
                    n, periodic=periodic, dtype=torch.float32
                )
            )
            check_native(
                lambda n=n, periodic=periodic: torch.hamming_window(
                    n, periodic=periodic, dtype=torch.float32
                )
            )
            check_native(
                lambda n=n, periodic=periodic: torch.hann_window(
                    n, periodic=periodic, dtype=torch.float32
                )
            )


if __name__ == "__main__":
    test_windows()
    print("PASS: test_signal_windows")
