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
# Constant, reflection and replication padding backward lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_match,
    compile_native,
)


def test_padding_backward():
    torch.manual_seed(2)
    cases = [
        ("reflection_pad1d_backward", (2, 3, 6), [2, 1]),
        ("reflection_pad2d_backward", (2, 3, 5, 6), [1, 2, 2, 1]),
        ("reflection_pad3d_backward", (1, 2, 4, 5, 6), [1, 2, 1, 1, 2, 1]),
        ("replication_pad1d_backward", (2, 3, 5), [2, 3]),
        ("replication_pad2d_backward", (2, 3, 4, 5), [2, 1, 1, 2]),
        ("replication_pad3d_backward", (1, 2, 3, 4, 5), [1, 2, 2, 1, 1, 2]),
    ]
    for name, shape, pads in cases:
        pkt = getattr(torch.ops.aten, name)
        fwd_name = name.replace("_backward", "")
        fwd_pkt = getattr(torch.ops.aten, fwd_name)
        for dt in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.complex64,
        ):
            x = torch.randn(shape, dtype=dt)
            y = fwd_pkt.default(x, pads)
            g = torch.randn_like(y)
            fn, _ = compile_native(
                lambda go, inp, p=pads, op=pkt: op.default(go, inp, p)
            )
            assert_match(fn(g, x), pkt.default(g, x, pads), dt)

    # Channels-last output memory format preservation for 2D & 3D padding backward
    x_cl = torch.randn(2, 3, 5, 6).contiguous(memory_format=torch.channels_last)
    y_cl = torch.ops.aten.reflection_pad2d.default(x_cl, [1, 2, 1, 2])
    g_cl = torch.randn_like(y_cl)
    fn_cl, _ = compile_native(
        lambda go, inp: torch.ops.aten.reflection_pad2d_backward.default(
            go, inp, [1, 2, 1, 2]
        )
    )
    out_cl = fn_cl(g_cl, x_cl)
    ref_cl = torch.ops.aten.reflection_pad2d_backward.default(
        g_cl, x_cl, [1, 2, 1, 2]
    )
    assert_match(out_cl, ref_cl)
    assert out_cl.stride() == ref_cl.stride()


if __name__ == "__main__":
    test_padding_backward()
    print("PASS: test_padding_backward")
