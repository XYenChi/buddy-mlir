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
# Data-dependent dynamic output shapes: nonzero, argwhere, masked_select,
# unique and dynamic narrow.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_runtime_error,
    compile_native,
    compile_native_fx,
)

_ATEN = torch.ops.aten


def run_dynamic_unique_narrow():
    # nonzero & argwhere across dtypes, ranks, 0-D, empty, and strides.
    cases = [
        torch.tensor([[0.0, 2.0, 0.0], [-1.5, 0.0, 3.0]], dtype=torch.float32),
        torch.zeros((2, 3), dtype=torch.int64),
        torch.tensor([[[True, False], [False, True]]], dtype=torch.bool),
        torch.tensor([0, 5, 0, 9], dtype=torch.uint8),
        torch.tensor(
            [[0.0 + 0.0j, 0.0 + 2.0j], [1.0 + 0.0j, 0.0 + 0.0j]],
            dtype=torch.complex64,
        ),
        torch.tensor(7, dtype=torch.int64),
        torch.tensor(0, dtype=torch.int64),
    ]
    for x in cases:
        for op_fn in (
            lambda t: torch.nonzero(t),
            lambda t: torch.argwhere(t),
            lambda t: _ATEN.nonzero.default(t),
            lambda t: _ATEN.argwhere.default(t),
        ):
            compiled, compiler = compile_native(op_fn, dynamic_outputs=True)
            ref = op_fn(x)
            got = compiled(x)
            assert torch.equal(got, ref)
            assert got.stride() == ref.stride(), (
                got.shape,
                got.stride(),
                ref.stride(),
            )
            assert compiler.imported_graphs

    # nonzero.out via direct FX graph.
    x_nz = torch.tensor([[1, 0, 2], [0, 3, 0]], dtype=torch.int64)
    out_nz = torch.empty((0, 2), dtype=torch.int64)
    fn_nz_out, compiler = compile_native_fx(
        lambda a, o: _ATEN.nonzero.out(a, out=o), x_nz, out_nz.clone()
    )
    ref_buf = out_nz.clone()
    ref_ret = _ATEN.nonzero.out(x_nz, out=ref_buf)
    got_buf = out_nz.clone()
    got_ret = fn_nz_out(x_nz, got_buf)
    assert torch.equal(got_ret, ref_ret)
    assert torch.equal(got_buf, ref_buf)
    assert got_buf.stride() == ref_buf.stride()
    assert torch._C._is_alias_of(got_ret, got_buf)
    assert compiler.imported_graphs

    # masked_select (.default and .out) with broadcasting & complex.
    for x, mask in (
        (
            torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            torch.tensor([[True, False, True]]),
        ),
        (
            torch.tensor([[1.0 + 2.0j], [3.0 - 4.0j]], dtype=torch.complex64),
            torch.tensor([[True, False], [False, True]]),
        ),
        (
            torch.tensor([10, 20, 30], dtype=torch.int64),
            torch.tensor([False, False, False]),
        ),
    ):
        compiled, compiler = compile_native(
            lambda a, m: torch.masked_select(a, m), dynamic_outputs=True
        )
        ref = torch.masked_select(x, mask)
        got = compiled(x, mask)
        assert torch.equal(got, ref)
        assert compiler.imported_graphs

    ms_x = torch.tensor([10.0, 20.0, 30.0, 40.0])
    ms_m = torch.tensor([False, True, False, True])
    ms_out = torch.empty((0,), dtype=torch.float32)
    fn_ms_out, compiler = compile_native_fx(
        lambda a, m, o: _ATEN.masked_select.out(a, m, out=o),
        ms_x,
        ms_m,
        ms_out.clone(),
    )
    ref_ms = ms_out.clone()
    _ATEN.masked_select.out(ms_x, ms_m, out=ref_ms)
    got_ms = ms_out.clone()
    ret_ms = fn_ms_out(ms_x, ms_m, got_ms)
    assert torch.equal(got_ms, ref_ms)
    assert torch._C._is_alias_of(ret_ms, got_ms)
    assert compiler.imported_graphs

    # torch.unique, _unique, _unique2, unique_dim, unique_consecutive.
    u_inputs = [
        torch.tensor([3, 1, 2, 1, 3, 3, -2], dtype=torch.int64),
        torch.tensor([[3.0, -0.0, 0.0], [1.5, 3.0, 1.5]], dtype=torch.float32),
        torch.tensor([True, False, True, True], dtype=torch.bool),
        torch.tensor([5, 2, 5, 1], dtype=torch.uint8),
        torch.empty((0,), dtype=torch.int64),
        torch.tensor(42, dtype=torch.int64),
    ]
    for u_in in u_inputs:
        for ret_inv in (False, True):
            for ret_cnt in (False, True):
                compiled, compiler = compile_native(
                    lambda a, ri=ret_inv, rc=ret_cnt: torch.unique(
                        a, sorted=True, return_inverse=ri, return_counts=rc
                    ),
                    dynamic_outputs=True,
                )
                ref = torch.unique(
                    u_in,
                    sorted=True,
                    return_inverse=ret_inv,
                    return_counts=ret_cnt,
                )
                got = compiled(u_in)
                if isinstance(ref, tuple):
                    for g_i, r_i in zip(got, ref):
                        assert torch.equal(g_i, r_i)
                else:
                    assert torch.equal(got, ref)
                assert compiler.imported_graphs

                compiled_c, compiler_c = compile_native(
                    lambda a, ri=ret_inv, rc=ret_cnt: torch.unique_consecutive(
                        a, return_inverse=ri, return_counts=rc
                    ),
                    dynamic_outputs=True,
                )
                ref_c = torch.unique_consecutive(
                    u_in, return_inverse=ret_inv, return_counts=ret_cnt
                )
                got_c = compiled_c(u_in)
                if isinstance(ref_c, tuple):
                    for g_i, r_i in zip(got_c, ref_c):
                        assert torch.equal(g_i, r_i)
                else:
                    assert torch.equal(got_c, ref_c)
                assert compiler_c.imported_graphs

    # Multi-dimensional unique_dim and unique_consecutive(..., dim=...).
    u_dim_in = torch.tensor(
        [[[1, 2], [1, 2], [0, 3]], [[1, 2], [1, 2], [0, 3]]],
        dtype=torch.int64,
    )
    for dim in (0, 1, -1):
        for ret_inv in (False, True):
            for ret_cnt in (False, True):
                fn_ud, comp_ud = compile_native(
                    lambda a, d=dim, ri=ret_inv, rc=ret_cnt: torch.unique(
                        a,
                        sorted=True,
                        return_inverse=ri,
                        return_counts=rc,
                        dim=d,
                    ),
                    dynamic_outputs=True,
                )
                ref = torch.unique(
                    u_dim_in,
                    sorted=True,
                    return_inverse=ret_inv,
                    return_counts=ret_cnt,
                    dim=dim,
                )
                got = fn_ud(u_dim_in)
                if isinstance(ref, tuple):
                    for g_i, r_i in zip(got, ref):
                        assert torch.equal(g_i, r_i)
                else:
                    assert torch.equal(got, ref)
                assert comp_ud.imported_graphs

                fn_uc, comp_uc = compile_native(
                    lambda a, d=dim, ri=ret_inv, rc=ret_cnt: (
                        torch.unique_consecutive(
                            a, return_inverse=ri, return_counts=rc, dim=d
                        )
                    ),
                    dynamic_outputs=True,
                )
                ref_c = torch.unique_consecutive(
                    u_dim_in,
                    return_inverse=ret_inv,
                    return_counts=ret_cnt,
                    dim=dim,
                )
                got_c = fn_uc(u_dim_in)
                if isinstance(ref_c, tuple):
                    for g_i, r_i in zip(got_c, ref_c):
                        assert torch.equal(g_i, r_i)
                else:
                    assert torch.equal(got_c, ref_c)
                assert comp_uc.imported_graphs

    # Direct ATen _unique, _unique2, unique_dim, unique_consecutive + .out.
    v1d = torch.tensor([4, 2, 4, 1, 2, 2], dtype=torch.int64)
    for aten_fn in (
        lambda a: _ATEN._unique.default(a, True, True),
        lambda a: _ATEN._unique2.default(a, True, True, True),
        lambda a: _ATEN.unique_consecutive.default(a, True, True, None),
    ):
        fn_a, comp_a = compile_native(aten_fn, dynamic_outputs=True)
        for g_i, r_i in zip(fn_a(v1d), aten_fn(v1d)):
            assert torch.equal(g_i, r_i)
        assert comp_a.imported_graphs

    o0 = torch.empty((0,), dtype=torch.int64)
    o1 = torch.empty((0,), dtype=torch.int64)
    o2 = torch.empty((0,), dtype=torch.int64)
    fn_u2_out, comp_u2 = compile_native_fx(
        lambda a, b0, b1, b2: _ATEN._unique2.out(
            a, True, True, True, out0=b0, out1=b1, out2=b2
        ),
        v1d,
        o0.clone(),
        o1.clone(),
        o2.clone(),
    )
    r0, r1, r2 = o0.clone(), o1.clone(), o2.clone()
    _ATEN._unique2.out(v1d, True, True, True, out0=r0, out1=r1, out2=r2)
    g0, g1, g2 = o0.clone(), o1.clone(), o2.clone()
    ret_u2 = fn_u2_out(v1d, g0, g1, g2)
    assert torch.equal(g0, r0) and torch.equal(g1, r1) and torch.equal(g2, r2)
    assert torch._C._is_alias_of(ret_u2[0], g0)
    assert comp_u2.imported_graphs

    # narrow.default and dynamic-offset narrow.Tensor (plus OOB assertion).
    nx = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    fn_nd, comp_nd = compile_native(lambda a: _ATEN.narrow.default(a, 1, -3, 2))
    assert torch.equal(fn_nd(nx), _ATEN.narrow.default(nx, 1, -3, 2))
    assert comp_nd.imported_graphs

    for call_fn in (
        lambda a, s: torch.narrow(a, 1, s, 2),
        lambda a, s: a.narrow(1, s, 2),
        lambda a, s: _ATEN.narrow.Tensor(a, -2, s, 2),
    ):
        fn_nt, comp_nt = compile_native(call_fn)
        for start_val in (0, 1, 2, -2, -4):
            s_t = torch.tensor(start_val, dtype=torch.int64)
            assert torch.equal(fn_nt(nx, s_t), call_fn(nx, s_t))
        assert comp_nt.imported_graphs
        assert_runtime_error(fn_nt, nx, torch.tensor(3, dtype=torch.int64))
        assert_runtime_error(fn_nt, nx, torch.tensor(-5, dtype=torch.int64))

    print("PASS dynamic_unique_narrow")


if __name__ == "__main__":
    run_dynamic_unique_narrow()
    print("PASS: test_dynamic_output_shapes")
