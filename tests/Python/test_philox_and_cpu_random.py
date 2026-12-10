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
# Keyed Philox RNG and stateful CPU non-uniform distributions.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    compile_native,
    require_cpu_kernels,
)

_ATEN = torch.ops.aten


def run_philox_and_rng():
    # Keyed Philox .default, .out, .Tensor, .Tensor_out, and in-place ops.
    key = torch.tensor([12345, 67890], dtype=torch.uint64)
    if hasattr(_ATEN, "_philox_key_split"):
        fn_ks, _ = compile_native(
            lambda k: _ATEN._philox_key_split.default(k, 4)
        )
        assert torch.equal(fn_ks(key), _ATEN._philox_key_split.default(key, 4))
    if hasattr(_ATEN, "_philox_key_fold_in"):
        fn_kf, _ = compile_native(
            lambda k: _ATEN._philox_key_fold_in.default(k, 7)
        )
        assert torch.equal(
            fn_kf(key), _ATEN._philox_key_fold_in.default(key, 7)
        )
        inc = torch.tensor(9, dtype=torch.uint64)
        fn_kft, _ = compile_native(
            lambda k, c: _ATEN._philox_key_fold_in.Tensor(k, c)
        )
        assert torch.equal(
            fn_kft(key, inc), _ATEN._philox_key_fold_in.Tensor(key, inc)
        )

    if hasattr(_ATEN, "_philox_uniform"):
        for dtype in (torch.float32, torch.float64):
            atol = 2 * torch.finfo(dtype).eps
            tmpl = torch.zeros((3, 4), dtype=dtype)
            fn_ud, _ = compile_native(
                lambda x, k: _ATEN._philox_uniform.default(x, k, -1.5, 2.5)
            )
            torch.testing.assert_close(
                fn_ud(tmpl, key),
                _ATEN._philox_uniform.default(tmpl, key, -1.5, 2.5),
                rtol=0,
                atol=atol,
            )
            fn_uo, _ = compile_native(
                lambda x, k, o: _ATEN._philox_uniform.out(
                    x, k, -1.5, 2.5, out=o
                )
            )
            out_ref = torch.empty_like(tmpl)
            out_got = torch.empty_like(tmpl)
            _ATEN._philox_uniform.out(tmpl, key, -1.5, 2.5, out=out_ref)
            ret_got = fn_uo(tmpl, key, out_got)
            torch.testing.assert_close(out_got, out_ref, rtol=0, atol=atol)
            assert torch._C._is_alias_of(ret_got, out_got)

            if hasattr(_ATEN._philox_uniform, "Tensor"):
                lo = torch.tensor([[-2.0], [0.0], [1.0]], dtype=dtype)
                hi = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=dtype)
                fn_ut, _ = compile_native(
                    lambda x, k, a, b: _ATEN._philox_uniform.Tensor(x, k, a, b)
                )
                torch.testing.assert_close(
                    fn_ut(tmpl, key, lo, hi),
                    _ATEN._philox_uniform.Tensor(tmpl, key, lo, hi),
                    rtol=0,
                    atol=atol,
                )
            if hasattr(_ATEN._philox_uniform, "Tensor_out"):
                lo = torch.tensor([[-2.0], [0.0], [1.0]], dtype=dtype)
                hi = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=dtype)
                fn_uto, _ = compile_native(
                    lambda x, k, a, b, o: _ATEN._philox_uniform.Tensor_out(
                        x, k, a, b, out=o
                    )
                )
                or_t = torch.empty_like(tmpl)
                og_t = torch.empty_like(tmpl)
                _ATEN._philox_uniform.Tensor_out(tmpl, key, lo, hi, out=or_t)
                rg_t = fn_uto(tmpl, key, lo, hi, og_t)
                torch.testing.assert_close(og_t, or_t, rtol=0, atol=atol)
                assert torch._C._is_alias_of(rg_t, og_t)

    if hasattr(_ATEN, "_philox_normal"):
        for dtype in (torch.float32, torch.float64):
            tmpl = torch.zeros((3, 5), dtype=dtype)
            fn_no, _ = compile_native(
                lambda x, k, o: _ATEN._philox_normal.out(x, k, 0.5, 1.75, out=o)
            )
            out_ref = torch.empty_like(tmpl)
            out_got = torch.empty_like(tmpl)
            _ATEN._philox_normal.out(tmpl, key, 0.5, 1.75, out=out_ref)
            ret_got = fn_no(tmpl, key, out_got)
            torch.testing.assert_close(out_got, out_ref, rtol=1e-6, atol=1e-6)
            assert torch._C._is_alias_of(ret_got, out_got)

    if hasattr(_ATEN, "_philox_randint"):
        for dtype in (torch.int32, torch.int64):
            tmpl = torch.zeros((4, 5), dtype=dtype)
            fn_ro, _ = compile_native(
                lambda x, k, o: _ATEN._philox_randint.out(x, k, -10, 25, out=o)
            )
            out_ref = torch.empty_like(tmpl)
            out_got = torch.empty_like(tmpl)
            _ATEN._philox_randint.out(tmpl, key, -10, 25, out=out_ref)
            ret_got = fn_ro(tmpl, key, out_got)
            assert torch.equal(out_got, out_ref)
            assert torch._C._is_alias_of(ret_got, out_got)

    # Stateful CPU generator non-uniform RNGs: bit-exact stream & RNG state.
    def _verify_rng_stream(fn, *args, check_out_idx=None):
        compiled, compiler = compile_native(fn)
        for seed in (7, 2026):
            torch.manual_seed(seed)
            ref_args1 = [
                a.clone() if isinstance(a, torch.Tensor) else a for a in args
            ]
            ref_args2 = [
                a.clone() if isinstance(a, torch.Tensor) else a for a in args
            ]
            ref1 = fn(*ref_args1)
            ref2 = fn(*ref_args2)
            end_state = torch.get_rng_state()

            torch.manual_seed(seed)
            got_args1 = [
                a.clone() if isinstance(a, torch.Tensor) else a for a in args
            ]
            got_args2 = [
                a.clone() if isinstance(a, torch.Tensor) else a for a in args
            ]
            got1 = compiled(*got_args1)
            got2 = compiled(*got_args2)
            torch.testing.assert_close(got1, ref1, rtol=0, atol=0)
            torch.testing.assert_close(got2, ref2, rtol=0, atol=0)
            if check_out_idx is not None:
                torch.testing.assert_close(
                    got_args1[check_out_idx],
                    ref_args1[check_out_idx],
                    rtol=0,
                    atol=0,
                )
                assert torch._C._is_alias_of(got1, got_args1[check_out_idx])
            assert torch.equal(torch.get_rng_state(), end_state)
        assert compiler.imported_graphs

    for dtype in (torch.float32, torch.float64):
        alpha_g = torch.tensor(
            [[0.25, 0.8, 1.5], [2.5, 5.0, 12.0]], dtype=dtype
        )
        _verify_rng_stream(lambda a: _ATEN._standard_gamma.default(a), alpha_g)
        _verify_rng_stream(
            lambda a, o: _ATEN._standard_gamma.out(a, out=o),
            alpha_g,
            torch.empty_like(alpha_g),
            check_out_idx=1,
        )

        alpha_d = torch.tensor([[0.4, 1.5, 3.2], [2.0, 2.0, 0.7]], dtype=dtype)
        _verify_rng_stream(
            lambda a: _ATEN._sample_dirichlet.default(a), alpha_d
        )
        _verify_rng_stream(
            lambda a, o: _ATEN._sample_dirichlet.out(a, out=o),
            alpha_d,
            torch.empty_like(alpha_d),
            check_out_idx=1,
        )

        cnt = torch.tensor([[5.0, 20.0, 50.0]], dtype=dtype)
        prb = torch.tensor([[0.1, 0.5, 0.85], [0.25, 0.75, 0.4]], dtype=dtype)
        _verify_rng_stream(lambda c, p: _ATEN.binomial.default(c, p), cnt, prb)
        _verify_rng_stream(
            lambda c, p, o: _ATEN.binomial.out(c, p, out=o),
            cnt,
            prb,
            torch.empty((2, 3), dtype=dtype),
            check_out_idx=2,
        )

        rates = torch.tensor([0.5, 2.5, 10.0, 30.0], dtype=dtype)
        _verify_rng_stream(lambda r: torch.poisson(r), rates)
        _verify_rng_stream(
            lambda r, o: _ATEN.poisson.out(r, out=o),
            rates,
            torch.empty_like(rates),
            check_out_idx=1,
        )

        weights = torch.tensor(
            [[1.0, 3.0, 6.0, 2.0], [5.0, 1.0, 1.0, 3.0]], dtype=dtype
        )
        for repl in (False, True):
            _verify_rng_stream(
                lambda w, rp=repl: torch.multinomial(w, 3, replacement=rp),
                weights,
            )
            _verify_rng_stream(
                lambda w, o, rp=repl: _ATEN.multinomial.out(w, 3, rp, out=o),
                weights,
                torch.empty((2, 3), dtype=torch.int64),
                check_out_idx=1,
            )

        probs = torch.tensor([[0.1, 0.5, 0.9], [0.25, 0.75, 0.0]], dtype=dtype)
        _verify_rng_stream(lambda p: torch.bernoulli(p), probs)
        _verify_rng_stream(lambda p: _ATEN.bernoulli.p(p, 0.35), probs)
        _verify_rng_stream(
            lambda x, p: _ATEN.bernoulli.Tensor(x, p),
            torch.empty_like(probs),
            probs,
        )
        _verify_rng_stream(
            lambda p, o: _ATEN.bernoulli.out(p, out=o),
            probs,
            torch.empty_like(probs),
            check_out_idx=1,
        )

    print("PASS philox_and_rng")


if __name__ == "__main__":
    require_cpu_kernels(
        "_philox_key_fold_in.default",
        "_philox_key_split.default",
        "_philox_normal_.default",
        "_philox_randint_.default",
        "_philox_uniform_.default",
        "_philox_uniform_.Tensor",
        "_sample_dirichlet.default",
        "_standard_gamma.default",
        "binomial.default",
        "multinomial.default",
        "poisson.default",
        feature="keyed Philox and non-uniform CPU sampling",
    )
    run_philox_and_rng()
    print("PASS: test_philox_and_cpu_random")
