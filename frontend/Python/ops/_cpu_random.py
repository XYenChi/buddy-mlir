# ===- _cpu_random.py ---------------------------------------------------------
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
# ===----------------------------------------------------------------------===
#
# CPU generator entropy for JIT-compiled floating-point and discrete
# distributions.
#
# ===----------------------------------------------------------------------===

import ctypes
import math
import threading

import numpy as np
import torch
from buddy_mlir import ir
from buddy_mlir.dialects import arith, bufferization, memref, tensor

from ._lapack import _call_kernel
from .utils import _index, _loops

_errors = threading.local()
_BINOMIAL_SPECS: list[
    tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
] = []
_BERNOULLI_TENSOR_SPECS: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
_BERNOULLI_FLOAT_SPECS: list[tuple[tuple[int, ...], float]] = []

_BERNOULLI_DTYPES = {
    "f16": (0, ctypes.c_uint16, torch.float16),
    "bf16": (1, ctypes.c_uint16, torch.bfloat16),
    "f32": (2, ctypes.c_float, torch.float32),
    "f64": (3, ctypes.c_double, torch.float64),
    "i8": (4, ctypes.c_int8, torch.int8),
    "ui8": (5, ctypes.c_uint8, torch.uint8),
    "i16": (6, ctypes.c_int16, torch.int16),
    "i32": (7, ctypes.c_int32, torch.int32),
    "i64": (8, ctypes.c_int64, torch.int64),
    "i1": (9, ctypes.c_bool, torch.bool),
}
_BERNOULLI_CODE_TO_INFO = {
    code: (ctype, tdtype) for code, ctype, tdtype in _BERNOULLI_DTYPES.values()
}


def _c_tensor_from_addr(address, shape, dtype_code):
    ctype, tdtype = _BERNOULLI_CODE_TO_INFO[int(dtype_code)]
    size = math.prod(shape)
    raw = np.ctypeslib.as_array((ctype * size).from_address(address))
    t = torch.from_numpy(raw)
    if t.dtype != tdtype:
        t = t.view(tdtype)
    return t.reshape(shape)


def _c_float_array(address, size, is_f64):
    ctype = ctypes.c_double if is_f64 else ctypes.c_float
    return np.ctypeslib.as_array((ctype * size).from_address(address))


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
def _fill_bits(address, size, bits):
    """Acquire random integers from the same locked CPU generator as eager."""
    if not size:
        return
    try:
        array = (ctypes.c_int64 * size).from_address(address)
        torch.from_numpy(np.ctypeslib.as_array(array)).random_(0, 1 << bits)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
def _permutation_words(address, count, wide):
    if not count:
        return
    try:
        output = np.ctypeslib.as_array(
            (ctypes.c_int64 * count).from_address(address)
        )
        if wide:
            torch.from_numpy(output).random_(-(1 << 63), None)
            return
        pairs = count // 2
        packed = (
            torch.empty(pairs, dtype=torch.int64)
            .random_(-(1 << 63), None)
            .numpy()
        )
        output[: 2 * pairs : 2] = (packed >> 32) & 0xFFFFFFFF
        output[1 : 2 * pairs : 2] = packed & 0xFFFFFFFF
        if count % 2:
            # The final swap has exactly two possible positions.
            torch.from_numpy(output[-1:]).random_(0, 2)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
def _normal_cb(address, size, is_f64):
    """Sample standard normals from the same locked CPU generator as eager."""
    if not size:
        return
    try:
        torch.from_numpy(_c_float_array(address, size, is_f64)).normal_(
            0.0, 1.0
        )
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
)
def _standard_gamma_cb(in_addr, out_addr, size, is_f64):
    if not size:
        return
    try:
        src = torch.from_numpy(_c_float_array(in_addr, size, is_f64))
        dst = torch.from_numpy(_c_float_array(out_addr, size, is_f64))
        torch.ops.aten._standard_gamma.out(src, out=dst)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
)
def _sample_dirichlet_cb(in_addr, out_addr, outer, k, is_f64):
    size = outer * k
    if not size:
        return
    try:
        src = torch.from_numpy(_c_float_array(in_addr, size, is_f64)).reshape(
            outer, k
        )
        dst = torch.from_numpy(_c_float_array(out_addr, size, is_f64)).reshape(
            outer, k
        )
        torch.ops.aten._sample_dirichlet.out(src, out=dst)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
)
def _binomial_cb(count_addr, prob_addr, out_addr, spec_id_1b, is_f64):
    if not spec_id_1b:
        return
    try:
        c_shape, p_shape, o_shape = _BINOMIAL_SPECS[int(spec_id_1b) - 1]
        o_size = math.prod(o_shape)
        if not o_size:
            return
        c_size = math.prod(c_shape)
        p_size = math.prod(p_shape)
        cnt = torch.from_numpy(
            _c_float_array(count_addr, c_size, is_f64)
        ).reshape(c_shape)
        prb = torch.from_numpy(
            _c_float_array(prob_addr, p_size, is_f64)
        ).reshape(p_shape)
        dst = torch.from_numpy(
            _c_float_array(out_addr, o_size, is_f64)
        ).reshape(o_shape)
        torch.ops.aten.binomial.out(cnt, prb, out=dst)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
)
def _poisson_cb(in_addr, out_addr, size, is_f64):
    if not size:
        return
    try:
        src = torch.from_numpy(_c_float_array(in_addr, size, is_f64))
        dst = torch.from_numpy(_c_float_array(out_addr, size, is_f64))
        torch.ops.aten.poisson.out(src, out=dst)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
)
def _multinomial_cb(
    in_addr, out_addr, outer, categories, num_samples, replacement, is_f64
):
    if not (outer and num_samples):
        return
    try:
        src = torch.from_numpy(
            _c_float_array(in_addr, outer * categories, is_f64)
        ).reshape(outer, categories)
        dst = torch.from_numpy(
            np.ctypeslib.as_array(
                (ctypes.c_int64 * (outer * num_samples)).from_address(out_addr)
            )
        ).reshape(outer, num_samples)
        if outer == 1:
            torch.ops.aten.multinomial.out(
                src.squeeze(0),
                int(num_samples),
                bool(replacement),
                out=dst.squeeze(0),
            )
        else:
            torch.ops.aten.multinomial.out(
                src, int(num_samples), bool(replacement), out=dst
            )
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
)
def _bernoulli_tensor_cb(prob_addr, out_addr, spec_id_1b, p_code, out_code):
    if not spec_id_1b:
        return
    try:
        p_shape, out_shape = _BERNOULLI_TENSOR_SPECS[int(spec_id_1b) - 1]
        if not math.prod(out_shape):
            return
        prb = _c_tensor_from_addr(prob_addr, p_shape, p_code)
        dst = _c_tensor_from_addr(out_addr, out_shape, out_code)
        torch.ops.aten.bernoulli_.Tensor(dst, prb)
    except Exception as error:
        _errors.value = error


@ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
)
def _bernoulli_float_cb(out_addr, spec_id_1b, out_code):
    if not spec_id_1b:
        return
    try:
        out_shape, p_val = _BERNOULLI_FLOAT_SPECS[int(spec_id_1b) - 1]
        if not math.prod(out_shape):
            return
        dst = _c_tensor_from_addr(out_addr, out_shape, out_code)
        torch.ops.aten.bernoulli_.float(dst, p_val)
    except Exception as error:
        _errors.value = error


def register(engine):
    engine.register_runtime("buddy_cpu_uniform_bits", _fill_bits)
    engine.register_runtime("buddy_cpu_normal_f32", _normal_cb)
    engine.register_runtime("buddy_cpu_normal_f64", _normal_cb)
    engine.register_runtime("buddy_cpu_permutation_words", _permutation_words)
    engine.register_runtime("buddy_cpu_standard_gamma", _standard_gamma_cb)
    engine.register_runtime("buddy_cpu_sample_dirichlet", _sample_dirichlet_cb)
    engine.register_runtime("buddy_cpu_binomial", _binomial_cb)
    engine.register_runtime("buddy_cpu_poisson", _poisson_cb)
    engine.register_runtime("buddy_cpu_multinomial", _multinomial_cb)
    engine.register_runtime("buddy_cpu_bernoulli_tensor", _bernoulli_tensor_cb)
    engine.register_runtime("buddy_cpu_bernoulli_float", _bernoulli_float_cb)


def check_errors():
    error = getattr(_errors, "value", None)
    if error is not None:
        del _errors.value
        raise RuntimeError(str(error)) from error


def uniform(shape, dtype):
    bits = 24 if str(dtype) == "f32" else 53
    count = math.prod(shape)
    ty = ir.IntegerType.get_signless(64)
    raw = memref.AllocOp(ir.MemRefType.get([count], ty), [], []).result
    address = memref.ExtractAlignedPointerAsIndexOp(raw).result
    _call_kernel(
        "buddy_cpu_uniform_bits", [address, _index(count), _index(bits)]
    )
    output = tensor.EmptyOp(shape, dtype).result
    scale = arith.ConstantOp(dtype, 2.0**-bits).result
    first, step = _index(0), _index(1)

    def convert(indices, state):
        offset = first
        for dim, pos in zip(shape, indices):
            offset = arith.AddIOp(
                arith.MulIOp(offset, _index(dim)).result, pos
            ).result
        word = memref.LoadOp(raw, [offset]).result
        number = arith.UIToFPOp(dtype, word).result
        value = arith.MulFOp(number, scale).result
        return [tensor.InsertOp(value, state[0], list(indices)).result]

    return _loops(
        [(first, _index(dim), step) for dim in shape], [output], convert
    )[0]


def permutation(n, dtype):
    # PyTorch uses inside-out Fisher-Yates for very large permutations.
    wide = n >= (2**32 - 1) // 20
    count = n if wide else max(0, n - 1)
    ty = ir.IntegerType.get_signless(64)
    raw = memref.AllocOp(ir.MemRefType.get([count], ty), [], []).result
    address = memref.ExtractAlignedPointerAsIndexOp(raw).result
    _call_kernel(
        "buddy_cpu_permutation_words",
        [address, _index(count), _index(int(wide))],
    )
    output = tensor.EmptyOp([n], dtype).result
    first, step = _index(0), _index(1)

    def initialize(indices, state):
        (i,) = indices
        if isinstance(dtype, ir.IntegerType):
            value = arith.IndexCastOp(dtype, i).result
        else:
            value = arith.UIToFPOp(
                dtype, arith.IndexCastOp(ty, i).result
            ).result
        return [tensor.InsertOp(value, state[0], [i]).result]

    (output,) = _loops([(first, _index(n), step)], [output], initialize)

    def swap(indices, state):
        (i,) = indices
        word = memref.LoadOp(raw, [i]).result
        choices = arith.AddIOp(i, step) if wide else arith.SubIOp(_index(n), i)
        offset = arith.RemUIOp(
            word, arith.IndexCastOp(ty, choices.result).result
        ).result
        j = arith.IndexCastOp(ir.IndexType.get(), offset).result
        if not wide:
            j = arith.AddIOp(i, j).result
        a = tensor.ExtractOp(state[0], [i]).result
        b = tensor.ExtractOp(state[0], [j]).result
        updated = tensor.InsertOp(b, state[0], [i]).result
        return [tensor.InsertOp(a, updated, [j]).result]

    return _loops([(first, _index(count), step)], [output], swap)[0]


def normal(shape, dtype):
    output = memref.AllocOp(ir.MemRefType.get(shape, dtype), [], []).result
    address = memref.ExtractAlignedPointerAsIndexOp(output).result
    _call_kernel(
        "buddy_cpu_normal_" + str(dtype),
        [address, _index(math.prod(shape)), _index(int(str(dtype) == "f64"))],
        keep_alive=[output],
    )
    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(shape, dtype), output, restrict=True
    )


def standard_gamma(input_tensor):
    t_type = ir.RankedTensorType(input_tensor.type)
    shape = list(t_type.shape)
    dtype = t_type.element_type
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError("_standard_gamma requires float32 or float64")
    mem_type = ir.MemRefType.get(shape, dtype)
    src = bufferization.ToBufferOp(mem_type, input_tensor).result
    out = memref.AllocOp(mem_type, [], []).result
    _call_kernel(
        "buddy_cpu_standard_gamma",
        [
            memref.ExtractAlignedPointerAsIndexOp(src).result,
            memref.ExtractAlignedPointerAsIndexOp(out).result,
            _index(math.prod(shape)),
            _index(int(str(dtype) == "f64")),
        ],
        keep_alive=[src, out],
    )
    return bufferization.ToTensorOp(t_type, out, restrict=True)


def sample_dirichlet(input_tensor):
    t_type = ir.RankedTensorType(input_tensor.type)
    shape = list(t_type.shape)
    dtype = t_type.element_type
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError(
            "_sample_dirichlet requires float32 or float64"
        )
    if len(shape) < 1:
        raise ValueError("_sample_dirichlet requires at least 1 dimension")
    mem_type = ir.MemRefType.get(shape, dtype)
    src = bufferization.ToBufferOp(mem_type, input_tensor).result
    out = memref.AllocOp(mem_type, [], []).result
    outer = math.prod(shape[:-1])
    k = shape[-1]
    _call_kernel(
        "buddy_cpu_sample_dirichlet",
        [
            memref.ExtractAlignedPointerAsIndexOp(src).result,
            memref.ExtractAlignedPointerAsIndexOp(out).result,
            _index(outer),
            _index(k),
            _index(int(str(dtype) == "f64")),
        ],
        keep_alive=[src, out],
    )
    return bufferization.ToTensorOp(t_type, out, restrict=True)


def binomial(count_tensor, prob_tensor, out_shape):
    c_type = ir.RankedTensorType(count_tensor.type)
    p_type = ir.RankedTensorType(prob_tensor.type)
    dtype = c_type.element_type
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError("binomial requires float32 or float64")
    c_shape = [int(d) for d in c_type.shape]
    p_shape = [int(d) for d in p_type.shape]
    shape = [int(d) for d in out_shape]
    cnt_buf = bufferization.ToBufferOp(
        ir.MemRefType.get(c_shape, dtype), count_tensor
    ).result
    prb_buf = bufferization.ToBufferOp(
        ir.MemRefType.get(p_shape, dtype), prob_tensor
    ).result
    out_mem_type = ir.MemRefType.get(shape, dtype)
    out_buf = memref.AllocOp(out_mem_type, [], []).result
    _BINOMIAL_SPECS.append((tuple(c_shape), tuple(p_shape), tuple(shape)))
    spec_id_1b = len(_BINOMIAL_SPECS)
    _call_kernel(
        "buddy_cpu_binomial",
        [
            memref.ExtractAlignedPointerAsIndexOp(cnt_buf).result,
            memref.ExtractAlignedPointerAsIndexOp(prb_buf).result,
            memref.ExtractAlignedPointerAsIndexOp(out_buf).result,
            _index(spec_id_1b),
            _index(int(str(dtype) == "f64")),
        ],
        keep_alive=[cnt_buf, prb_buf, out_buf],
    )
    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(shape, dtype), out_buf, restrict=True
    )


def poisson(input_tensor):
    t_type = ir.RankedTensorType(input_tensor.type)
    shape = list(t_type.shape)
    dtype = t_type.element_type
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError("poisson requires float32 or float64")
    mem_type = ir.MemRefType.get(shape, dtype)
    src = bufferization.ToBufferOp(mem_type, input_tensor).result
    out = memref.AllocOp(mem_type, [], []).result
    _call_kernel(
        "buddy_cpu_poisson",
        [
            memref.ExtractAlignedPointerAsIndexOp(src).result,
            memref.ExtractAlignedPointerAsIndexOp(out).result,
            _index(math.prod(shape)),
            _index(int(str(dtype) == "f64")),
        ],
        keep_alive=[src, out],
    )
    return bufferization.ToTensorOp(t_type, out, restrict=True)


def multinomial(input_tensor, num_samples: int, replacement: bool):
    t_type = ir.RankedTensorType(input_tensor.type)
    shape = list(t_type.shape)
    dtype = t_type.element_type
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError("multinomial requires float32 or float64")
    if len(shape) not in (1, 2):
        raise ValueError("multinomial requires 1D or 2D weights")
    outer = 1 if len(shape) == 1 else shape[0]
    categories = shape[-1]
    out_shape = (
        [int(num_samples)] if len(shape) == 1 else [shape[0], int(num_samples)]
    )
    i64 = ir.IntegerType.get_signless(64)
    src = bufferization.ToBufferOp(
        ir.MemRefType.get(shape, dtype), input_tensor
    ).result
    out = memref.AllocOp(ir.MemRefType.get(out_shape, i64), [], []).result
    _call_kernel(
        "buddy_cpu_multinomial",
        [
            memref.ExtractAlignedPointerAsIndexOp(src).result,
            memref.ExtractAlignedPointerAsIndexOp(out).result,
            _index(outer),
            _index(categories),
            _index(int(num_samples)),
            _index(int(bool(replacement))),
            _index(int(str(dtype) == "f64")),
        ],
        keep_alive=[src, out],
    )
    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(out_shape, i64), out, restrict=True
    )


def bernoulli_tensor(prob_tensor, out_shape: list[int], out_dtype):
    p_type = ir.RankedTensorType(prob_tensor.type)
    p_shape = [int(d) for d in p_type.shape]
    p_elem = p_type.element_type
    shape = [int(d) for d in out_shape]
    if (
        str(p_elem) not in _BERNOULLI_DTYPES
        or str(out_dtype) not in _BERNOULLI_DTYPES
    ):
        raise NotImplementedError(
            f"Unsupported bernoulli dtypes: {p_elem} -> {out_dtype}"
        )
    p_code = _BERNOULLI_DTYPES[str(p_elem)][0]
    out_code = _BERNOULLI_DTYPES[str(out_dtype)][0]
    prb_buf = bufferization.ToBufferOp(
        ir.MemRefType.get(p_shape, p_elem), prob_tensor
    ).result
    out_buf = memref.AllocOp(ir.MemRefType.get(shape, out_dtype), [], []).result
    _BERNOULLI_TENSOR_SPECS.append((tuple(p_shape), tuple(shape)))
    spec_id_1b = len(_BERNOULLI_TENSOR_SPECS)
    _call_kernel(
        "buddy_cpu_bernoulli_tensor",
        [
            memref.ExtractAlignedPointerAsIndexOp(prb_buf).result,
            memref.ExtractAlignedPointerAsIndexOp(out_buf).result,
            _index(spec_id_1b),
            _index(p_code),
            _index(out_code),
        ],
        keep_alive=[prb_buf, out_buf],
    )
    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(shape, out_dtype), out_buf, restrict=True
    )


def bernoulli_float(p_scalar: float, out_shape: list[int], out_dtype):
    shape = [int(d) for d in out_shape]
    if str(out_dtype) not in _BERNOULLI_DTYPES:
        raise NotImplementedError(f"Unsupported bernoulli dtype: {out_dtype}")
    out_code = _BERNOULLI_DTYPES[str(out_dtype)][0]
    out_buf = memref.AllocOp(ir.MemRefType.get(shape, out_dtype), [], []).result
    _BERNOULLI_FLOAT_SPECS.append((tuple(shape), float(p_scalar)))
    spec_id_1b = len(_BERNOULLI_FLOAT_SPECS)
    _call_kernel(
        "buddy_cpu_bernoulli_float",
        [
            memref.ExtractAlignedPointerAsIndexOp(out_buf).result,
            _index(spec_id_1b),
            _index(out_code),
        ],
        keep_alive=[out_buf],
    )
    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(shape, out_dtype), out_buf, restrict=True
    )
