"""Data-dependent and counter-dependent accesses, one new concept per test: scalars loaded from arrays, rows selected
by such scalars (gathers), loops whose body uses its counter, and loops whose trip count is data. Together they make
the work-list loop of a decode mixture-of-experts layer: acc = sum over i < n of w[i] * table[idx[i]]; with matrices
selected instead of rows, its experts: acc = sum over i < n of w[i] * (x @ W[idx[i]]).

The SDFG expresses an indirect access as a scalar container loaded from an array element in a block (`_idx_0 = idx[i]`)
that a memlet subset then uses as a symbol (`table[256*_idx_0 + j]`), or that a tasklet reads as a value (`w[i]`).

Operands of the gathers are small integers, so every result is exact in float18 and any misplaced, lost or repeated row
shows; the matmuls are checked within the MVM's tolerance, as in test_matmul.py."""

import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch
from axelera_testing import FLOAT18_EPS, MATMUL_ROUNDINGS, axelera, mvm_matmuls

ROWS, WIDTH, K = 8, 256, 4
OZAKI_MATMULS = 3


def _table(seed=0):
    return np.random.default_rng(seed).integers(-8, 8, (ROWS, WIDTH)).astype(np.float32)


def _assert_same(fn, args):
    compiled_args = [arg.copy() if isinstance(arg, np.ndarray) else arg for arg in args]
    python_args = [arg.copy() if isinstance(arg, np.ndarray) else arg for arg in args]
    axelera(fn)(*compiled_args)
    fn(*python_args)
    for actual, expected in zip(compiled_args, python_args, strict=True):
        if isinstance(actual, np.ndarray):
            np.testing.assert_array_equal(actual, expected)


# 1. A scalar loaded from an array element at a fixed position, read as a value: a uniform operand.
def _scalar_value(a, s, out):
    out[:] = a + s[2]


# 1b. A scalar whose position data selects: a load selected by a load.
def _selected_scalar(a, s, idx, out):
    out[:] = a + s[idx[0]]


# 2. A row selected by a scalar loaded from data: one indirect row copy.
def _gather_row(table, idx, out):
    out[:] = table[idx[0], :]


# 3. A loop whose body uses its counter in affine addresses only: no data dependence.
def _counted_rows(a, out):
    for i in range(K):
        out[i, :] = a[i, :] * 2.0


# 4. Rows selected by data at the counter's position: a gather.
def _gather_rows(table, idx, out):
    for i in range(K):
        out[i, :] = table[idx[i], :]


# 5. The work-list body with a fixed trip count: a weighted gather-sum.
def _weighted_gather(table, idx, w, acc):
    for i in range(K):
        acc[:] = acc + w[i] * table[idx[i], :]


# 6. A body using its counter with a trip count from an argument: no unrolling possible.
def _runtime_counted_sum(a, n, acc):
    for i in range(n):
        acc[:] = acc + a[i, :]


# 7. A trip count read from data, as a router produces it on the device.
def _data_counted_sum(a, n, acc):
    for i in range(n[0]):
        acc[:] = acc + a[i, :]


# 8. Decode MoE's work-list loop without the matmuls.
def _work_list(table, idx, w, n, acc):
    for i in range(n[0]):
        acc[:] = acc + w[i] * table[idx[i], :]


_IDX = np.array([3, 1, 6, 1], np.int64)
_W = np.array([2.0, -1.0, 3.0, 1.0], np.float32)


# A row the data selects, updated in place: the table is a state argument the device keeps, updates on the RISC-V, and
# returns the stored row of.
def _scale_selected_row(table, idx):
    table[idx[0], :] = table[idx[0], :] * 2.0


_CASES = [
    pytest.param(
        _scalar_value,
        lambda: [
            _table()[0],
            np.array([1.0, 2.0, 3.0], np.float32),
            np.zeros(WIDTH, np.float32),
        ],
        id="scalar_value",
    ),
    pytest.param(
        _selected_scalar,
        lambda: [
            _table()[0],
            np.array([1.0, 2.0, 3.0], np.float32),
            np.array([2], np.int64),
            np.zeros(WIDTH, np.float32),
        ],
        id="selected_scalar",
    ),
    pytest.param(
        _gather_row,
        lambda: [_table(), _IDX, np.zeros(WIDTH, np.float32)],
        id="gather_row",
    ),
    pytest.param(
        _counted_rows,
        lambda: [_table(), np.zeros((K, WIDTH), np.float32)],
        id="counted_rows",
    ),
    pytest.param(
        _gather_rows,
        lambda: [_table(), _IDX, np.zeros((K, WIDTH), np.float32)],
        id="gather_rows",
    ),
    pytest.param(
        _weighted_gather,
        lambda: [_table(), _IDX, _W, np.ones(WIDTH, np.float32)],
        id="weighted_gather",
    ),
    pytest.param(
        _runtime_counted_sum,
        lambda: [_table(), 5, np.zeros(WIDTH, np.float32)],
        id="runtime_counted_sum",
    ),
    pytest.param(
        _data_counted_sum,
        lambda: [_table(), np.array([5], np.int64), np.zeros(WIDTH, np.float32)],
        id="data_counted_sum",
    ),
    pytest.param(
        _scale_selected_row,
        lambda: [_table(), np.array([2], np.int64)],
        id="selected_row_updated_in_place",
    ),
    pytest.param(
        _work_list,
        lambda: [
            _table(),
            _IDX,
            _W,
            np.array([3], np.int64),
            np.ones(WIDTH, np.float32),
        ],
        id="work_list",
    ),
]


@pytest.mark.parametrize(("fn", "args"), _CASES)
def test_indirect_accesses_compute_what_python_does(fn, args):
    _assert_same(fn, args())


# What lies outside the space is rejected when compiling, or fails when run, rather than computing something else.


# Each lane selects its own row: the selector varies inside the nest.
def _per_lane_gather(table, idx, out):
    for j in range(WIDTH):
        out[j] = table[idx[j], j]


@pytest.mark.parametrize(
    ("fn", "args", "obstacle"),
    [
        pytest.param(
            _per_lane_gather,
            lambda: [_table(), np.zeros(WIDTH, np.int64), np.zeros(WIDTH, np.float32)],
            "an element that data selects",
            id="selector_varies_in_nest",
        ),
    ],
)
def test_selections_the_risc_v_cannot_read_are_rejected(fn, args, obstacle):
    with pytest.raises(RuntimeError, match=obstacle):
        axelera(fn).compile(*args())


# The RISC-V checks what data selects, does something safe instead, and reports it; the host then raises before any
# result reaches the arguments. Index arrays are checked on the host, as the device reads them as floats.
@pytest.mark.parametrize(
    ("fn", "args", "error", "reason"),
    [
        pytest.param(
            _gather_row,
            lambda: [_table(), np.array([ROWS], np.int64), np.zeros(WIDTH, np.float32)],
            IndexError,
            "copied from outside its array",
            id="row_past_the_end",
        ),
        pytest.param(
            _gather_row,
            lambda: [_table(), np.array([-1], np.int64), np.zeros(WIDTH, np.float32)],
            IndexError,
            "copied from outside its array",
            id="negative_row",
        ),
        pytest.param(
            _selected_scalar,
            lambda: [
                _table()[0],
                np.array([1.0, 2.0, 3.0], np.float32),
                np.array([3], np.int64),
                np.zeros(WIDTH, np.float32),
            ],
            IndexError,
            "loaded from outside its array",
            id="scalar_past_the_end",
        ),
        pytest.param(
            _data_counted_sum,
            lambda: [_table(), np.array([0], np.int64), np.zeros(WIDTH, np.float32)],
            IndexError,
            "would not iterate",
            id="no_iterations",
        ),
        pytest.param(
            _gather_row,
            lambda: [
                _table(),
                np.array([2**25], np.int64),
                np.zeros(WIDTH, np.float32),
            ],
            ValueError,
            "beyond 2\\*\\*24",
            id="inexact_index",
        ),
    ],
)
def test_selections_outside_the_data_fail_when_run(fn, args, error, reason):
    arguments = args()
    before = [argument.copy() for argument in arguments]
    with pytest.raises(error, match=reason):
        axelera(fn)(*arguments)
    for argument, original in zip(arguments, before, strict=True):
        np.testing.assert_array_equal(argument, original)


# 10. A matmul whose weights data selects: one expert of a mixture-of-experts layer. The expert's block is staged
# once, by the RISC-V's DMA, for all its readers (the Ozaki weight scales and slices), then multiplied on the MVM as
# any float matmul is, within its tolerance.
def _selected_matmul(x, w, idx, out):
    out[:] = x @ w[idx[0]]


def test_a_selected_expert_is_staged_once_and_multiplied_on_the_mvm():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (8, 64)).astype(np.float32)
    w = rng.uniform(-1, 1, (4, 64, 64)).astype(np.float32)
    program = axelera(_selected_matmul)
    for expert in (3, 0):
        out = np.zeros((8, 64), np.float32)
        program(x, w, np.array([expert], np.int64), out)
        expected = x.astype(np.float64) @ w[expert].astype(np.float64)
        assert np.max(
            np.abs(out - expected)
        ) <= MATMUL_ROUNDINGS * FLOAT18_EPS * np.max(np.abs(expected))
    sdfg = json.loads(program.last_sdfg.to_json())
    assert [
        name
        for name in sdfg["containers"]
        if name.startswith("__daisy_local_storage_w")
    ] == ["__daisy_local_storage_w0"]
    assert mvm_matmuls(program.last_sdfg.to_json()) == OZAKI_MATMULS


def test_a_selected_expert_outside_the_weights_fails_when_run():
    arguments = [
        np.ones((8, 64), np.float32),
        np.ones((4, 64, 64), np.float32),
        np.array([4], np.int64),
    ]
    out = np.zeros((8, 64), np.float32)
    with pytest.raises(IndexError, match="copied from outside its array"):
        axelera(_selected_matmul)(*arguments, out)
    np.testing.assert_array_equal(out, 0)


# 11. The work list of a decode mixture-of-experts layer with its experts' matmuls: rung 10 in rung 8's loop, which
# the AI cores replay as often as data says. Each trip stages its expert once and runs the MVM on it.
def _expert_work_list(x, w, idx, weight, n, acc):
    for i in range(n[0]):
        acc[:] = acc + weight[i] * (x @ w[idx[i]])


def test_the_experts_of_a_work_list_are_multiplied_on_the_mvm():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (8, 64)).astype(np.float32)
    w = rng.uniform(-1, 1, (4, 64, 64)).astype(np.float32)
    idx = np.array([3, 1, 0, 1], np.int64)
    weight = np.array([0.5, -1.0, 0.25, 2.0], np.float32)
    program = axelera(_expert_work_list)
    for n in (1, 4):
        acc = rng.uniform(-1, 1, (8, 64)).astype(np.float32)
        expected = acc.astype(np.float64)
        # Each trip adds its matmul's error, scaled by its weight, and rounds a product and a sum in float18.
        allowed = 0.0
        for i in range(n):
            product = weight[i] * (x.astype(np.float64) @ w[idx[i]].astype(np.float64))
            allowed += MATMUL_ROUNDINGS * FLOAT18_EPS * np.max(np.abs(product))
            expected = expected + product
            allowed += (
                2 * FLOAT18_EPS * (np.max(np.abs(expected)) + np.max(np.abs(product)))
            )
        program(x, w, idx, weight, np.array([n], np.int64), acc)
        assert np.max(np.abs(acc - expected)) <= allowed
    sdfg = json.loads(program.last_sdfg.to_json())
    assert [
        name
        for name in sdfg["containers"]
        if name.startswith("__daisy_local_storage_w")
    ] == ["__daisy_local_storage_w0"]
    assert mvm_matmuls(program.last_sdfg.to_json()) == OZAKI_MATMULS


# 12. A SwiGLU expert in the work list: three matrices selected by one index, SiLU between the matmuls, and a matmul
# over the expert's width (K = 128). The body spans more than one chunk of the AI core's task stream, which the
# replay must not split inside a datapath.
def _swiglu_work_list(x, w_gate, w_up, w_down, idx, weight, n, acc):
    for i in range(n[0]):
        gate = x @ w_gate[idx[i]]
        h = gate / (1.0 + np.exp(-gate)) * (x @ w_up[idx[i]])
        acc[:] = acc + weight[i] * (h @ w_down[idx[i]])


def test_swiglu_experts_of_a_work_list_run_on_the_mvm():
    rng = np.random.default_rng(0)
    experts, width = 4, 128
    x = rng.uniform(-1, 1, (8, 64)).astype(np.float32)
    w_gate, w_up = (
        rng.uniform(-0.25, 0.25, (experts, 64, width)).astype(np.float32)
        for _ in range(2)
    )
    w_down = rng.uniform(-0.25, 0.25, (experts, width, 64)).astype(np.float32)
    idx = np.array([3, 1, 0, 1], np.int64)
    weight = np.array([0.5, -1.0, 0.25, 2.0], np.float32)
    program = axelera(_swiglu_work_list)
    u, x64 = FLOAT18_EPS, x.astype(np.float64)
    for n in (1, 4):
        acc = rng.uniform(-1, 1, (8, 64)).astype(np.float32)
        expected = acc.astype(np.float64)
        # Bounds per stage: the matmuls' tolerance, SiLU's lookup tables (a few roundings, amplified by silu' <= 1.1),
        # the product's rounding, h's error through w_down's largest column sum, and the weighted accumulation.
        allowed = 0.0
        for i in range(n):
            gate, up = x64 @ w_gate[idx[i]], x64 @ w_up[idx[i]]
            silu = gate / (1 + np.exp(-gate))
            h = silu * up
            product = weight[i] * (h @ w_down[idx[i]])
            gate_error = MATMUL_ROUNDINGS * u * np.max(np.abs(gate))
            up_error = MATMUL_ROUNDINGS * u * np.max(np.abs(up))
            silu_error = 1.1 * gate_error + 5 * u * np.max(np.abs(silu))
            h_error = (
                np.max(np.abs(silu)) * up_error
                + np.max(np.abs(up)) * silu_error
                + u * np.max(np.abs(h))
            )
            down_error = h_error * np.max(np.sum(np.abs(w_down[idx[i]]), axis=0))
            down_error += MATMUL_ROUNDINGS * u * np.max(np.abs(h @ w_down[idx[i]]))
            expected = expected + product
            allowed += abs(weight[i]) * down_error + 2 * u * (
                np.max(np.abs(expected)) + np.max(np.abs(product))
            )
        program(x, w_gate, w_up, w_down, idx, weight, np.array([n], np.int64), acc)
        assert np.max(np.abs(acc - expected)) <= allowed


# Selections the RISC-V computes: argmax and argsort, which the vector unit cannot (it neither compares nor selects).
# Indices are int32 on the device; argmax takes the first maximum or the first NaN, argsort is stable with NaNs last.
def _argmax_rows(x, out):
    out[:] = np.argmax(x, axis=1)


def _argmax_columns(x, out):
    out[:] = np.argmax(x, axis=0)


def _argsort_rows(x, out):
    out[:, :] = np.argsort(x, axis=1)


def _argsort(x, out):
    out[:] = np.argsort(x)


def _ties_and_nans():
    x = np.random.default_rng(0).standard_normal((4, 64)).astype(np.float32)
    x[1, 5] = x[1, 9] = 9.0
    x[2, 3] = x[2, 40] = np.nan
    return x


@pytest.mark.parametrize(
    ("fn", "x", "out_shape", "reference"),
    [
        pytest.param(
            _argmax_rows,
            _ties_and_nans,
            (4,),
            lambda x: np.argmax(x, axis=1),
            id="argmax_rows",
        ),
        pytest.param(
            _argmax_columns,
            _ties_and_nans,
            (64,),
            lambda x: np.argmax(x, axis=0),
            id="argmax_columns",
        ),
        pytest.param(
            _argsort_rows,
            _ties_and_nans,
            (4, 64),
            lambda x: np.argsort(x, axis=1, kind="stable"),
            id="argsort_rows",
        ),
        pytest.param(
            _argsort,
            lambda: np.random.default_rng(1).integers(-5, 5, 64).astype(np.int32),
            (64,),
            lambda x: np.argsort(x, kind="stable"),
            id="argsort_int32",
        ),
    ],
)
def test_argmax_and_argsort_compute_what_numpy_does(fn, x, out_shape, reference):
    values = x()
    out = np.zeros(out_shape, np.int64)
    axelera(fn)(values, out)
    np.testing.assert_array_equal(out, reference(values))


# 13. Routing: the top two of the router's logits select the experts, weighted by the softmax over those two (Mixtral's
# and Qwen3-MoE's renormalized gates). The RISC-V sorts and loads; the gates are scalars computed from loaded scalars,
# each by a datapath of one PWORD; the selections feed rung 10.
def _routed_experts(x, w, logits, acc):
    top = np.argsort(logits)[-2:]
    z = np.exp(logits[top[0]] - logits[top[1]])
    acc[:] = (
        acc + (1.0 / (1.0 + z)) * (x @ w[top[1]]) + (z / (1.0 + z)) * (x @ w[top[0]])
    )


def test_the_top_two_experts_are_routed_on_the_device():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (8, 64)).astype(np.float32)
    w = rng.uniform(-1, 1, (8, 64, 64)).astype(np.float32)
    logits = rng.standard_normal(8).astype(np.float32)
    acc = rng.uniform(-1, 1, (8, 64)).astype(np.float32)
    top = np.argsort(logits)[-2:]
    gates = np.exp(logits[top].astype(np.float64))
    gates /= gates.sum()
    products = [
        g * (x.astype(np.float64) @ w[e].astype(np.float64)) for g, e in zip(gates, top)
    ]
    expected = acc.astype(np.float64) + products[0] + products[1]
    # The matmuls' tolerance, the gates' (exp2 and the reciprocal: a few roundings each), and the accumulation's.
    allowed = sum(MATMUL_ROUNDINGS * FLOAT18_EPS * np.max(np.abs(p)) for p in products)
    allowed += sum(8 * FLOAT18_EPS * np.max(np.abs(p)) for p in products)
    allowed += 4 * FLOAT18_EPS * np.max(np.abs(expected))
    axelera(_routed_experts)(x, w, logits, acc)
    assert np.max(np.abs(acc - expected)) <= allowed


# 14. A decode mixture-of-experts layer: the router's matmul gives one token's scores, the top TOP of them select the
# experts, weighted by the softmax over those (Qwen3-MoE's renormalized gates), and each expert is rung 12's SwiGLU.
# The loop over the top k experts, of a fixed length, is replayed like rung 11's work list rather than unrolled: its body
# multiplies matrices and uses the counter only to load the selections, so the module does not grow with k. The sum of
# the gates' exponentials loads a score per iteration by an index loaded at its counter, which only the RISC-V can, so
# it unrolls into scalar steps rather than a datapath reduction.
TOP = 2


def _moe_decode(x, w_router, w_gate, w_up, w_down, out):
    logits = x @ w_router
    top = np.argsort(logits[0])[-TOP:]
    m = logits[0, top[TOP - 1]]
    total = 0.0
    for i in range(TOP):
        total = total + np.exp(logits[0, top[i]] - m)
    for i in range(TOP):
        g = np.exp(logits[0, top[i]] - m) / total
        gate = x @ w_gate[top[i]]
        h = gate / (1.0 + np.exp(-gate)) * (x @ w_up[top[i]])
        out[:] = out + g * (h @ w_down[top[i]])


def _moe_reference(x, w_gate, w_up, w_down, experts, gates):
    out = np.zeros((1, x.shape[1]))
    for g, e in zip(gates, experts):
        gate = x @ w_gate[e]
        out = out + g * ((gate / (1 + np.exp(-gate)) * (x @ w_up[e])) @ w_down[e])
    return out


def _softmax(v):
    v = np.exp(v - v.max())
    return v / v.sum()


def test_a_decode_mixture_of_experts_layer_runs_on_the_device():
    rng = np.random.default_rng(0)
    experts, hidden, width = 64, 64, 128
    x = rng.uniform(-1, 1, (1, hidden)).astype(np.float32)
    # The router scores two experts at 3 and 1.5 and the others near 0: gates of about 0.8 and 0.2, and enough weight
    # elsewhere that a softmax over all experts instead of the top two shows.
    scores = rng.uniform(-0.25, 0.25, experts)
    scores[[17, 42]] = 3.0, 1.5
    w_router = (np.outer(x[0], scores) / (x[0] @ x[0])).astype(np.float32)
    w_gate, w_up = (
        rng.uniform(-0.25, 0.25, (experts, hidden, width)).astype(np.float32)
        for _ in range(2)
    )
    w_down = rng.uniform(-0.25, 0.25, (experts, width, hidden)).astype(np.float32)
    u, x64 = FLOAT18_EPS, x.astype(np.float64)
    logits = (x64 @ w_router)[0]
    logit_error = MATMUL_ROUNDINGS * u * np.max(np.abs(logits))
    order = np.argsort(logits)
    top = order[-TOP:]
    gates = _softmax(logits[top])
    expected = _moe_reference(x64, w_gate, w_up, w_down, top, gates)
    # Per expert, rung 12's bound propagated element by element and scaled by its gate, plus the gate's error times
    # the expert's output: the scores' error enters a softmax twice, exp and the reciprocal round a few times.
    allowed = 2 * TOP * u * np.max(np.abs(expected))
    for g, e in zip(gates, top):
        gate, up = x64 @ w_gate[e], x64 @ w_up[e]
        silu = gate / (1 + np.exp(-gate))
        h = silu * up
        y = h @ w_down[e]
        gate_error = MATMUL_ROUNDINGS * u * np.max(np.abs(gate))
        up_error = MATMUL_ROUNDINGS * u * np.max(np.abs(up))
        silu_error = 1.1 * gate_error + 5 * u * np.abs(silu)
        h_error = np.abs(silu) * up_error + np.abs(up) * silu_error + u * np.abs(h)
        y_error = np.max(h_error @ np.abs(w_down[e])) + MATMUL_ROUNDINGS * u * np.max(
            np.abs(y)
        )
        allowed += g * y_error + g * (2 * logit_error + 8 * u) * np.max(np.abs(y))
    # The bound tells routing mistakes apart: other experts, gates swapped or not renormalized, the top one alone.
    mistakes = {
        "third expert": _moe_reference(
            x64, w_gate, w_up, w_down, order[-TOP - 1 : -1], gates
        ),
        "swapped gates": _moe_reference(x64, w_gate, w_up, w_down, top, gates[::-1]),
        "softmax over all": _moe_reference(
            x64, w_gate, w_up, w_down, top, _softmax(logits)[top]
        ),
        "top one alone": _moe_reference(x64, w_gate, w_up, w_down, top[-1:], [1.0]),
    }
    for name, wrong in mistakes.items():
        assert np.max(np.abs(wrong - expected)) > 2 * allowed, name
    out = np.zeros((1, hidden), np.float32)
    program = axelera(_moe_decode)
    program(x, w_router, w_gate, w_up, w_down, out)
    assert np.max(np.abs(out - expected)) <= allowed
    module = Path(
        program.compile(x, w_router, w_gate, w_up, w_down, out).lib_path
    ).read_text()
    assert (
        'A.extern("_docc_loop_c' in module
    ), "the loop over the experts is unrolled, not replayed"


# 15. Rung 14 as PyTorch programs for torch.compile write it: topk of the router's softmax, renormalized, and the selected
# experts' stacked weights gathered by the selected indices and contracted, as gpt-fast's einsums or Hugging Face's
# batched_mm experts (a fused gate_up_proj, bmm and a sum over the k rows). Each contraction with a gathered parameter is
# one rule (docc.axelera.gathered_weights): the stacked parameter is sliced on the host, and a loop over the k rows
# copies the selected matrix's slices, multiplies on the MVM and copies the row out, replayed rather than unrolled.
class _TorchMoE(torch.nn.Module):
    def __init__(self, hidden=64, width=128, experts=64, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.gate = torch.nn.Linear(hidden, experts, bias=False)
        self.w_gate = torch.nn.Parameter(torch.randn(experts, width, hidden) * 0.1)
        self.w_up = torch.nn.Parameter(torch.randn(experts, width, hidden) * 0.1)
        self.w_down = torch.nn.Parameter(torch.randn(experts, hidden, width) * 0.1)

    def forward(self, x):
        probs = torch.nn.functional.softmax(self.gate(x), dim=-1)
        weights, experts = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        w_gate, w_up, w_down = (
            self.w_gate[experts],
            self.w_up[experts],
            self.w_down[experts],
        )
        h = torch.nn.functional.silu(
            torch.einsum("ti,taoi->tao", x, w_gate)
        ) * torch.einsum("ti,taoi->tao", x, w_up)
        y = torch.einsum("tao,taio->tai", h, w_down)
        return torch.einsum("tai,ta->ti", y, weights)


class _BatchedMoE(_TorchMoE):
    """Hugging Face's batched_mm experts (transformers.integrations.moe), with the gate's and up projection's weights
    stacked into one parameter, as Hugging Face stores them."""

    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(
            torch.cat([self.w_gate, self.w_up], dim=1).detach()
        )
        del self.w_gate, self.w_up

    def forward(self, x):
        probs = torch.nn.functional.softmax(self.gate(x), dim=-1)
        weights, experts = torch.topk(probs, self.top_k, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True)).reshape(-1)
        experts = experts.reshape(-1)
        rows = x.repeat_interleave(self.top_k, dim=0)
        projected = torch.bmm(self.gate_up_proj[experts], rows.unsqueeze(-1)).squeeze(
            -1
        )
        gate, up = projected.chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate) * up
        y = torch.bmm(self.w_down[experts], h.unsqueeze(-1)).squeeze(-1)
        return (y * weights.unsqueeze(-1)).view(x.shape[0], self.top_k, -1).sum(dim=1)


@pytest.mark.parametrize(
    "module, contractions",
    [
        (_TorchMoE, 3),
        (_BatchedMoE, 2),
    ],
    ids=["gpt_fast_einsums", "hugging_face_batched_mm"],
)
def test_a_pytorch_decode_mixture_of_experts_block_runs_on_the_device(
    module, contractions, tmp_path, monkeypatch
):
    torch.manual_seed(0)
    model = module().eval()
    x = torch.randn(1, 64)
    with torch.no_grad():
        scores = torch.nn.functional.softmax(model.gate(x), dim=-1)[0].sort().values
        # The device must route like PyTorch: the scores around the cut are further apart than the router errs.
        assert scores[-2] - scores[-3] > 0.05 * scores[-2]
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    monkeypatch.setenv("DOCC_DEBUG", "dump")
    sdfgs = []
    options = {
        "target": "axelera",
        "symbolic_shapes": False,
        "on_compile": lambda info: sdfgs.append(info["sdfg"]),
    }
    with torch.no_grad():
        actual = (
            torch.compile(model, backend="docc", options=options)(x)
            .numpy()
            .astype(np.float64)
        )
        expected = model(x).numpy().astype(np.float64)
    # Three chained Ozaki products per expert, SwiGLU and the gates: within a measured 1.7 and 3.4 float18 roundings of
    # the largest result, with margin. (Across seeds, as with the weights sliced on the device: 2.3 to 5.8.)
    error = np.abs(actual - expected).max() / np.abs(expected).max() / FLOAT18_EPS
    assert error <= 5, f"errs by {error:.2f} roundings of the largest result"
    (sdfg,) = sdfgs
    arguments = list(sdfg.arguments)
    assert any(name.endswith("_gathered_t_slice1") for name in arguments)
    assert not any(
        name.endswith(("_proj_", "_w_gate_", "_w_up_", "_w_down_"))
        for name in arguments
    )
    assert "_oz_b_slice" not in sdfg.to_json(), "weights are sliced on the device"
    (path,) = list(tmp_path.glob("*/*.axs.py"))
    loops = re.findall(
        r"sequential loop over \w+, (\d+) iterations of one body the AI cores replay",
        path.read_text(),
    )
    assert (
        loops == ["2"] * contractions
    ), "the gathered contractions are unrolled, not replayed"


class _CacheUpdate(torch.nn.Module):
    """A static KV cache as Hugging Face's StaticCache updates it: the caller's tensor, written in place at a position,
    then read updated."""

    def forward(self, keys, positions, k):
        keys.index_copy_(2, positions, k)
        return keys.sum(dim=-1)


def test_a_kv_cache_updated_in_place_stays_on_the_device(tmp_path, monkeypatch):
    from docc.axelera import device

    runs = []
    load = device.load
    monkeypatch.setattr(
        device, "load", lambda *a, **k: runs.append(load(*a, **k)) or runs[-1]
    )
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    monkeypatch.setenv("DOCC_DEBUG", "dump")
    rng = np.random.default_rng(0)

    def ints(*shape):
        return torch.from_numpy(rng.integers(-8, 8, shape).astype(np.float32))

    model = _CacheUpdate()
    program = torch.compile(
        model,
        backend="docc",
        options={"target": "axelera", "symbolic_shapes": False},
    )
    mine = ints(1, 2, 64, 128)
    theirs = mine.clone()

    def step(position):
        k = ints(1, 2, 1, 128)
        positions = torch.tensor([position])
        with torch.no_grad():
            actual = program(mine, positions, k)
            expected = model(theirs, positions, k.clone())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(mine, theirs, rtol=0, atol=0)

    for position in (5, 6, 40):
        step(position)
    (path,) = list(tmp_path.rglob("*.axs.py"))
    text = path.read_text()
    assert "_docc_state_updates" in text
    (host_bytes,) = re.findall(r"_docc_host_bytes = (\{.*\})", text)
    assert (
        json.loads(host_bytes)["per_call_in"] < mine.numel() * 4 // 16
    ), "the cache is sent with every call"
    assert runs[-1].state_uploads == 1
    # Reset in place, as StaticCache.reset() does: the device's copy is stale, and the host uploads it again.
    mine.zero_()
    theirs.zero_()
    step(0)
    assert runs[-1].state_uploads == 2
