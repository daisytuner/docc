"""Views of arrays as NumPy slices, strides, transposes and broadcasts make them: which of them datapaths stream, as
their streams read consecutive elements from PWORD boundaries, and that each computes what NumPy does, bit for bit:
the operands are float18s, whose sum float32 computes exactly before rounding it to float18 as the DPU does.
"""

import numpy as np
import pytest
from axelera_testing import axelera, float18_uniform, not_yet, round_float18


def _add_from_pword(a, b):
    return a[64:] + b[64:]


def _add_from_second(a, b):
    return a[1:513] + b[1:513]


def _add_every_other(a, b):
    return a[::2] + b[::2]


def _add_transposed(a, b):
    return a + b.T


def _add_rows(x, b):
    return x + b


def _add_columns(x, b):
    return x + b[:, None]


def test_slice_from_pword_boundary():
    a, b = float18_uniform(576), float18_uniform(576, seed=1)
    np.testing.assert_array_equal(
        axelera(_add_from_pword)(a, b), round_float18(a[64:] + b[64:])
    )


def test_slice_inside_pword_is_realigned():
    """A vector that starts inside a PWORD comes through an exact copy, which realigns it."""
    a, b = float18_uniform(576), float18_uniform(576, seed=1)
    np.testing.assert_array_equal(
        axelera(_add_from_second)(a, b), round_float18(a[1:513] + b[1:513])
    )


@not_yet("streams read consecutive elements only")
def test_strided_view():
    a, b = float18_uniform(1024), float18_uniform(1024, seed=1)
    np.testing.assert_array_equal(
        axelera(_add_every_other)(a, b), round_float18(a[::2] + b[::2])
    )


@not_yet("transposed operands need a layout copy")
def test_transposed_view():
    a, b = float18_uniform(128, 128), float18_uniform(128, 128, seed=1)
    np.testing.assert_array_equal(
        axelera(_add_transposed)(a, b), round_float18(a + b.T)
    )


def test_broadcast_row():
    x, b = float18_uniform(128, 128), float18_uniform(128, seed=1)
    np.testing.assert_array_equal(axelera(_add_rows)(x, b), round_float18(x + b))


# A column broadcast reads an element per row: the transposer turns whole PWORDs of rows into columns, and the RISC-V
# spreads fewer rows into a PWORD each, which the rows read as they read a reduction's result per row.
@pytest.mark.parametrize("rows", [64, 5], ids=["transposed", "spread"])
def test_broadcast_column(rows):
    x, b = float18_uniform(rows, 128), float18_uniform(rows, seed=1)
    np.testing.assert_array_equal(
        axelera(_add_columns)(x, b), round_float18(x + b[:, None])
    )


# Writes into views. A fill stores one value into a row or a column: datapaths store whole PWORDs, and the RISC-V
# stores the rest exactly, rows that do not start on a PWORD and columns alike. An update in place reads each element
# before it writes it, and no other element of what it writes.


def _fill_row(x):
    x[0, :] = 2.0


def _fill_column(x):
    x[1:-1, 0] = 2.0


def _fill_row_from_data(x, f):
    x[0, :] = f[1]


def _update_rows(x, h):
    x[1:, :] -= 0.5 * (h[1:, :] - h[:-1, :])


def _update_columns(x, h):
    x[:, 1:] -= 0.5 * (h[:, 1:] - h[:, :-1])


_SHAPES = [pytest.param((64, 256), id="pwords"), pytest.param((66, 130), id="ragged")]


@pytest.mark.parametrize(
    ("fn", "values"),
    [
        (_fill_row, []),
        (_fill_column, []),
        (_fill_row_from_data, [np.array([1.0, 3.0, 5.0], np.float32)]),
    ],
    ids=["row", "column", "row_from_data"],
)
@pytest.mark.parametrize("shape", _SHAPES)
def test_fills_store_one_value_and_nothing_else(fn, values, shape):
    x = float18_uniform(*shape)
    expected = x.copy()
    fn(expected, *values)
    axelera(fn)(x, *values)
    np.testing.assert_array_equal(x.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize(
    ("fn", "rows", "columns"),
    [
        (
            _update_rows,
            (slice(1, None), slice(None)),
            ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
        ),
        (
            _update_columns,
            (slice(None), slice(1, None)),
            ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
        ),
    ],
    ids=["rows", "columns"],
)
@pytest.mark.parametrize("shape", _SHAPES)
def test_updates_in_place_read_each_element_before_writing_it(fn, rows, columns, shape):
    x, h = float18_uniform(*shape), float18_uniform(*shape, seed=1)
    expected = x.copy()
    later, earlier = columns
    expected[rows] = round_float18(
        x[rows] - round_float18(0.5 * round_float18(h[later] - h[earlier]))
    )
    axelera(fn)(x, h)
    np.testing.assert_array_equal(x.view(np.uint32), expected.view(np.uint32))
