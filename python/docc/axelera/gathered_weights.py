"""Contractions with stacked parameters gathered by data, with the parameters' Ozaki slices prepared once on the host,
for programs compiled for Axelera by docc's PyTorch frontend.

Mixture-of-experts layers written for static graphs multiply by the weights of the experts their router selects,
gathered from a stacked parameter by the selected indices, e.g. gpt-fast's ``einsum("ti,taoi->tao", x, w[experts])``
or Hugging Face's ``batched_mm`` experts, ``bmm(w[expert_ids], x.unsqueeze(-1))``. The rule here sees only that one
operation: a contraction of a float operand ``x`` with ``w[idx]``, for a three-dimensional float parameter ``w`` and
an integer tensor ``idx``, over one of ``w``'s matrix dimensions. It becomes
``axelera::gathered_ozaki_matmul(x, idx, scales, slices)``, ``y[s] = x[s] @ B[idx[s]]``, whose ``B[e]`` are given by
the Ozaki slices and column scales of every matrix of ``w``, prepared as ``prepared_weights.prepare`` prepares a
``linear``'s weight. ``w`` itself is no longer passed if nothing else reads it. What surrounds the contraction, such as
activations, gates, biases or the weighted sum over the experts, stays as it is.

Quantizing a gathered float matrix on the device would need it whole in an AI core's L1, which real experts exceed
(Qwen3-30B-A3B's are 2048 x 768). The graph parser lowers the op to a loop over the rows ``s``: it loads ``idx[s]``,
copies the selected matrix's slices by it, copies row ``x[s]`` in, multiplies on the MVM and copies the result to
``y[s]``. The body uses the counter only to load and to copy, so the AI cores replay it rather than unroll it (see
docc-axelera's docs/architecture.md, "Sequential loops").

A stacked weight the host computes from parameters (see host_evaluation), such as experts dequantized from FP8 blocks,
counts as a parameter, and each weight takes the slices the type its values come in needs (see
``prepared_weights.ozaki_slices``): one for FP8 experts.
"""

import operator
from typing import Any

import torch

from ._graphs import SIGNIFICAND_BITS, SOURCE_DTYPE, eliminate_dead_code
from .prepared_weights import _SLICE_MAGNITUDE, ozaki_slices, prepare

_EINSUM = torch.functional.einsum
_BMM = (torch.bmm, torch.Tensor.bmm)


def prepare_stacked(
    w: torch.Tensor, slices: int, transposed: bool
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """For the stacked matrices ``w`` (experts, p, q): the column scales and the ``slices`` row-major Int8 slices of
    every ``B[e]``, ``w[e].t()`` if ``transposed`` (``w`` holds ``linear`` weights, out x in) else ``w[e]``.
    """
    prepared = [
        prepare(w[e].t() if transposed else w[e], slices) for e in range(w.shape[0])
    ]
    scales = torch.stack([s for s, _ in prepared]).contiguous()
    digits = [
        torch.stack([d[t] for _, d in prepared]).contiguous() for t in range(slices)
    ]
    return scales, digits


@torch.library.custom_op("axelera::gathered_ozaki_matmul", mutates_args=())
def gathered_ozaki_matmul(
    x: torch.Tensor,
    index: torch.Tensor,
    scales: torch.Tensor,
    slices: list[torch.Tensor],
) -> torch.Tensor:
    """``y[s] = x[s] @ B[index[s]]`` over the positions ``s`` of ``index``, ``x`` of shape ``index.shape + (k,)``
    or broadcast to it, for the k x n matrices ``B[e]`` given by their Int8 slices and column scales.
    """
    q = _SLICE_MAGNITUDE
    b = torch.zeros(slices[0].shape, dtype=x.dtype)
    for t, digit in enumerate(slices):
        b += digit.to(x.dtype) * (2 * q) ** -t
    b = b * (scales / q).unsqueeze(1)
    x = x.expand(*index.shape, x.shape[-1])
    return (x.unsqueeze(-2) @ b[index]).squeeze(-2)


@gathered_ozaki_matmul.register_fake
def _(x, index, scales, slices):
    return x.new_empty((*index.shape, scales.shape[1]))


def _value(node: Any):
    return node.meta.get("example_value") if isinstance(node, torch.fx.Node) else None


def _gathered(node: Any, parameter) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """(``w``, ``idx``) if ``node`` is ``w[idx]`` for a stacked float parameter ``w`` and an integer tensor ``idx``."""
    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
    ):
        return None
    weight, index = node.args
    index_value = _value(index)
    if (
        not isinstance(weight, torch.fx.Node)
        or not parameter(weight)
        or index_value is None
        or index_value.dtype not in (torch.int32, torch.int64)
    ):
        return None
    return weight, index


def _einsum_operands(node: torch.fx.Node, parameter):
    """(x, w, idx, transposed, broadcast shape of x) if ``node`` is an einsum ``x, w[idx]`` that contracts x's last
    dimension with one of w's matrix dimensions and keeps the other last, over the dimensions of ``idx``.
    """
    if len(node.args) != 3 or not isinstance(node.args[0], str):
        return None
    equation = node.args[0].replace(" ", "")
    if "->" not in equation or "." in equation:
        return None
    inputs, output = equation.split("->")
    terms = inputs.split(",")
    for xi, gi in ((1, 2), (2, 1)):
        gathered = _gathered(node.args[gi], parameter)
        if gathered is None:
            continue
        weight, index = gathered
        x_terms, g_terms = terms[xi - 1], terms[gi - 1]
        rank = _value(index).dim()
        selected, (first, second) = g_terms[:rank], g_terms[rank:]
        if len(g_terms) != rank + 2 or len(set(g_terms)) != len(g_terms):
            continue
        contracted = x_terms[-1:] if x_terms else ""
        if contracted not in (first, second):
            continue
        kept = second if contracted == first else first
        # x's other dimensions are a subsequence of idx's, the result idx's and the kept one, in order.
        rows = x_terms[:-1]
        if output != selected + kept or any(c not in selected for c in rows):
            continue
        if [selected.index(c) for c in rows] != sorted(selected.index(c) for c in rows):
            continue
        x_value = _value(node.args[xi])
        if x_value is None or x_value.dim() != len(x_terms):
            continue
        shape = [x_value.shape[rows.index(c)] if c in rows else 1 for c in selected] + [
            x_value.shape[-1]
        ]
        return node.args[xi], weight, index, contracted == second, shape
    return None


def _bmm_operands(node: torch.fx.Node, parameter):
    """(v, w, idx, transposed, shape of the rows of v) if ``node`` is ``bmm(w[idx], v)`` with v (s, k, 1) or
    ``bmm(v, w[idx])`` with v (s, 1, k), for a one-dimensional ``idx``."""
    if len(node.args) != 2:
        return None
    left, right = node.args
    for gathered_first in (True, False):
        gathered = _gathered(left if gathered_first else right, parameter)
        if gathered is None:
            continue
        weight, index = gathered
        v = right if gathered_first else left
        v_value = _value(v)
        if _value(index).dim() != 1 or v_value is None or v_value.dim() != 3:
            continue
        rows, k = v_value.shape[0], v_value.shape[1 if gathered_first else 2]
        if v_value.shape[2 if gathered_first else 1] != 1:
            continue
        return v, weight, index, gathered_first, [rows, k]
    return None


_SCAN = torch.ops.higher_order.scan


def _rewrite_contraction(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    x: torch.fx.Node,
    index: torch.fx.Node,
    scales: torch.fx.Node,
    digits: list[torch.fx.Node],
    shape: list[int],
) -> None:
    """``node``, a contraction of ``x`` with a gathered stacked parameter, replaced by ``gathered_ozaki_matmul`` over
    the parameter's prepared ``scales`` and ``digits``, ``x`` reshaped to ``shape``."""
    result_shape = tuple(_value(node).shape)
    with graph.inserting_before(node):
        rows = graph.call_function(torch.reshape, (x, tuple(shape)))
        product = graph.call_function(
            torch.ops.axelera.gathered_ozaki_matmul.default,
            (rows, index, scales, digits),
        )
        result = graph.call_function(torch.reshape, (product, result_shape))
    node.replace_all_uses_with(result)
    graph.erase_node(node)


def _rewrite_scans(
    gm: torch.fx.GraphModule, graph: torch.fx.Graph, parameter, prepared
):
    """The combine functions of ``graph``'s scans whose contractions with gathered stacked parameters are rewritten,
    by their attribute names, such as a stack of layers that selects each layer's weights by its index. A parameter
    reaches a body as one of the scan's additional inputs; its prepared scales and slices are passed after them, and
    the parameter no longer if the body reads it no further."""
    bodies: dict[str, torch.fx.GraphModule] = {}
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not _SCAN:
            continue
        combine, init, xs, additional = node.args
        original = getattr(gm, combine.target)
        body = torch.fx.Graph()
        body.output(body.graph_copy(original.graph, {}))
        placeholders = [n for n in body.nodes if n.op == "placeholder"]
        first = len(init) + len(xs)
        outer_of = {
            placeholders[first + i]: outer for i, outer in enumerate(additional)
        }
        last = placeholders[-1]
        passed: dict[torch.fx.Node, torch.fx.Node] = {}

        def body_parameter(inner: torch.fx.Node) -> bool:
            return inner in outer_of and parameter(outer_of[inner])

        def body_input(outer: torch.fx.Node) -> torch.fx.Node:
            nonlocal last
            if outer not in passed:
                with body.inserting_after(last):
                    last = body.placeholder(outer.name)
                last.meta.update(outer.meta)
                passed[outer] = last
            return passed[outer]

        for inner in list(body.nodes):
            if inner.op != "call_function":
                continue
            if inner.target is _EINSUM:
                found = _einsum_operands(inner, body_parameter)
            elif inner.target in _BMM:
                found = _bmm_operands(inner, body_parameter)
            else:
                continue
            if found is None:
                continue
            x, weight, index, transposed, shape = found
            scales, digits = prepared(outer_of[weight], transposed)
            _rewrite_contraction(
                body,
                inner,
                x,
                index,
                body_input(scales),
                [body_input(digit) for digit in digits],
                shape,
            )
        if not passed:
            continue
        eliminate_dead_code(body)
        kept = []
        for i, outer in enumerate(additional):
            if placeholders[first + i].users:
                kept.append(outer)
            else:
                body.erase_node(placeholders[first + i])
        body.lint()
        bodies[combine.target] = torch.fx.GraphModule(original, body)
        node.args = (combine, init, xs, [*kept, *passed])
    return bodies


class PreparedGathers:
    """The stacked parameters whose slices a rewritten graph takes as extra inputs, appended after its own."""

    def __init__(
        self,
        weights: list[tuple[int, bool]],
        dropped: list[int],
        inputs: list[str],
        slices: list[int],
    ) -> None:
        self.weights = weights
        self.dropped = set(dropped)
        self.inputs = inputs
        # The slices of each stacked weight.
        self.slices = slices
        self._prepared: list[tuple[Any, list[torch.Tensor]] | None] = [None] * len(
            weights
        )

    @staticmethod
    def rewrite(
        gm: torch.fx.GraphModule, example_inputs: tuple[Any, ...], precision: str
    ) -> tuple[torch.fx.GraphModule, "PreparedGathers | None"]:
        """A copy of ``gm`` with its contractions with gathered stacked parameters (see the module docstring)
        rewritten into ``axelera::gathered_ozaki_matmul``, each with the slices the Ozaki ``precision`` gives the type
        its values come in, and the prepared parameters; ``gm`` itself and None if it has none.
        """
        graph = torch.fx.Graph()
        graph.output(graph.graph_copy(gm.graph, {}))
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        position = {node: i for i, node in enumerate(placeholders)}
        last = placeholders[-1] if placeholders else None
        inputs: dict[
            tuple[torch.fx.Node, bool], tuple[torch.fx.Node, list[torch.fx.Node]]
        ] = {}
        weights: list[tuple[int, bool]] = []
        slices: list[int] = []

        def parameter(node: torch.fx.Node) -> bool:
            tensor = example_inputs[position[node]] if node in position else None
            return (
                isinstance(tensor, torch.Tensor)
                and (
                    isinstance(tensor, torch.nn.Parameter)
                    or node.meta.get(SOURCE_DTYPE) is not None
                )
                and tensor.dim() == 3
                and tensor.dtype in SIGNIFICAND_BITS
            )

        def prepared(
            weight: torch.fx.Node, transposed: bool
        ) -> tuple[torch.fx.Node, list[torch.fx.Node]]:
            nonlocal last
            key = (weight, transposed)
            if key not in inputs:
                suffix = "_gathered_t" if transposed else "_gathered"
                with graph.inserting_after(last):
                    scales = last = graph.placeholder(f"{weight.name}{suffix}_scales")
                digits = []
                tensor = example_inputs[position[weight]]
                count = ozaki_slices(
                    precision, weight.meta.get(SOURCE_DTYPE) or tensor.dtype
                )
                slices.append(count)
                for t in range(count):
                    with graph.inserting_after(last):
                        last = graph.placeholder(f"{weight.name}{suffix}_slice{t}")
                    digits.append(last)
                inputs[key] = (scales, digits)
                weights.append((position[weight], transposed))
            return inputs[key]

        for node in list(graph.nodes):
            if node.op != "call_function":
                continue
            if node.target is _EINSUM:
                found = _einsum_operands(node, parameter)
            elif node.target in _BMM:
                found = _bmm_operands(node, parameter)
            else:
                continue
            if found is None:
                continue
            x, weight, index, transposed, shape = found
            scales, digits = prepared(weight, transposed)
            _rewrite_contraction(graph, node, x, index, scales, digits, shape)
        bodies = _rewrite_scans(gm, graph, parameter, prepared)
        if not weights:
            return gm, None
        eliminate_dead_code(graph)
        dropped = []
        for weight in {weight for weight, _ in inputs}:
            if not weight.users:
                dropped.append(position[weight])
                graph.erase_node(weight)
        graph.lint()
        names = [
            node.name
            for scales, digits in inputs.values()
            for node in (scales, *digits)
        ]
        rewritten = torch.fx.GraphModule(gm, graph)
        for name, body in bodies.items():
            setattr(rewritten, name, body)
        return rewritten, PreparedGathers(weights, dropped, names, slices)

    def extend(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        """``args`` without the stacked parameters only their slices replace and with the prepared slices appended,
        prepared again for parameters that changed."""
        extra: list[torch.Tensor] = []
        for entry, (index, transposed) in enumerate(self.weights):
            weight = args[index]
            key = (weight.untyped_storage().data_ptr(), weight._version, weight.shape)
            prepared = self._prepared[entry]
            if prepared is None or prepared[0] != key:
                with torch.no_grad():
                    # In float32, which holds the values of every narrower float exactly.
                    scales, digits = prepare_stacked(
                        weight.detach().to(torch.float32),
                        self.slices[entry],
                        transposed,
                    )
                prepared = (key, [scales, *digits])
                self._prepared[entry] = prepared
            extra.extend(prepared[1])
        kept = (arg for i, arg in enumerate(args) if i not in self.dropped)
        return (*kept, *extra)


def parser():
    """The graph parser module lowering ``axelera::gathered_ozaki_matmul`` onto a loop over the rows."""
    from docc.pytorch.graph_parser.utils import GraphParserError, GraphParserModule
    from docc.sdfg import Pointer, PrimitiveType, Scalar, TaskletCode, Tensor

    class GatheredOzakiMatMulParser(GraphParserModule):
        def parse(self, node, builder, metadata) -> None:
            if len(node.args) != 4 or node.kwargs:
                raise GraphParserError(
                    self, node, "Expected x, index, scales and slices"
                )
            debug_info = self.get_debug_info(node)
            x_info = self.get_arg_tensor_info(node, metadata, 0)
            index_info = self.get_arg_tensor_info(node, metadata, 1)
            scales_info = self.get_arg_tensor_info(node, metadata, 2)
            digits = [
                self.convert_arg_to_tensor_info(node, metadata, arg)
                for arg in node.args[3]
            ]
            result_info = self.get_result_tensor_info(node, builder, metadata)
            for info, what in ((index_info, "index"), (result_info, "result")):
                if not info.sdfg_tensor_type().is_contiguous():
                    raise GraphParserError(self, node, f"Expected a contiguous {what}")
            selected = [int(d) for d in index_info.shape()]
            x_shape = [int(d) for d in x_info.shape()]
            _, k, n = (int(d) for d in digits[0].shape())
            rows = 1
            for extent in selected:
                rows *= extent
            if len(x_shape) != len(selected) + 1 or x_shape[-1] != k:
                raise GraphParserError(
                    self, node, "Expected x's rows over the index's positions"
                )
            f32, i8, i64 = (
                Scalar(PrimitiveType.Float),
                Scalar(PrimitiveType.Int8),
                Scalar(PrimitiveType.Int64),
            )

            def buffer(element: Scalar, shape: list[str]):
                return self.create_intermediate_tensor_info(
                    node,
                    builder,
                    metadata,
                    Pointer(element),
                    Tensor(element, shape),
                    [x_info],
                )

            def scalar(base: str, element: Scalar) -> str:
                name = builder.find_new_name(base)
                builder.add_container(name, element, False)
                return name

            def copy(
                source,
                source_offset: str,
                target,
                target_offset: str,
                elements: int,
                element: Scalar,
            ):
                builder.add_copy_op(
                    source.container(),
                    Tensor(element, [str(elements)], ["1"], source_offset),
                    target.container(),
                    Tensor(element, [str(elements)], ["1"], target_offset),
                    debug_info,
                )

            # x as one row per position: as given, or with the dimensions it is broadcast over expanded first.
            if x_shape[:-1] == selected and x_info.sdfg_tensor_type().is_contiguous():
                x_rows = x_info
            elif rows == 1 or all(extent == 1 for extent in x_shape[:-1]):
                x_rows = None
            else:
                x_rows = buffer(f32, [str(rows), str(k)])
                strides = [str(s) for s in x_info.strides()]
                broadcast = [
                    "0" if x_shape[d] == 1 and selected[d] != 1 else strides[d]
                    for d in range(len(selected))
                ]
                builder.add_copy_op(
                    x_info.container(),
                    Tensor(
                        f32,
                        [*map(str, selected), str(k)],
                        [*broadcast, strides[-1]],
                        x_info.offset(),
                    ),
                    x_rows.container(),
                    Tensor(f32, [*map(str, selected), str(k)]),
                    debug_info,
                )
            row_in = buffer(f32, ["1", str(k)])
            row_out = buffer(f32, ["1", str(n)])
            staged_scales = buffer(f32, [str(n)])
            staged = [buffer(i8, [str(k), str(n)]) for _ in digits]

            counter = scalar("_gathered_s", i64)
            chosen = scalar("_gathered_e", i64)
            builder.begin_for(counter, "0", str(rows), "1", debug_info)
            # The counter only loads the index and copies blocks (see the module docstring).
            block = builder.add_block(debug_info)
            tasklet = builder.add_tasklet(
                block, TaskletCode.assign, ["_in"], ["_out"], debug_info
            )
            builder.add_memlet(
                block,
                builder.add_access(block, index_info.container(), debug_info),
                "void",
                tasklet,
                "_in",
                subset=f"{index_info.offset()} + {counter}",
                debug_info=debug_info,
            )
            builder.add_memlet(
                block,
                tasklet,
                "_out",
                builder.add_access(block, chosen, debug_info),
                "void",
                subset="",
                debug_info=debug_info,
            )
            copy(scales_info, f"({chosen})*{n}", staged_scales, "0", n, f32)
            for digit, target in zip(digits, staged):
                copy(digit, f"({chosen})*{k * n}", target, "0", k * n, i8)
            if x_rows is None:
                a = x_info
            else:
                copy(
                    x_rows, f"{x_rows.offset()} + ({counter})*{k}", row_in, "0", k, f32
                )
                a = row_in
            a_type = Tensor(
                f32, ["1", str(k)], [str(k), "1"], a.offset() if a is x_info else "0"
            )
            builder.add_ozaki_matmul_op(
                a.container(),
                a_type,
                staged_scales.container(),
                staged_scales.sdfg_tensor_type(),
                [d.container() for d in staged],
                staged[0].sdfg_tensor_type(),
                row_out.container(),
                row_out.sdfg_tensor_type(),
                debug_info,
            )
            copy(
                row_out,
                "0",
                result_info,
                f"{result_info.offset()} + ({counter})*{n}",
                n,
                f32,
            )
            builder.end_for()

    return GatheredOzakiMatMulParser()
