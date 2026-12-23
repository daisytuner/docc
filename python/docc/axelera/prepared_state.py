"""Caches of keys and values kept on the device as their Ozaki slices, for programs compiled for Axelera by docc's
PyTorch frontend.

A decoding step reads the whole KV cache and writes one row of it: with the cache in float, the device would slice
every row of it again on every step for the attention's products, which reads and writes the cache several times.
Instead, a state input ``cache`` that the graph writes only by ``cache.index_copy_(-2, positions, rows)`` along its
rows' dimension and reads only by matmuls, ``x @ cache.transpose(-1, -2)`` as attention multiplies by its keys or
``x @ cache`` as it multiplies by its values, is kept on the device as the Int8 Ozaki slices of its rows and the
scales of its rows, each row's absolute maximum:

- the write slices the new rows on the device (``axelera::ozaki_slice``) and stores them into the slices and scales,
  which stay on the device across calls (docc's ``axelera.device_state``);
- ``x @ cache.transpose(-1, -2)`` multiplies by the slices as by a B stored transposed, whose columns' scales are the
  rows' (``axelera::ozaki_matmul_t``): the same slices slicing B with direct rescaling computes;
- ``x @ cache`` scales x's columns by the rows' scales and multiplies by the slices with unit column scales
  (``axelera::ozaki_matmul``), so that no column of the cache needs the maximum over all its rows.

A cache takes the slices the Ozaki contraction precision gives its type (see ``prepared_weights.ozaki_slices``): two
for float32, one for an FP8 cache. TODO: an 8-bit cache for models such as Qwen3, whose keys exceed FP8's range: a cache
layer rounding each new row to one Int8 slice with its row's scale (an explicit ``axelera::round_rows``), which the
device keeps as that one slice exactly, as Axelera's own Int8 caches. The program returns the new rows, which the host
writes into the caller's cache, so that it holds what eager PyTorch would; it slices the cache on the host and the
device takes the slices again only when the caller changed the cache otherwise, as by a prefill.
"""

import operator
from typing import Any

import torch

from ._graphs import SIGNIFICAND_BITS, eliminate_dead_code
from .prepared_weights import _SLICE_MAGNITUDE, ozaki_slices

# SDFG metadata naming the arguments that stay on the device and whose stores the host never reads (DEVICE_STATE).
DEVICE_STATE = "axelera.device_state"
_MATMULS = (operator.matmul, torch.matmul)


def slice_rows(x: torch.Tensor, slices: int) -> list[torch.Tensor]:
    """The absolute maxima of the rows of ``x`` and its ``slices`` Int8 slices, in float32, as docc's slicing with
    direct rescaling slices A's rows."""
    q = _SLICE_MAGNITUDE
    rows = x.to(torch.float32)
    scales = rows.abs().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
    rest = rows / scales.unsqueeze(-1) * q
    digits = []
    for t in range(slices):
        if t:
            rest = (rest - digits[-1].to(torch.float32)) * (2 * q)
        digits.append(torch.round(rest).to(torch.int8).contiguous())
    return [scales.contiguous(), *digits]


@torch.library.custom_op("axelera::ozaki_slice", mutates_args=())
def ozaki_slice(x: torch.Tensor, slices: int) -> list[torch.Tensor]:
    """The scales of the rows of ``x`` and their ``slices`` Int8 slices (see slice_rows)."""
    return slice_rows(x, slices)


@ozaki_slice.register_fake
def _(x, slices):
    return [
        x.new_empty(x.shape[:-1], dtype=torch.float32),
        *(x.new_empty(x.shape, dtype=torch.int8) for _ in range(slices)),
    ]


@torch.library.custom_op("axelera::ozaki_matmul_t", mutates_args=())
def ozaki_matmul_t(
    x: torch.Tensor, scales: torch.Tensor, slices: list[torch.Tensor]
) -> torch.Tensor:
    """``x @ b`` for the float ``x`` and the ``b`` whose transpose, rows of k, is given by its Int8 slices and the
    scales of its rows, as ozaki_slice slices them; leading dimensions are a batch."""
    q = _SLICE_MAGNITUDE
    rows = torch.zeros(slices[0].shape, dtype=torch.float32)
    for t, digit in enumerate(slices):
        rows += digit.to(torch.float32) * (2 * q) ** -t
    rows = rows * (scales.to(torch.float32).unsqueeze(-1) / q)
    return (x.to(torch.float32) @ rows.transpose(-1, -2)).to(x.dtype)


@ozaki_matmul_t.register_fake
def _(x, scales, slices):
    return x.new_empty((*x.shape[:-1], scales.shape[-1]))


def _row_write(
    node: torch.fx.Node, cache: torch.fx.Node, dims: int
) -> tuple[Any, ...] | None:
    """The node, the positions and the rows of ``node`` if it writes rows into ``cache`` along its rows' dimension,
    as ``cache.index_copy_(-2, positions, rows)``."""
    if (
        node.op == "call_method"
        and node.target == "index_copy_"
        and node.args[0] is cache
        and len(node.args) == 4
        and isinstance(node.args[1], int)
        and node.args[1] % dims == dims - 2
    ):
        return node, node.args[2], node.args[3]
    return None


class PreparedState:
    """The caches a rewritten graph keeps on the device as their slices: per cache, its position among the call's
    arguments, the dimension and the input giving the positions it is written at, and its slices.
    """

    def __init__(
        self,
        caches: list[dict[str, Any]],
        dropped: list[int],
        inputs: list[str],
        constants: list[str],
    ):
        self.caches = caches
        self.dropped = set(dropped)
        # The names of the device's state arguments and of the constant unit scales.
        self.inputs = inputs
        self.constants = constants

    @staticmethod
    def rewrite(
        gm: torch.fx.GraphModule, example_inputs: tuple[Any, ...], precision: str
    ) -> tuple[torch.fx.GraphModule, "PreparedState | None"]:
        """A copy of ``gm`` keeping its caches (see the module docstring) as their slices and returning the rows it
        writes into them after its own results; ``gm`` itself and None if it has no such cache.
        """
        graph = torch.fx.Graph()
        output = graph.output(graph.graph_copy(gm.graph, {}))
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        position = {node: i for i, node in enumerate(placeholders)}
        last = placeholders[-1] if placeholders else None
        caches, dropped, inputs, constants, written = [], [], [], [], []

        def shape(node) -> tuple[int, ...] | None:
            value = (
                node.meta.get("example_value")
                if isinstance(node, torch.fx.Node)
                else None
            )
            return tuple(value.shape) if value is not None else None

        for cache in placeholders:
            tensor = example_inputs[position[cache]]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dim() < 3
                or tensor.dtype not in SIGNIFICAND_BITS
            ):
                continue
            count = ozaki_slices(precision, tensor.dtype)
            dims = tensor.dim()
            writes, keys, values = [], [], []
            usable = count > 0
            for user in cache.users:
                if found := _row_write(user, cache, dims):
                    writes.append(found)
                elif (
                    user.op == "call_method"
                    and user.target == "transpose"
                    and sorted(d % dims for d in user.args[1:3]) == [dims - 2, dims - 1]
                ):
                    for product in user.users:
                        keys.append((user, product))
                        usable &= product.target in _MATMULS and product.args[1] is user
                elif (
                    user.op == "call_function"
                    and user.target in _MATMULS
                    and user.args[1] is cache
                ):
                    values.append(user)
                else:
                    usable = False
            products = [product for _, product in keys] + values
            usable &= len(writes) == 1 and bool(products)
            if usable:
                write, index, rows = writes[0]
                dim = dims - 2
                usable = isinstance(index, torch.fx.Node) and index in position
                usable &= isinstance(rows, torch.fx.Node)
                # Products over the cache's own batch of matrices, one per head, where the graph knows x's shape (docc's
                # OzakiMatMul node checks it in any case).
                usable &= all(
                    (s := shape(product.args[0])) is None
                    or s[:-2] == tuple(tensor.shape[:-2])
                    for product in products
                )
            if not usable:
                continue

            with graph.inserting_after(last):
                scales = last = graph.placeholder(f"{cache.name}_ozaki_scales")
            digits = []
            for t in range(count):
                with graph.inserting_after(last):
                    last = graph.placeholder(f"{cache.name}_ozaki_slice{t}")
                digits.append(last)
            ones = None
            if values:
                with graph.inserting_after(last):
                    ones = last = graph.placeholder(f"{cache.name}_ozaki_ones")
                constants.append(ones.name)
            inputs.extend(node.name for node in (scales, *digits))

            with graph.inserting_before(write):
                parts = graph.call_function(
                    torch.ops.axelera.ozaki_slice.default, (rows, count)
                )
                for t, target in enumerate((scales, *digits)):
                    part = graph.call_function(operator.getitem, (parts, t))
                    graph.call_method("index_copy_", (target, dim, index, part))
            graph.erase_node(write)
            # Rows the call takes as an input it need not return: an input returned would become an output argument.
            if rows.op != "placeholder":
                written.append(rows)
            for transposed, product in keys:
                with graph.inserting_before(product):
                    result = graph.call_function(
                        torch.ops.axelera.ozaki_matmul_t.default,
                        (product.args[0], scales, digits),
                    )
                product.replace_all_uses_with(result)
                graph.erase_node(product)
                if not transposed.users:
                    graph.erase_node(transposed)
            for product in values:
                with graph.inserting_before(product):
                    scaled = graph.call_function(
                        operator.mul,
                        (product.args[0], graph.call_method("unsqueeze", (scales, -2))),
                    )
                    result = graph.call_function(
                        torch.ops.axelera.ozaki_matmul.default, (scaled, ones, digits)
                    )
                product.replace_all_uses_with(result)
                graph.erase_node(product)
            caches.append(
                {
                    "position": position[cache],
                    "dim": dim,
                    "index": position[index],
                    "slices": count,
                    "values": bool(values),
                    "rows": position[rows] if rows.op == "placeholder" else None,
                    "prepared": None,
                    "synced": None,
                }
            )
            graph.erase_node(cache)
            dropped.append(position[cache])
        if not caches:
            return gm, None
        # The rows written into the caches follow the graph's own results, which the call returns without them.
        results = output.args[0]
        output.args = (
            ((*results, *written),)
            if isinstance(results, (tuple, list))
            else ((results, *written),)
        )
        eliminate_dead_code(graph)
        graph.lint()
        return torch.fx.GraphModule(gm, graph), PreparedState(
            caches, dropped, inputs, constants
        )

    def _prepare(self, cache: dict[str, Any], tensor: torch.Tensor) -> None:
        """Slices ``tensor``, the caller's cache, unless it holds what the device's slices hold."""
        key = (tensor.untyped_storage().data_ptr(), tensor._version, tensor.shape)
        if cache["prepared"] is not None and cache["synced"] == key:
            return
        with torch.no_grad():
            parts = slice_rows(tensor.detach(), cache["slices"])
        if cache["prepared"] is None:
            cache["prepared"] = parts
            if cache["values"]:
                cache["prepared"].append(
                    torch.ones(
                        (*tensor.shape[:-2], tensor.shape[-1]), dtype=torch.float32
                    )
                )
        else:
            for target, part in zip(cache["prepared"], parts):
                target.copy_(part)
        cache["synced"] = key

    def extend(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        """``args`` without the caches and with their slices and scales appended, sliced again for caches the caller
        changed."""
        extra: list[torch.Tensor] = []
        for cache in self.caches:
            self._prepare(cache, args[cache["position"]])
            extra.extend(cache["prepared"])
        kept = (arg for i, arg in enumerate(args) if i not in self.dropped)
        return (*kept, *extra)

    def finish(self, args: tuple[Any, ...], result: Any) -> Any:
        """The call's own results, after writing the rows it returned into the caller's caches ``args``."""
        results = tuple(result)
        returned = sum(cache["rows"] is None for cache in self.caches)
        own, rows = (
            (results[:-returned], iter(results[-returned:]))
            if returned
            else (results, iter(()))
        )
        for cache in self.caches:
            written = next(rows) if cache["rows"] is None else args[cache["rows"]]
            tensor = args[cache["position"]]
            with torch.no_grad():
                tensor.index_copy_(
                    cache["dim"], args[cache["index"]], written.to(tensor.dtype)
                )
            # The device's slices hold these rows already.
            cache["synced"] = (
                tensor.untyped_storage().data_ptr(),
                tensor._version,
                tensor.shape,
            )
        return type(result)(own) if isinstance(result, (tuple, list)) else own[0]


def parsers() -> dict[str, Any]:
    """The graph parser modules of ``axelera::ozaki_slice`` and ``axelera::ozaki_matmul_t`` onto docc's OzakiSlice and
    OzakiMatMul nodes, by the op's name."""
    from docc.pytorch.graph_parser.utils import GraphParserError, GraphParserModule
    from docc.sdfg import Tensor

    class OzakiSliceParser(GraphParserModule):
        """Formula is: scales, slices = the Ozaki slices of the rows of x"""

        def parse(self, node, builder, metadata) -> None:
            if len(node.args) != 2 or node.kwargs:
                raise GraphParserError(
                    self, node, "Expected the arguments x and slices"
                )
            # The node reads x through its layout, such as a token's keys transposed into heads.
            x_info = self.get_arg_tensor_info(node, metadata, 0)
            infos = self.get_result_tensor_infos(
                1 + node.args[1], node, builder, metadata
            )
            builder.add_ozaki_slice_op(
                x_info.container(),
                x_info.sdfg_tensor_type(),
                infos[0].container(),
                infos[0].sdfg_tensor_type(),
                [info.container() for info in infos[1:]],
                infos[1].sdfg_tensor_type(),
                self.get_debug_info(node),
            )

    class OzakiMatMulTransposedParser(GraphParserModule):
        """Formula is: result = x @ b, with b's transpose given by its Ozaki slices and the scales of its rows"""

        def parse(self, node, builder, metadata) -> None:
            if len(node.args) != 3 or node.kwargs:
                raise GraphParserError(
                    self, node, "Expected the arguments x, scales and slices"
                )
            x_info = self.get_arg_tensor_info(node, metadata, 0)
            if not x_info.sdfg_tensor_type().is_contiguous():
                raise GraphParserError(self, node, "Expected a contiguous x")
            scales_info = self.get_arg_tensor_info(node, metadata, 1)
            slice_infos = [
                self.convert_arg_to_tensor_info(node, metadata, arg)
                for arg in node.args[2]
            ]
            result_info = self.get_result_tensor_info(node, builder, metadata)
            # Each slice holds b's rows of k transposed: b (k x n) per matrix, column-major.
            shape = [str(d) for d in slice_infos[0].shape()]
            strides = [str(s) for s in slice_infos[0].strides()]
            n, k = shape[-2], shape[-1]
            transposed = Tensor(
                slice_infos[0].element_type(),
                [*shape[:-2], k, n],
                [*strides[:-2], "1", k],
                str(slice_infos[0].offset()),
            )
            builder.add_ozaki_matmul_op(
                x_info.container(),
                x_info.sdfg_tensor_type(),
                scales_info.container(),
                scales_info.sdfg_tensor_type(),
                [info.container() for info in slice_infos],
                transposed,
                result_info.container(),
                result_info.sdfg_tensor_type(),
                self.get_debug_info(node),
            )

    return {
        "torch._ops.axelera.ozaki_slice.default": OzakiSliceParser(),
        "torch._ops.axelera.ozaki_matmul_t.default": OzakiMatMulTransposedParser(),
    }
