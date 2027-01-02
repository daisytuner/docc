"""Ozaki slices of a model's weights, prepared once on the host and kept across calls, for programs compiled for
Axelera by docc's PyTorch frontend.

With an Ozaki contraction precision (``ozaki1:s``), every ``linear`` whose weight is a parameter is rewritten into
``axelera::ozaki_matmul(x, scales, slices)``: the matmul with the weight's ``s`` Int8 slices and the scales of its
columns, prepared by :func:`prepare` exactly as docc's slicing with direct rescaling computes them, so that the
compiled program slices only the activations. :class:`PreparedWeights` prepares the slices on the first call and
again whenever a weight changes, keyed by its storage and version.
"""

import operator
import re
from typing import Any, Optional

import torch

from . import grouped_attention
from ._graphs import SIGNIFICAND_BITS, SOURCE_DTYPE
from .host_evaluation import HostEvaluation

_SLICE_MAGNITUDE = 127.0
# SDFG metadata naming the arguments that stay the same across calls (axelera::CONSTANT_ARGUMENTS).
CONSTANT_ARGUMENTS = "axelera.constant_arguments"
_LINEARS = (torch._C._nn.linear, torch.nn.functional.linear)


@torch.library.custom_op("axelera::ozaki_matmul", mutates_args=())
def ozaki_matmul(
    x: torch.Tensor, scales: torch.Tensor, slices: list[torch.Tensor]
) -> torch.Tensor:
    """``x @ b`` for the float m x k ``x`` and the k x n ``b`` given by its Int8 slices and column scales; leading
    dimensions are a batch."""
    q = _SLICE_MAGNITUDE
    b = torch.zeros(slices[0].shape, dtype=torch.float32)
    for t, digit in enumerate(slices):
        b += digit.to(torch.float32) * (2 * q) ** -t
    return (
        x.to(torch.float32) @ (b * (scales.to(torch.float32).unsqueeze(-2) / q))
    ).to(x.dtype)


@ozaki_matmul.register_fake
def _(x, scales, slices):
    return x.new_empty((*x.shape[:-1], scales.shape[-1]))


def prepare(b: torch.Tensor, slices: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """The absolute maxima of the columns of the float k x n ``b`` and its ``slices`` row-major Int8 slices, computed
    in ``b``'s type in the order docc's slicing with direct rescaling computes them, so that both round alike.
    """
    q = _SLICE_MAGNITUDE
    scales = b.abs().amax(dim=0).clamp_min(torch.finfo(b.dtype).tiny)
    rest = b / scales * q
    digits = []
    for t in range(slices):
        if t:
            rest = (rest - digits[-1].to(b.dtype)) * (2 * q)
        digits.append(torch.round(rest).to(torch.int8).contiguous())
    return scales.contiguous(), digits


# The bits the cores compute results in: float18's significand and 2 guard bits (the target's contraction_bits).
_CONTRACTION_BITS = 13
_GUARD_BITS = 2
_SLICE_BITS = 7


def ozaki_slices(
    contraction_precision: str | None, dtype: torch.dtype = torch.float32
) -> int:
    """The slices of a weight of ``dtype`` under an Ozaki contraction precision: those it sets (``ozaki1:s``), or for
    ``ozaki1`` as many as the weight's own precision needs, at most as many as the cores' results keep, as docc's
    OzakiContraction picks them (two for float32 and 16-bit floats, one for FP8); 0 for other precisions.
    """
    match = re.fullmatch(r"ozaki1(?::([1-9][0-9]*))?", contraction_precision or "")
    if not match:
        return 0
    if match.group(1):
        return int(match.group(1))
    bits = min(SIGNIFICAND_BITS.get(dtype, 24) + _GUARD_BITS, _CONTRACTION_BITS)
    return -(-bits // _SLICE_BITS)


class PreparedWeights:
    """The weights whose slices a rewritten graph takes as extra inputs, appended after its own."""

    def __init__(
        self,
        weights: list[int],
        dropped: list[int],
        inputs: list[str],
        slices: list[int],
    ) -> None:
        # Positions of the weight inputs, one entry per prepared weight.
        self.weights = weights
        # Positions of the weight inputs only their slices replace.
        self.dropped = set(dropped)
        # Names of the inputs the prepared scales and slices are passed as.
        self.inputs = inputs
        # The slices of each prepared weight.
        self.slices = slices
        self._prepared: list[tuple[Any, list[torch.Tensor]] | None] = [None] * len(
            weights
        )

    @staticmethod
    def rewrite(
        gm: torch.fx.GraphModule, example_inputs: tuple[Any, ...], precision: str
    ) -> tuple[torch.fx.GraphModule, Optional["PreparedWeights"]]:
        """A copy of ``gm`` with its float ``linear`` calls whose weight is a 2D parameter input rewritten into
        ``ozaki_matmul``, and the prepared weights; ``gm`` itself and None if there are none. A weight the host computes
        from parameters (see host_evaluation), such as one dequantized from FP8, counts as a parameter. Each weight
        takes the slices the Ozaki ``precision`` gives the type its values come in (see ozaki_slices). Dynamo still
        inspects ``gm`` after its backend returns, so it is left as it is."""
        graph = torch.fx.Graph()
        graph.output(graph.graph_copy(gm.graph, {}))
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        position = {node: i for i, node in enumerate(placeholders)}
        weights: list[int] = []
        slices: list[int] = []
        inputs: dict[torch.fx.Node, tuple[torch.fx.Node, list[torch.fx.Node]]] = {}
        last = placeholders[-1] if placeholders else None
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in _LINEARS:
                continue
            x, weight = node.args[0], node.args[1]
            bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
            if weight not in position:
                continue
            tensor = example_inputs[position[weight]]
            x_value = (
                x.meta.get("example_value") if isinstance(x, torch.fx.Node) else None
            )
            source = weight.meta.get(SOURCE_DTYPE)
            if (
                not (isinstance(tensor, torch.nn.Parameter) or source is not None)
                or tensor.dim() != 2
                or tensor.dtype not in SIGNIFICAND_BITS
                or x_value is None
                or x_value.dim() < 2
            ):
                continue
            if weight not in inputs:
                with graph.inserting_after(last):
                    scales = graph.placeholder(f"{weight.name}_ozaki_scales")
                last = scales
                digits = []
                count = ozaki_slices(precision, source or tensor.dtype)
                slices.append(count)
                for t in range(count):
                    with graph.inserting_after(last):
                        last = graph.placeholder(f"{weight.name}_ozaki_slice{t}")
                    digits.append(last)
                inputs[weight] = (scales, digits)
                weights.append(position[weight])
            scales, digits = inputs[weight]
            # Activations with leading dimensions, such as a batch of one, multiply as the matrix of all their rows.
            rows = (-1, x_value.shape[-1]) if x_value.dim() > 2 else None
            with graph.inserting_before(node):
                operand = graph.call_method("reshape", (x, rows)) if rows else x
                result = graph.call_function(
                    torch.ops.axelera.ozaki_matmul.default, (operand, scales, digits)
                )
                if rows:
                    shape = (*x_value.shape[:-1], tensor.shape[0])
                    result = graph.call_method("reshape", (result, shape))
                if bias is not None:
                    result = graph.call_function(operator.add, (result, bias))
            node.replace_all_uses_with(result)
            graph.erase_node(node)
        if not weights:
            return gm, None
        # A weight read by nothing but its matmuls is passed as its slices only.
        dropped = []
        for weight in inputs:
            if not weight.users:
                dropped.append(position[weight])
                graph.erase_node(weight)
        graph.lint()
        names = [
            node.name
            for scales, digits in inputs.values()
            for node in (scales, *digits)
        ]
        return torch.fx.GraphModule(gm, graph), PreparedWeights(
            weights, dropped, names, slices
        )

    def extend(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        """``args`` without the weights only their slices replace and with the prepared slices of their weights
        appended, prepared again for weights that changed."""
        extra: list[torch.Tensor] = []
        for entry, index in enumerate(self.weights):
            weight = args[index]
            key = (weight.untyped_storage().data_ptr(), weight._version, weight.shape)
            prepared = self._prepared[entry]
            if prepared is None or prepared[0] != key:
                with torch.no_grad():
                    # In float32, which holds the values of every narrower float exactly.
                    scales, digits = prepare(
                        weight.detach().to(torch.float32).t(), self.slices[entry]
                    )
                prepared = (key, [scales, *digits])
                self._prepared[entry] = prepared
            extra.extend(prepared[1])
        kept = (arg for i, arg in enumerate(args) if i not in self.dropped)
        return (*kept, *extra)


def _parser():
    """The graph parser module mapping ``axelera::ozaki_matmul`` onto docc's OzakiMatMul node."""
    from docc.pytorch.graph_parser.utils import GraphParserError, GraphParserModule
    from docc.sdfg import Tensor

    class OzakiMatMulParser(GraphParserModule):
        """Formula is: result = x @ b, with b given by its Ozaki slices and column scales"""

        def _contiguous(self, node, builder, metadata, info, debug_info):
            """``info``, or a copy of it with C-strides, which the OzakiMatMul node slices row by row."""
            if info.sdfg_tensor_type().is_contiguous():
                return info
            tensor = Tensor(info.element_type(), info.shape())
            copy = self.create_intermediate_tensor_info(
                node, builder, metadata, info.sdfg_type(), tensor, [info]
            )
            builder.add_copy_op(
                info.container(),
                info.sdfg_tensor_type(),
                copy.container(),
                tensor,
                debug_info,
            )
            return copy

        def parse(self, node, builder, metadata) -> None:
            if len(node.args) != 3 or len(node.kwargs) != 0:
                raise GraphParserError(
                    self, node, "Expected the arguments x, scales and slices"
                )
            debug_info = self.get_debug_info(node)
            x_info = self._contiguous(
                node,
                builder,
                metadata,
                self.get_arg_tensor_info(node, metadata, 0),
                debug_info,
            )
            scales_info = self.get_arg_tensor_info(node, metadata, 1)
            slice_infos = [
                self.convert_arg_to_tensor_info(node, metadata, arg)
                for arg in node.args[2]
            ]
            result_info = self.get_result_tensor_info(node, builder, metadata)
            builder.add_ozaki_matmul_op(
                x_info.container(),
                x_info.sdfg_tensor_type(),
                scales_info.container(),
                scales_info.sdfg_tensor_type(),
                [info.container() for info in slice_infos],
                slice_infos[0].sdfg_tensor_type(),
                result_info.container(),
                result_info.sdfg_tensor_type(),
                debug_info,
            )

    return OzakiMatMulParser()


_installed = False


def _as_tuple(inputs: Any) -> tuple[Any, ...]:
    return tuple(inputs) if isinstance(inputs, (tuple, list)) else (inputs,)


def install() -> None:
    """Teaches docc's PyTorch frontend, if installed, to prepare the weights of programs compiled for Axelera: the
    graph parser maps ``axelera::ozaki_matmul`` and ``axelera::gathered_ozaki_matmul``, and PyTorchProgram rewrites
    its graph when it is created and appends the prepared slices to the arguments of every call: of the weights of
    ``linear``s and of the stacked parameters that contractions gather by data (see ``gathered_weights``). The rewrite
    computes constants and gathers on the host (see ``host_evaluation``), and also
    multiplies the shared heads of grouped-query attention without copying them
    (see ``grouped_attention``)."""
    global _installed
    if _installed:
        return
    try:
        from docc.pytorch.graph_parser.utils import register_module
        from docc.pytorch.pytorch_program import PyTorchProgram
    except ImportError:
        return
    _installed = True
    register_module("torch._ops.axelera.ozaki_matmul.default", _parser())
    from . import gathered_weights, prepared_state

    for op, module in prepared_state.parsers().items():
        register_module(op, module)

    register_module(
        "torch._ops.axelera.gathered_ozaki_matmul.default", gathered_weights.parser()
    )

    create = PyTorchProgram.__init__
    call = PyTorchProgram.__call__
    convert = PyTorchProgram.to_sdfg

    def __init__(self, *args, **kwargs):
        create(self, *args, **kwargs)
        self._axelera_weights = None
        self._axelera_gathers = None
        self._axelera_host = None
        self._axelera_state = None
        if self.options.target != "axelera":
            return
        # Constants, such as causal masks, positions and rotary tables, are the same on every call, and the DPU has no
        # comparisons and no select to compute them; gathers, such as embedding lookups, address by data.
        example = None if self.example_input is None else _as_tuple(self.example_input)
        self.gm, self._axelera_host = HostEvaluation.rewrite(self.gm, example)
        if self._axelera_host is not None and example is not None:
            self.example_input = self._axelera_host.arguments(example, update=False)
        self.gm = grouped_attention.rewrite(self.gm)
        slices = ozaki_slices(self.options.contraction_precision)
        if not slices or self.example_input is None:
            return
        from .gathered_weights import PreparedGathers
        from .prepared_state import PreparedState

        # KV caches, kept on the device as their slices, before the weights, whose slices follow theirs.
        self.gm, self._axelera_state = PreparedState.rewrite(
            self.gm, self.example_input, self.options.contraction_precision
        )
        if self._axelera_state is not None:
            self.example_input = self._axelera_state.extend(self.example_input)

        self.gm, self._axelera_gathers = PreparedGathers.rewrite(
            self.gm, self.example_input, self.options.contraction_precision
        )
        if self._axelera_gathers is not None:
            self.example_input = self._axelera_gathers.extend(self.example_input)
        self.gm, self._axelera_weights = PreparedWeights.rewrite(
            self.gm, self.example_input, self.options.contraction_precision
        )
        if self._axelera_weights is not None:
            self.example_input = self._axelera_weights.extend(self.example_input)

    def __call__(self, *args):
        host = getattr(self, "_axelera_host", None)
        if host is not None:
            args = host.arguments(args)
        state = getattr(self, "_axelera_state", None)
        evaluated = args
        if state is not None:
            args = state.extend(args)
        gathers = getattr(self, "_axelera_gathers", None)
        if gathers is not None:
            args = gathers.extend(args)
        weights = getattr(self, "_axelera_weights", None)
        if weights is not None:
            args = weights.extend(args)
        result = call(self, *args)
        # The rows the program wrote into the caches it keeps as slices go into the caller's caches.
        return result if state is None else state.finish(evaluated, result)

    def to_sdfg(self, *args, **kwargs):
        sdfg = convert(self, *args, **kwargs)
        # The constants computed on the host, the prepared weights and the model's parameters and buffers the device
        # reads as they are stay the same across calls, so a loaded module keeps them in DDR.
        state = getattr(self, "_axelera_state", None)
        from .host_evaluation import _is_state

        placeholders = [n for n in self.gm.graph.nodes if n.op == "placeholder"]
        # By the placeholders' own sources, not the inputs' values, which the rewrites above reorder. torch.export
        # names the inputs after them, or args_<i> in their order where the module takes *args, as dynamo's do.
        arguments = set(sdfg.arguments)

        def argument(name: str) -> str:
            """The SDFG argument of the input ``name``, as the graph parser names its container."""
            return name if name in arguments else f"__daisy_{name}"

        parameters = []
        for i, node in enumerate(placeholders):
            name = argument(node.name)
            name = name if name in arguments else argument(f"args_{i}")
            if (
                _is_state(node, None)
                and name in arguments
                and name not in map(argument, getattr(state, "inputs", []))
            ):
                parameters.append(name)
        constant = [
            *map(
                argument,
                [
                    *getattr(
                        getattr(self, "_axelera_host", None), "constant_inputs", []
                    ),
                    *getattr(state, "constants", []),
                    *getattr(getattr(self, "_axelera_gathers", None), "inputs", []),
                    *getattr(getattr(self, "_axelera_weights", None), "inputs", []),
                ],
            ),
            *parameters,
        ]
        if constant:
            sdfg.add_metadata(CONSTANT_ARGUMENTS, ",".join(constant))
        if state is not None:
            from .prepared_state import DEVICE_STATE

            sdfg.add_metadata(DEVICE_STATE, ",".join(map(argument, state.inputs)))
        return sdfg

    PyTorchProgram.__init__ = __init__
    PyTorchProgram.__call__ = __call__
    PyTorchProgram.to_sdfg = to_sdfg
