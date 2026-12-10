"""
GraphParser modules for parsing PyTorch's control-flow higher-order operations.
"""

import copy
from typing import Any

import torch.fx
from torch.fx.node import map_arg

from docc.sdfg import (
    DebugInfo,
    Pointer,
    PrimitiveType,
    Scalar,
    StructuredSDFGBuilder,
    TaskletCode,
    Tensor,
)

from docc.pytorch.graph_parser.utils import (
    ContainerInfo,
    ContainerMemory,
    GraphParserError,
    GraphParserModule,
    TensorInfo,
    TensorMetadata,
    dispatch_to_module,
    register_module,
)


class _BodyBuilder:
    """The builder as a loop body's operations see it: it records the buffers they allocate, which the body frees at
    the end of each iteration."""

    def __init__(self, builder: StructuredSDFGBuilder) -> None:
        self._builder = builder
        self.allocated: list[str] = []

    def add_malloc_block(self, container: str, *args: Any, **kwargs: Any) -> Any:
        self.allocated.append(container)
        return self._builder.add_malloc_block(container, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._builder, name)


def _assign(
    builder: StructuredSDFGBuilder,
    source: str,
    source_subset: str,
    target: str,
    target_subset: str,
    debug_info: DebugInfo,
) -> None:
    """One element copied from ``source`` to ``target``, at the subsets given ("" for a scalar)."""
    block = builder.add_block(debug_info)
    tasklet = builder.add_tasklet(
        block, TaskletCode.assign, ["_in"], ["_out"], debug_info
    )
    builder.add_memlet(
        block,
        builder.add_access(block, source, debug_info),
        "void",
        tasklet,
        "_in",
        subset=source_subset,
        debug_info=debug_info,
    )
    builder.add_memlet(
        block,
        tasklet,
        "_out",
        builder.add_access(block, target, debug_info),
        "void",
        subset=target_subset,
        debug_info=debug_info,
    )


def _flat(tensor: Tensor, offset: str) -> Tensor | None:
    """``tensor``'s elements as one contiguous block at ``offset``, if it is contiguous and of a known size."""
    if not tensor.shape or not tensor.is_contiguous():
        return None
    try:
        elements = 1
        for extent in tensor.shape:
            elements *= int(extent)
    except ValueError:
        return None
    return Tensor(tensor.element_type, [str(elements)], ["1"], offset)


class ScanParser(GraphParserModule):
    """
    ``torch.ops.higher_order.scan(combine_fn, init, xs, additional_inputs)`` as a sequential loop over the leading
    dimension of ``xs``: the carries start as copies of ``init``, each iteration runs the combine function once on
    them, the iteration's slices of ``xs`` and ``additional_inputs``, and takes its first results as the next carries;
    its other results are stacked along a new leading dimension. The results are the final carries, then the stacked
    ones.
    """

    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 4 or node.kwargs:
            raise GraphParserError(
                self, node, "Expected (combine_fn, init, xs, additional_inputs)"
            )
        combine, init, xs, additional = node.args
        if (
            not isinstance(combine, torch.fx.Node)
            or combine.op != "get_attr"
            or not isinstance(combine.target, str)
        ):
            raise GraphParserError(
                self, node, "Expected the combine function as a submodule"
            )
        if (
            not isinstance(init, (list, tuple))
            or not isinstance(xs, (list, tuple))
            or not isinstance(additional, (list, tuple))
        ):
            raise GraphParserError(
                self, node, "Expected init, xs and additional_inputs as lists"
            )
        if not xs:
            raise GraphParserError(self, node, "A scan without xs has no length")
        debug_info: DebugInfo = self.get_debug_info(node)

        # The body's own copy, its nodes named apart from the program's and from other scans' bodies.
        body: torch.fx.GraphModule = copy.deepcopy(
            getattr(node.graph.owning_module, combine.target)
        )
        for body_node in body.graph.nodes:
            body_node._rename(f"{node.name}_{body_node.name}")
        placeholders = [n for n in body.graph.nodes if n.op == "placeholder"]
        (output,) = [n for n in body.graph.nodes if n.op == "output"]
        returned = output.args[0]
        if not isinstance(returned, (list, tuple)) or not all(
            isinstance(result, torch.fx.Node) for result in returned
        ):
            raise GraphParserError(
                self, node, "Expected the combine function to return tensors"
            )
        outputs: list[torch.fx.Node] = [
            result for result in returned if isinstance(result, torch.fx.Node)
        ]
        carries = len(init)
        if len(placeholders) != carries + len(xs) + len(additional):
            raise GraphParserError(
                self, node, "The combine function's inputs do not match the scan's"
            )

        results = self.get_result_tensor_infos(len(outputs), node, builder, metadata)
        for source, result in zip(init, results[:carries]):
            info: TensorInfo = self.convert_arg_to_tensor_info(node, metadata, source)
            builder.add_copy_op(
                info.container(),
                info.sdfg_tensor_type(),
                result.container(),
                result.sdfg_tensor_type(),
                debug_info,
            )

        stacked: list[TensorInfo] = [
            self.convert_arg_to_tensor_info(node, metadata, x) for x in xs
        ]
        length: str = stacked[0].shape()[0]
        if any(info.shape()[0] != length for info in stacked):
            raise GraphParserError(self, node, "The xs differ in length")
        counter: str = builder.find_new_name(f"_{node.name}_step")
        builder.add_container(counter, Scalar(PrimitiveType.Int64), False)

        def step(info: TensorInfo) -> Tensor:
            """The view of the counter's slice of a tensor stacked along its leading dimension."""
            tensor: Tensor = info.sdfg_tensor_type()
            return Tensor(
                tensor.element_type,
                list(tensor.shape[1:]),
                list(tensor.strides[1:]),
                f"({tensor.offset}) + ({counter}) * ({tensor.strides[0]})",
            )

        bound: list[tuple[TensorInfo, Tensor | None]] = [
            (result, result.sdfg_tensor_type()) for result in results[:carries]
        ]
        bound += [(info, step(info)) for info in stacked]
        bound += [
            (info, info.sdfg_tensor_type() if info.has_sdfg_tensor_type() else None)
            for info in (
                self.convert_arg_to_tensor_info(node, metadata, a) for a in additional
            )
        ]

        # Each iteration copies its slices of the xs into buffers of their own as single blocks, and its results into
        # the stacked ones, so that the body addresses no element by the counter: targets that run the body as the
        # same tasks every iteration, moving only the blocks, can.
        # Per staged position, the slice's block in the stacked tensor and its buffer.
        # A slice that is no contiguous block but that the metadata lays out contiguously is gathered into a buffer
        # of that layout instead.
        staged: dict[int, tuple[Tensor, Tensor, TensorInfo]] = {}
        for position, info in enumerate(stacked, start=carries):
            view = step(info)
            block = _flat(view, view.offset)
            if block is not None:
                target_view = Tensor(block.element_type, list(block.shape), ["1"], "0")
            else:
                meta = placeholders[position].meta.get("val")
                if (
                    not view.shape
                    or not isinstance(meta, torch.Tensor)
                    or not meta.is_contiguous()
                    or [str(s) for s in meta.shape] != [str(s) for s in view.shape]
                ):
                    continue
                block = view
                target_view = Tensor(view.element_type, list(view.shape))
            name: str = builder.find_new_name(f"_{node.name}_slice")
            local_type = Pointer(view.element_type)
            builder.add_container(name, local_type, False)
            metadata.add_container(
                name, ContainerInfo(name, local_type, ContainerMemory.UNMANAGED)
            )
            buffer = TensorInfo(name, Tensor(view.element_type, list(view.shape)), name)
            self.allocate_memory(node, builder, metadata, buffer, debug_info)
            staged[position] = (block, target_view, buffer)

        builder.begin_for(counter, "0", length, "1", debug_info)
        for position, (placeholder, (info, view)) in enumerate(
            zip(placeholders, bound)
        ):
            if position in staged:
                block, target_view, buffer = staged[position]
                builder.add_copy_op(
                    info.container(),
                    block,
                    buffer.container(),
                    target_view,
                    debug_info,
                )
                bound_info = TensorInfo(
                    placeholder.name, buffer.sdfg_tensor_type(), buffer.container()
                )
                meta = placeholder.meta.get("val")
                if isinstance(meta, torch.Tensor):
                    bound_info.set_meta_offset(str(meta.storage_offset()))
                metadata.add_tensor(placeholder.name, bound_info)
                metadata.live(buffer.container())
                continue
            if view is not None and not view.shape:
                # A zero-dimensional slice is a scalar, loaded at the start of each iteration.
                scalar: str = builder.find_new_name(placeholder.name)
                builder.add_container(scalar, view.element_type, False)
                metadata.add_container(
                    scalar,
                    ContainerInfo(scalar, view.element_type, ContainerMemory.MANAGED),
                )
                _assign(
                    builder,
                    info.container(),
                    (
                        ""
                        if isinstance(
                            metadata.container(info.container()).sdfg_type(), Scalar
                        )
                        else view.offset
                    ),
                    scalar,
                    "",
                    debug_info,
                )
                metadata.add_tensor(
                    placeholder.name,
                    TensorInfo(placeholder.name, Tensor(view.element_type, []), scalar),
                )
                metadata.live(scalar)
                continue
            bound_info = TensorInfo(placeholder.name, view, info.container())
            meta = placeholder.meta.get("val")
            if view is not None and isinstance(meta, torch.Tensor):
                # The body's views follow PyTorch's metadata, which places the placeholder at its own offset.
                if [str(s) for s in meta.stride()] != [str(s) for s in view.strides]:
                    raise GraphParserError(
                        self,
                        node,
                        f"{placeholder.name}'s strides differ from the metadata's in a scan's body",
                    )
                if str(meta.storage_offset()) != str(view.offset):
                    bound_info.set_meta_offset(str(meta.storage_offset()))
            metadata.add_tensor(placeholder.name, bound_info)
            metadata.live(info.container())

        for body_node in body.graph.nodes:
            if body_node.op in ("placeholder", "output"):
                continue
            if body_node.op != "call_function":
                raise GraphParserError(
                    self,
                    body_node,
                    f"Unsupported operation in a scan's body: {body_node.op}",
                )
            tensors = self.get_node_sdfg_tensors(body_node)
            deps: list[str] = []
            map_arg(body_node.args, lambda arg: deps.append(arg.name))
            if len(tensors) == 1:
                names = [body_node.name]
                metadata.add_tensor(
                    body_node.name, TensorInfo(body_node.name, tensors[0])
                )
            else:
                names = [f"{body_node.name}_{i}" for i in range(len(tensors))]
                for name, tensor in zip(names, tensors):
                    metadata.add_tensor(name, TensorInfo(name, tensor))
                metadata.add_tensor_tuple(body_node.name, names)
            for name in names:
                for dep in deps:
                    metadata.add_dependency(name, dep)

        local = _BodyBuilder(builder)
        for body_node in body.graph.nodes:
            if body_node.op == "call_function":
                dispatch_to_module(body_node, local, metadata)  # type: ignore[arg-type]

        for position, (result_node, result) in enumerate(zip(outputs, results)):
            value: TensorInfo = metadata.tensor(result_node.name)
            if position < carries:
                target: Tensor = result.sdfg_tensor_type()
            else:
                target = step(result)
            if not target.shape:
                _assign(
                    builder,
                    value.container(),
                    "" if not value.shape() else value.offset(),
                    result.container(),
                    (
                        ""
                        if isinstance(
                            metadata.container(result.container()).sdfg_type(), Scalar
                        )
                        else target.offset
                    ),
                    debug_info,
                )
                continue
            if value.container() == result.container() and str(
                value.sdfg_tensor_type().offset
            ) == str(target.offset):
                continue
            source_block = _flat(value.sdfg_tensor_type(), value.offset())
            target_block = _flat(target, target.offset)
            if (
                position >= carries
                and source_block is not None
                and target_block is not None
                and value.container() != result.container()
            ):
                builder.add_copy_op(
                    value.container(),
                    source_block,
                    result.container(),
                    target_block,
                    debug_info,
                )
                continue
            if value.container() == result.container():
                raise GraphParserError(
                    self,
                    node,
                    "A scan's carry is its own view, which a copy would overwrite while reading",
                )
            builder.add_copy_op(
                value.container(),
                value.sdfg_tensor_type(),
                result.container(),
                target,
                debug_info,
            )
        for container in local.allocated:
            builder.add_free_block(container, debug_info)
            metadata.container(container).set_memory(ContainerMemory.UNMANAGED)
        builder.end_for()
        for _, _, buffer in staged.values():
            builder.add_free_block(buffer.container(), debug_info)


register_module("torch.ops.higher_order.scan", ScanParser())
