"""
GraphParser modules for parsing indexing, slicing, joining, and mutating operations.
"""

import torch.fx
from torch.fx.node import Argument

from docc.sdfg import StructuredSDFGBuilder, DebugInfo, Tensor

from docc.pytorch.graph_parser.utils import (
    TensorName,
    TensorInfo,
    TensorMetadata,
    GraphParserError,
    GraphParserModule,
    register_module,
)


class ConcatParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) < 1 or len(node.args) > 2:
            raise GraphParserError(
                self,
                node,
                "Expected between 1 and 2 arguments but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        if not isinstance(node.args[0], list):
            raise GraphParserError(
                self,
                node,
                "First argument must be a list type but got: "
                + str(type(node.args[0])),
            )
        tensor_infos: list[TensorInfo] = []
        for arg in node.args[0]:
            tensor_info: TensorInfo = self.convert_arg_to_tensor_info(
                node, metadata, arg
            )
            if not tensor_info.has_sdfg_tensor_type():
                raise GraphParserError(
                    self,
                    node,
                    "Expected an SDFG tensor type to be present: " + str(tensor_info),
                )
            if not tensor_info.has_container():
                raise GraphParserError(
                    self,
                    node,
                    "Expected an SDFG container to be present: " + str(tensor_info),
                )
            if tensor_info.shape() != ["0"]:
                tensor_infos.append(tensor_info)

        result_info = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)

        if len(tensor_infos) == 1:
            builder.add_copy_op(
                tensor_infos[0].container(),
                tensor_infos[0].sdfg_tensor_type(),
                result_info.container(),
                result_info.sdfg_tensor_type(),
                debug_info,
            )
            return

        if len(node.args) == 2:
            if not isinstance(node.args[1], int):
                raise GraphParserError(
                    self,
                    node,
                    "Second argument must be an int type but got: "
                    + str(type(node.args[1])),
                )
            dim: int = node.args[1]
        else:
            dim: int = 0
        if dim < 0:
            dim: int = dim + len(result_info.shape())

        builder.add_concat_op(
            [tensor_info.container() for tensor_info in tensor_infos],
            [tensor_info.sdfg_tensor_type() for tensor_info in tensor_infos],
            result_info.container(),
            result_info.sdfg_tensor_type(),
            dim,
            debug_info,
        )


register_module("aten.cat.default", ConcatParser())


class TensorReshape2dParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 2:
            raise GraphParserError(
                self,
                node,
                "Expected exactly 2 arguments but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        self.create_result_view(node, builder, metadata, self_info)


register_module("aten.permute.default", TensorReshape2dParser())
register_module("aten.squeeze.dims", TensorReshape2dParser())
register_module("aten.unsqueeze.default", TensorReshape2dParser())


class WhereParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 3:
            raise GraphParserError(
                self,
                node,
                "Expected exactly 3 arguments but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        condition_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 1)
        other_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 2)
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)

        debug_info: DebugInfo = self.get_debug_info(node)
        builder.add_conditional_copy_op(
            condition_info.container(),
            condition_info.broadcast(result_info),
            self_info.container(),
            self_info.broadcast(result_info),
            other_info.container(),
            other_info.broadcast(result_info),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.where.self", WhereParser())


class SelectParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 3:
            raise GraphParserError(
                self,
                node,
                "Expected exactly 3 arguments but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        result_tensor: Tensor | None = self.get_node_sdfg_tensor(node)
        if result_tensor is None:
            raise GraphParserError(self, node, "Unable to get result SDFG tensor")

        copy: bool = (
            metadata.has_tensor(node.name)
            and metadata.tensor(node.name).has_container()
            and metadata.has_container(metadata.tensor(node.name).container())
        )
        if copy:
            result_info: TensorInfo = self.get_result_tensor_info(
                node, builder, metadata
            )
            new_result_tensor: Tensor = Tensor(
                result_tensor.element_type, result_tensor.shape
            )
            debug_info: DebugInfo = self.get_debug_info(node)
            builder.add_copy_op(
                self_info.container(),
                result_tensor,
                result_info.container(),
                new_result_tensor,
                debug_info,
            )
            result_info.set_sdfg_tensor_type(new_result_tensor)
        else:
            self.create_result_view(node, builder, metadata, self_info)


register_module("aten.select.int", SelectParser())


class IndexParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 2:
            raise GraphParserError(
                self,
                node,
                "Expected exactly 2 arguments but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        indices: Argument = node.args[1]
        if not isinstance(indices, list):
            raise GraphParserError(
                self,
                node,
                "Expected indices arg to be list type but got: " + str(type(indices)),
            )
        index_positions: list[int] = []
        index_infos: list[TensorInfo] = []
        for i in range(len(indices)):
            index: Argument = indices[i]
            if not index is None:
                index_positions.append(i)
                index_infos.append(
                    self.convert_arg_to_tensor_info(node, metadata, index)
                )
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)

        builder.add_index_op(
            result_info.container(),
            result_info.sdfg_tensor_type(),
            self_info.container(),
            self_info.sdfg_tensor_type(),
            [index_info.container() for index_info in index_infos],
            [index_info.sdfg_tensor_type() for index_info in index_infos],
            index_positions,
            debug_info,
        )


register_module("aten.index.Tensor", IndexParser())


class IndexSelectParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 3:
            raise GraphParserError(
                self, node, "Expected exactly 3 argument but got " + str(len(node.args))
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        if not isinstance(node.args[1], int):
            raise GraphParserError(
                self,
                node,
                "Expected dim arg to be int type but got: " + str(type(node.args[1])),
            )
        dim: int = node.args[1]
        indices_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 2)

        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)

        builder.add_index_op(
            result_info.container(),
            result_info.sdfg_tensor_type(),
            self_info.container(),
            self_info.sdfg_tensor_type(),
            [indices_info.container()],
            [indices_info.sdfg_tensor_type()],
            [dim],
            debug_info,
        )


register_module("aten.index_select.default", IndexSelectParser())


class ViewCopyParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 2:
            raise GraphParserError(
                self,
                node,
                "Expected exactly 2 arguments but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        size: list[str] = self.get_arg_multi_expr(node, 1)
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        if size != result_info.shape():
            raise GraphParserError(
                self, node, f"Shapes mismatch: {size} != {result_info.shape()}"
            )

        debug_info: DebugInfo = self.get_debug_info(node)
        builder.add_copy_op(
            self_info.container(),
            self_info.sdfg_tensor_type(),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.view_copy.default", ViewCopyParser())


class PermuteCopyParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 2:
            raise GraphParserError(
                self,
                node,
                "Expected exactly 2 arguments but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        if not isinstance(node.args[1], list):
            raise GraphParserError(
                self,
                node,
                "Expected dims arg to be list type but got: " + str(type(node.args[1])),
            )
        dims: list[int] = []
        for elem in node.args[1]:
            if not isinstance(elem, int):
                raise GraphParserError(
                    self,
                    node,
                    "Expected dims arg element to be int type but got: "
                    + str(type(elem)),
                )
            dims.append(elem)
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        new_shape: list[str] = []
        new_stride: list[str] = []
        for dim in dims:
            new_shape.append(self_info.shape()[dim])
            new_stride.append(self_info.strides()[dim])
        if new_shape != result_info.shape():
            raise GraphParserError(
                self, node, f"Shapes mismatch: {new_shape} != {result_info.shape()}"
            )
        new_tensor: Tensor = Tensor(
            self_info.element_type(), new_shape, new_stride, self_info.offset()
        )

        debug_info: DebugInfo = self.get_debug_info(node)
        builder.add_copy_op(
            self_info.container(),
            new_tensor,
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.permute_copy.default", PermuteCopyParser())


class SplitWithSizesParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) < 2 or len(node.args) > 3:
            raise GraphParserError(
                self,
                node,
                "Expected between 2 and 3 arguments but got: " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        split_sizes: list[str] = self.get_arg_multi_expr(node, 1)
        if len(node.args) == 3:
            dim_arg: Argument = node.args[2]
            if not isinstance(dim_arg, int):
                raise GraphParserError(
                    self,
                    node,
                    "Expected dim arg to be int type but got: " + str(type(dim_arg)),
                )
        num_results: int = len(split_sizes)

        result_tensors: tuple[Tensor | None, ...] = self.get_node_sdfg_tensors(node)
        assert len(result_tensors) == num_results
        if not metadata.is_tensor_tuple(node.name):
            raise GraphParserError(
                self,
                node,
                "Expected metadata to contain information about tensor tuple: "
                + node.name,
            )
        tensor_tuple: list[TensorName] = metadata.tensor_tuple(node.name)
        assert len(tensor_tuple) == num_results
        for i in range(num_results):
            if metadata.has_tensor(tensor_tuple[i]):
                info: TensorInfo = metadata.tensor(tensor_tuple[i])
            else:
                sdfg_tensor: Tensor | None = result_tensors[i]
                info: TensorInfo = TensorInfo(tensor_tuple[i], sdfg_tensor)
                metadata.add_tensor(tensor_tuple[i], info)
            self.create_view(node, builder, metadata, info, self_info)


register_module("aten.split_with_sizes.default", SplitWithSizesParser())


class AsStridedCopyParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) < 3 or len(node.args) > 4:
            raise GraphParserError(
                self,
                node,
                "Expected between 3 and 4 arguments but got: " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        size: list[str] = self.get_arg_multi_expr(node, 1)
        stride: list[str] = self.get_arg_multi_expr(node, 2)
        storage_offset: str = "0"
        if len(node.args) == 4:
            if not node.args[3] is None:
                storage_offset: str = self.get_arg_expr(node, 3)
        self_view_tensor: Tensor = Tensor(
            self_info.element_type(), size, stride, storage_offset
        )

        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)
        builder.add_copy_op(
            self_info.container(),
            self_view_tensor,
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.as_strided_copy.default", AsStridedCopyParser())


class DetachCopyParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 1:
            raise GraphParserError(
                self,
                node,
                "Expected exactly one argument but got " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)

        builder.add_copy_op(
            self_info.container(),
            self_info.sdfg_tensor_type(),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.detach_copy.default", DetachCopyParser())


class DiagonalParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) < 1 or len(node.args) > 4:
            raise GraphParserError(
                self,
                node,
                "Expected between 1 and 4 arguments but got: " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        if len(node.args) >= 2:
            if node.args[1] is not None:
                self.get_arg_expr(node, 1)
        if len(node.args) >= 3:
            if node.args[2] is not None:
                self.get_arg_expr(node, 2)
        if len(node.args) == 4:
            if node.args[3] is not None:
                self.get_arg_expr(node, 3)

        self.create_result_view(node, builder, metadata, self_info)


register_module("aten.diagonal.default", DiagonalParser())


class NarrowCopyParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        if len(node.args) != 4:
            raise GraphParserError(
                self,
                node,
                "Expected exactly 4 argument but got: " + str(len(node.args)),
            )
        if len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Unsupported kwargs: " + str(node.kwargs)
            )

        self_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        if not isinstance(node.args[1], int):
            raise GraphParserError(
                self,
                node,
                "Expected dim arg to be int type but got: " + str(type(node.args[1])),
            )
        dim: int = node.args[1]
        if not isinstance(node.args[2], int):
            raise GraphParserError(
                self,
                node,
                "Expected start arg to be int type but got: " + str(type(node.args[2])),
            )
        start: int = node.args[2]
        if not isinstance(node.args[3], int):
            raise GraphParserError(
                self,
                node,
                "Expected length arg to be int type but got: "
                + str(type(node.args[3])),
            )
        length: int = node.args[3]

        if dim < 0:
            dim: int = len(self_info.shape()) + dim
        if dim < 0 or dim >= len(self_info.shape()) or dim >= len(self_info.strides()):
            raise GraphParserError(
                self, node, f"Dim arg out of tensor bounds: {dim}, {self_info.shape()}"
            )
        # For now, until symbolic expressions are supported
        try:
            size: int = int(self_info.shape()[dim])
            stride: int = int(self_info.strides()[dim])
            offset: int = int(self_info.offset())
        except ValueError as ve:
            raise GraphParserError(self, node, str(ve))
        if start < 0:
            start: int = start + size

        new_shape: list[str] = self_info.shape()
        new_shape[dim] = str(length)
        new_stride: list[str] = self_info.strides()
        new_offset: str = str(offset + start)
        new_tensor: Tensor = Tensor(
            self_info.element_type(), new_shape, new_stride, new_offset
        )

        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)

        builder.add_copy_op(
            self_info.container(),
            new_tensor,
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.narrow_copy.default", NarrowCopyParser())
