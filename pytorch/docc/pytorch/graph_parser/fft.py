"""
GraphParser modules for parsing Fourier transform operations.
"""

import torch
import torch.fx

from docc.sdfg import StructuredSDFGBuilder, DebugInfo

import docc.pytorch.ops  # noqa: F401 (registers torch.ops.docc.dft)
from docc.pytorch.graph_parser.utils import (
    TensorInfo,
    TensorMetadata,
    GraphParserError,
    GraphParserModule,
    get_node_target_name,
    register_module,
)


class DFTParser(GraphParserModule):
    def parse(
        self,
        node: torch.fx.Node,
        builder: StructuredSDFGBuilder,
        metadata: TensorMetadata,
    ) -> None:
        # docc::dft(Tensor x) -> Tensor, x: [..., L, 2] (real, imag) pairs
        if len(node.args) != 1 or len(node.kwargs) != 0:
            raise GraphParserError(
                self, node, "Expected exactly 1 positional argument (x)"
            )

        x_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 0)
        shape = x_info.shape()
        if len(shape) < 2 or str(shape[-1]) != "2":
            raise GraphParserError(
                self,
                node,
                "Expected shape [..., L, 2] but got: " + str(shape),
            )
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)
        builder.add_dft_op(
            x_info.container(),
            x_info.sdfg_tensor_type(),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module(get_node_target_name(torch.ops.docc.dft.default), DFTParser())
