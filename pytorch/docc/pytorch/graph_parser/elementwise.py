"""
GraphParser modules for parsing elementwise operations.
"""

import torch
import torch.fx

from docc.sdfg import (
    DebugInfo,
    Scalar,
    StructuredSDFGBuilder,
    Tensor,
    CMathFunction,
    TaskletCode,
    Pointer,
)

from docc.pytorch.graph_parser.utils import (
    TensorInfo,
    TensorConstant,
    TensorMetadata,
    GraphParserError,
    GraphParserModule,
    register_module,
    primitive_type_is_floating_point,
    primitive_type_is_integer,
    primitive_type_is_unsigned_integer,
    promoted_type,
)


class UnaryTensorOpParser(GraphParserModule):
    op_type: str

    def __init__(self, op_type: str) -> None:
        self.op_type: str = op_type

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
        builder.add_elementwise_unary_op(
            self.op_type,
            self_info.container(),
            self_info.sdfg_tensor_type(),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.abs.default", UnaryTensorOpParser("abs"))
register_module("aten.logical_not.default", UnaryTensorOpParser("logical_not"))
register_module("aten.sigmoid.default", UnaryTensorOpParser("sigmoid"))
register_module("aten.rsqrt.default", UnaryTensorOpParser("rsqrt"))


class NegParser(GraphParserModule):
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
        if primitive_type_is_floating_point(self_info.element_type().primitive_type):
            builder.add_elementwise_tasklet_op(
                TaskletCode.fp_neg,
                [self_info.container()],
                [self_info.sdfg_tensor_type()],
                result_info.container(),
                result_info.sdfg_tensor_type(),
                debug_info,
            )
        elif primitive_type_is_integer(self_info.element_type().primitive_type):
            builder.add_elementwise_op(
                "sub",
                "0",
                Tensor(self_info.element_type(), []),
                self_info.container(),
                self_info.sdfg_tensor_type(),
                result_info.container(),
                result_info.sdfg_tensor_type(),
                debug_info,
            )
        else:
            raise GraphParserError(
                self, node, "Neither floating point nor integer type"
            )


register_module("aten.neg.default", NegParser())


class UnaryCMathTensorOpParser(GraphParserModule):
    func: CMathFunction

    def __init__(self, func: CMathFunction) -> None:
        self.func: CMathFunction = func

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
        if primitive_type_is_integer(result_info.element_type().primitive_type):
            if (
                self.func
                not in (
                    CMathFunction.ceil,
                    CMathFunction.floor,
                    CMathFunction.trunc,
                    CMathFunction.roundeven,
                )
                or self_info.element_type().primitive_type
                != result_info.element_type().primitive_type
            ):
                raise GraphParserError(self, node, "Unsupported integer C math result")
            builder.add_copy_op(
                self_info.container(),
                self_info.sdfg_tensor_type(),
                result_info.container(),
                result_info.sdfg_tensor_type(),
                self.get_debug_info(node),
            )
            return
        self_info = self.cast_to(
            node, builder, metadata, self_info, result_info.element_type()
        )
        debug_info: DebugInfo = self.get_debug_info(node)
        builder.add_elementwise_unary_cmath_op(
            self.func,
            self_info.container(),
            self_info.sdfg_tensor_type(),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.acos.default", UnaryCMathTensorOpParser(CMathFunction.acos))
register_module("aten.acosh.default", UnaryCMathTensorOpParser(CMathFunction.acosh))
register_module("aten.asin.default", UnaryCMathTensorOpParser(CMathFunction.asin))
register_module("aten.asinh.default", UnaryCMathTensorOpParser(CMathFunction.asinh))
register_module("aten.atan.default", UnaryCMathTensorOpParser(CMathFunction.atan))
register_module("aten.atanh.default", UnaryCMathTensorOpParser(CMathFunction.atanh))
register_module("aten.cos.default", UnaryCMathTensorOpParser(CMathFunction.cos))
register_module("aten.cosh.default", UnaryCMathTensorOpParser(CMathFunction.cosh))
register_module("aten.exp.default", UnaryCMathTensorOpParser(CMathFunction.exp))
register_module("aten.exp2.default", UnaryCMathTensorOpParser(CMathFunction.exp2))
register_module("aten.expm1.default", UnaryCMathTensorOpParser(CMathFunction.expm1))
register_module("aten.log.default", UnaryCMathTensorOpParser(CMathFunction.log))
register_module("aten.log2.default", UnaryCMathTensorOpParser(CMathFunction.log2))
register_module("aten.log10.default", UnaryCMathTensorOpParser(CMathFunction.log10))
register_module("aten.log1p.default", UnaryCMathTensorOpParser(CMathFunction.log1p))
register_module("aten.sqrt.default", UnaryCMathTensorOpParser(CMathFunction.sqrt))
register_module("aten.sin.default", UnaryCMathTensorOpParser(CMathFunction.sin))
register_module("aten.sinh.default", UnaryCMathTensorOpParser(CMathFunction.sinh))
register_module("aten.tan.default", UnaryCMathTensorOpParser(CMathFunction.tan))
register_module("aten.tanh.default", UnaryCMathTensorOpParser(CMathFunction.tanh))
register_module("aten.erfc.default", UnaryCMathTensorOpParser(CMathFunction.erfc))
register_module("aten.lgamma.default", UnaryCMathTensorOpParser(CMathFunction.lgamma))
register_module("aten.ceil.default", UnaryCMathTensorOpParser(CMathFunction.ceil))
register_module("aten.floor.default", UnaryCMathTensorOpParser(CMathFunction.floor))
register_module("aten.trunc.default", UnaryCMathTensorOpParser(CMathFunction.trunc))
register_module("aten.round.default", UnaryCMathTensorOpParser(CMathFunction.roundeven))


class ErfParser(GraphParserModule):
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
        self_prim = self_info.element_type().primitive_type
        if not primitive_type_is_floating_point(self_prim):
            raise GraphParserError(
                self, node, "Expected a floating point input but got " + str(self_prim)
            )
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        result_prim = result_info.element_type().primitive_type
        if self_prim != result_prim:
            raise GraphParserError(
                self,
                node,
                f"Expected matching input and result types but got {self_prim} and {result_prim}",
            )
        debug_info: DebugInfo = self.get_debug_info(node)
        builder.add_erf(
            self_info.container(),
            self_info.sdfg_tensor_type(),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.erf.default", ErfParser())


class ElementwiseTensorOpParser(GraphParserModule):
    op_type: str

    def __init__(self, op_type: str) -> None:
        self.op_type: str = op_type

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
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        self_info_or_const: TensorInfo | TensorConstant = (
            self.get_arg_tensor_info_or_constant(
                node, metadata, 0, align_constant_type=result_info.element_type()
            )
        )
        other_info_or_const: TensorInfo | TensorConstant = (
            self.get_arg_tensor_info_or_constant(
                node, metadata, 1, align_constant_type=result_info.element_type()
            )
        )
        debug_info: DebugInfo = self.get_debug_info(node)
        # Operands of different types compute in the result's, as PyTorch promotes them.
        self_info_or_const: TensorInfo | TensorConstant = self.cast_to(
            node, builder, metadata, self_info_or_const, result_info.element_type()
        )
        other_info_or_const = self.cast_to(
            node, builder, metadata, other_info_or_const, result_info.element_type()
        )

        builder.add_elementwise_op(
            self.op_type,
            self_info_or_const.container(),
            self_info_or_const.broadcast(result_info),
            other_info_or_const.container(),
            other_info_or_const.broadcast(result_info),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.div.Tensor", ElementwiseTensorOpParser("div"))
register_module("aten.div.Scalar", ElementwiseTensorOpParser("div"))
register_module("aten.fmax.default", ElementwiseTensorOpParser("max"))
register_module("aten.fmin.default", ElementwiseTensorOpParser("min"))
register_module("aten.mul.Tensor", ElementwiseTensorOpParser("mul"))
register_module("aten.mul.Scalar", ElementwiseTensorOpParser("mul"))
register_module("aten.pow.Scalar", ElementwiseTensorOpParser("pow"))
register_module("aten.pow.Tensor_Scalar", ElementwiseTensorOpParser("pow"))
register_module("aten.pow.Tensor_Tensor", ElementwiseTensorOpParser("pow"))
# Floats take fmax and fmin, which unlike PyTorch return the other operand where one is NaN.
register_module("aten.maximum.default", ElementwiseTensorOpParser("max"))
register_module("aten.minimum.default", ElementwiseTensorOpParser("min"))


class ElementwiseTaskletOpParser(GraphParserModule):
    fp_code: TaskletCode
    int_code: TaskletCode

    def __init__(
        self,
        fp_code: TaskletCode,
        int_code: TaskletCode,
        unsigned_code: TaskletCode | None = None,
    ) -> None:
        self.fp_code: TaskletCode = fp_code
        self.int_code: TaskletCode = int_code
        self.unsigned_code: TaskletCode | None = unsigned_code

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
        if isinstance(node.args[1], float) and primitive_type_is_integer(
            self_info.element_type().primitive_type
        ):
            self_info = self.cast_to(
                node,
                builder,
                metadata,
                self_info,
                self.determine_sdfg_scalar_type(node, torch.get_default_dtype()),
            )
        other_info_or_const: TensorInfo | TensorConstant = (
            self.get_arg_tensor_info_or_constant(node, metadata, 1)
        )
        if isinstance(
            other_info_or_const, TensorConstant
        ) and primitive_type_is_floating_point(self_info.element_type().primitive_type):
            other_info_or_const = TensorConstant(
                other_info_or_const.value(),
                self.align_constant_type(
                    node, other_info_or_const, self_info.element_type()
                ),
            )
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)
        # Tensors of different types compare in their promoted type, as in PyTorch.
        if isinstance(other_info_or_const, TensorInfo):
            common: Scalar = Scalar(
                promoted_type(
                    self_info.element_type().primitive_type,
                    other_info_or_const.element_type().primitive_type,
                )
            )
            self_info = self.cast_to(node, builder, metadata, self_info, common)
            other_info_or_const = self.cast_to(
                node, builder, metadata, other_info_or_const, common
            )

        is_float = primitive_type_is_floating_point(
            self_info.element_type().primitive_type
        ) or primitive_type_is_floating_point(
            other_info_or_const.element_type().primitive_type
        )
        is_integer = primitive_type_is_integer(
            self_info.element_type().primitive_type
        ) and primitive_type_is_integer(
            other_info_or_const.element_type().primitive_type
        )
        if is_float:
            tasklet_code: TaskletCode = self.fp_code
            if not primitive_type_is_floating_point(
                self_info.element_type().primitive_type
            ):
                float_scalar: Scalar = other_info_or_const.element_type()
                intermediate_shape: list[str] = self_info.shape()
                if len(intermediate_shape) == 0:
                    intermediate_shape: list[str] = ["1"]
                intermediate_info: TensorInfo = self.create_intermediate_tensor_info(
                    node,
                    builder,
                    metadata,
                    Pointer(float_scalar),
                    Tensor(float_scalar, intermediate_shape),
                    [self_info],
                )
                builder.add_cast_op(
                    self_info.container(),
                    self_info.sdfg_tensor_type(),
                    intermediate_info.container(),
                    intermediate_info.sdfg_tensor_type(),
                    debug_info,
                )
                self_info: TensorInfo = intermediate_info
            if not primitive_type_is_floating_point(
                other_info_or_const.element_type().primitive_type
            ):
                float_scalar: Scalar = self_info.element_type()
                if isinstance(other_info_or_const, TensorConstant):
                    other_info_or_const: TensorInfo | TensorConstant = TensorConstant(
                        other_info_or_const.value(),
                        self.align_constant_type(
                            node, other_info_or_const, float_scalar
                        ),
                    )
                else:
                    intermediate_shape: list[str] = other_info_or_const.shape()
                    if len(intermediate_shape) == 0:
                        intermediate_shape: list[str] = ["1"]
                    intermediate_info: TensorInfo = (
                        self.create_intermediate_tensor_info(
                            node,
                            builder,
                            metadata,
                            Pointer(float_scalar),
                            Tensor(float_scalar, intermediate_shape),
                            [other_info_or_const],
                        )
                    )
                    builder.add_cast_op(
                        other_info_or_const.container(),
                        other_info_or_const.sdfg_tensor_type(),
                        intermediate_info.container(),
                        intermediate_info.sdfg_tensor_type(),
                        debug_info,
                    )
                    other_info_or_const: TensorInfo | TensorConstant = intermediate_info
        elif is_integer:
            tasklet_code = (
                self.unsigned_code
                if self.unsigned_code is not None
                and primitive_type_is_unsigned_integer(
                    self_info.element_type().primitive_type
                )
                else self.int_code
            )
        else:
            raise GraphParserError(
                self, node, "Unsupported primitive type for elementwise tasklet"
            )

        builder.add_elementwise_tasklet_op(
            tasklet_code,
            [self_info.container(), other_info_or_const.container()],
            [
                self_info.broadcast(result_info),
                other_info_or_const.broadcast(result_info),
            ],
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module(
    "aten.eq.Tensor", ElementwiseTaskletOpParser(TaskletCode.fp_oeq, TaskletCode.int_eq)
)
register_module(
    "aten.eq.Scalar", ElementwiseTaskletOpParser(TaskletCode.fp_oeq, TaskletCode.int_eq)
)
register_module(
    "aten.le.Tensor",
    ElementwiseTaskletOpParser(
        TaskletCode.fp_ole, TaskletCode.int_sle, TaskletCode.int_ule
    ),
)
register_module(
    "aten.le.Scalar",
    ElementwiseTaskletOpParser(
        TaskletCode.fp_ole, TaskletCode.int_sle, TaskletCode.int_ule
    ),
)
for overload in ("Tensor", "Scalar"):
    register_module(
        f"aten.ne.{overload}",
        ElementwiseTaskletOpParser(TaskletCode.fp_une, TaskletCode.int_ne),
    )
    for name, fp, signed, unsigned in (
        ("lt", TaskletCode.fp_olt, TaskletCode.int_slt, TaskletCode.int_ult),
        ("gt", TaskletCode.fp_ogt, TaskletCode.int_sgt, TaskletCode.int_ugt),
        ("ge", TaskletCode.fp_oge, TaskletCode.int_sge, TaskletCode.int_uge),
    ):
        register_module(
            f"aten.{name}.{overload}",
            ElementwiseTaskletOpParser(fp, signed, unsigned),
        )
register_module(
    "aten.bitwise_and.Tensor",
    ElementwiseTaskletOpParser(TaskletCode.int_and, TaskletCode.int_and),
)
for name, code in (("or", TaskletCode.int_or), ("xor", TaskletCode.int_xor)):
    for overload in ("Tensor", "Scalar"):
        register_module(
            f"aten.bitwise_{name}.{overload}", ElementwiseTaskletOpParser(code, code)
        )
register_module(
    "aten.bitwise_and.Scalar",
    ElementwiseTaskletOpParser(TaskletCode.int_and, TaskletCode.int_and),
)


class ElementwiseTensorOpParserWithAlpha(GraphParserModule):
    op_type: str

    def __init__(self, op_type: str) -> None:
        self.op_type: str = op_type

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
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        self_info_or_const: TensorInfo | TensorConstant = (
            self.get_arg_tensor_info_or_constant(
                node, metadata, 0, align_constant_type=result_info.element_type()
            )
        )
        debug_info: DebugInfo = self.get_debug_info(node)
        if len(node.kwargs) == 0:
            intermediate_info_or_const: TensorInfo | TensorConstant = (
                self.get_arg_tensor_info_or_constant(
                    node,
                    metadata,
                    1,
                    align_constant_type=result_info.element_type(),
                )
            )
        elif len(node.kwargs) == 1:
            other_info_or_const: TensorInfo | TensorConstant = (
                self.get_arg_tensor_info_or_constant(
                    node,
                    metadata,
                    1,
                    align_constant_type=result_info.element_type(),
                )
            )
            if not "alpha" in node.kwargs:
                raise GraphParserError(
                    self,
                    node,
                    "Only 'alpha' in kwargs is supported but got: " + str(node.kwargs),
                )
            alpha_info_or_const: TensorInfo | TensorConstant = (
                self.convert_arg_to_tensor_info_or_constant(
                    node,
                    metadata,
                    node.kwargs["alpha"],
                    align_constant_type=other_info_or_const.element_type(),
                )
            )
            intermediate_tensor: Tensor = Tensor(
                other_info_or_const.element_type(), other_info_or_const.shape()
            )
            intermediate_info_or_const: TensorInfo | TensorConstant = (
                self.create_intermediate_tensor_info(
                    node,
                    builder,
                    metadata,
                    other_info_or_const.sdfg_type(),
                    intermediate_tensor,
                    [alpha_info_or_const, other_info_or_const],
                )
            )
            builder.add_elementwise_op(
                "mul",
                alpha_info_or_const.container(),
                alpha_info_or_const.sdfg_tensor_type(),
                other_info_or_const.container(),
                other_info_or_const.sdfg_tensor_type(),
                intermediate_info_or_const.container(),
                intermediate_tensor,
                debug_info,
            )
        else:
            raise GraphParserError(
                self, node, "Unsupported number of kwargs: " + str(len(node.kwargs))
            )

        # Operands of different types compute in the result's, as PyTorch promotes them.
        self_info_or_const: TensorInfo | TensorConstant = self.cast_to(
            node, builder, metadata, self_info_or_const, result_info.element_type()
        )
        intermediate_info_or_const = self.cast_to(
            node,
            builder,
            metadata,
            intermediate_info_or_const,
            result_info.element_type(),
        )
        builder.add_elementwise_op(
            self.op_type,
            self_info_or_const.container(),
            self_info_or_const.broadcast(result_info),
            intermediate_info_or_const.container(),
            intermediate_info_or_const.broadcast(result_info),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.add.Tensor", ElementwiseTensorOpParserWithAlpha("add"))
register_module("aten.sub.Tensor", ElementwiseTensorOpParserWithAlpha("sub"))
register_module("aten.add.Scalar", ElementwiseTensorOpParserWithAlpha("add"))
register_module("aten.sub.Scalar", ElementwiseTensorOpParserWithAlpha("sub"))


class ElementwiseCMathTensorOpParser(GraphParserModule):
    func: CMathFunction

    def __init__(self, func: CMathFunction) -> None:
        self.func: CMathFunction = func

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
        other_info: TensorInfo = self.get_arg_tensor_info(node, metadata, 1)
        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)
        # Operands of different types compute in the result's, as PyTorch promotes them.
        self_info = self.cast_to(
            node, builder, metadata, self_info, result_info.element_type()
        )
        other_info = self.cast_to(
            node, builder, metadata, other_info, result_info.element_type()
        )
        builder.add_elementwise_cmath_op(
            self.func,
            self_info.container(),
            self_info.broadcast(result_info),
            other_info.container(),
            other_info.broadcast(result_info),
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module(
    "aten.atan2.default", ElementwiseCMathTensorOpParser(CMathFunction.atan2)
)
register_module(
    "aten.hypot.default", ElementwiseCMathTensorOpParser(CMathFunction.hypot)
)
register_module(
    "aten.copysign.Tensor", ElementwiseCMathTensorOpParser(CMathFunction.copysign)
)
register_module(
    "aten.nextafter.default", ElementwiseCMathTensorOpParser(CMathFunction.nextafter)
)


class IsNaNParser(GraphParserModule):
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
        primitive_type = self_info.element_type().primitive_type
        if primitive_type_is_floating_point(primitive_type):
            tasklet_code = TaskletCode.fp_uno
        elif primitive_type_is_integer(primitive_type):
            tasklet_code = TaskletCode.int_ne
        else:
            raise GraphParserError(self, node, "Unsupported element type for isnan")

        result_info: TensorInfo = self.get_result_tensor_info(node, builder, metadata)
        debug_info: DebugInfo = self.get_debug_info(node)

        builder.add_elementwise_tasklet_op(
            tasklet_code,
            [self_info.container(), self_info.container()],
            [self_info.sdfg_tensor_type(), self_info.sdfg_tensor_type()],
            result_info.container(),
            result_info.sdfg_tensor_type(),
            debug_info,
        )


register_module("aten.isnan.default", IsNaNParser())
