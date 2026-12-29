import ast
import numpy as np
from typing import cast
from docc.sdfg import (
    Scalar,
    PrimitiveType,
    Pointer,
    DebugInfo,
    TaskletCode,
    CMathFunction,
    Tensor,
)
from docc.python.type_system import (
    FLOAT_PRIMITIVE_TYPES,
    MATMUL_TO_FLOAT_PRIMITIVE_TYPES,
    NARROW_FLOAT_PRIMITIVE_TYPES,
    element_type_from_ast_node,
    numpy_dtype_for_primitive,
    scalar_type_for_dtype,
)
from docc.python.ast_utils import get_debug_info
from docc.python.memory import ManagedMemoryHandler


def _literal_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return -node.operand.value
    return None


class NumPyHandler:
    """
    Unified handler for NumPy operations including:
    - Array creation (empty, zeros, ones, eye, etc.)
    - Elementwise operations (add, subtract, multiply, etc.)
    - Linear algebra (matmul, dot, outer, gemm)
    - Array manipulation (transpose)
    - Reductions (sum, max, min, mean, std)
    """

    def __init__(self, expression_visitor):
        self._ev = expression_visitor
        self._unique_counter = 0
        self.function_handlers = {
            "empty": self._handle_numpy_alloc,
            "empty_like": self._handle_numpy_empty_like,
            "zeros": self._handle_numpy_alloc,
            "zeros_like": self._handle_numpy_zeros_like,
            "ones": self._handle_numpy_alloc,
            "ndarray": self._handle_numpy_alloc,
            "eye": self._handle_numpy_eye,
            "add": self._handle_numpy_binary_op,
            "subtract": self._handle_numpy_binary_op,
            "multiply": self._handle_numpy_binary_op,
            "divide": self._handle_numpy_binary_op,
            "power": self._handle_numpy_binary_op,
            "exp": self._handle_numpy_unary_op,
            "abs": self._handle_numpy_unary_op,
            "absolute": self._handle_numpy_unary_op,
            "sqrt": self._handle_numpy_unary_op,
            "tanh": self._handle_numpy_unary_op,
            "sin": self._handle_numpy_unary_op,
            "cos": self._handle_numpy_unary_op,
            "tan": self._handle_numpy_unary_op,
            "log2": self._handle_numpy_unary_op,
            "exp2": self._handle_numpy_unary_op,
            "log": self._handle_numpy_unary_op,
            "log10": self._handle_numpy_unary_op,
            "log1p": self._handle_numpy_unary_op,
            "expm1": self._handle_numpy_unary_op,
            "sinh": self._handle_numpy_unary_op,
            "cosh": self._handle_numpy_unary_op,
            "arcsin": self._handle_numpy_unary_op,
            "arccos": self._handle_numpy_unary_op,
            "arctan": self._handle_numpy_unary_op,
            "arcsinh": self._handle_numpy_unary_op,
            "arccosh": self._handle_numpy_unary_op,
            "arctanh": self._handle_numpy_unary_op,
            "asin": self._handle_numpy_unary_op,
            "acos": self._handle_numpy_unary_op,
            "atan": self._handle_numpy_unary_op,
            "asinh": self._handle_numpy_unary_op,
            "acosh": self._handle_numpy_unary_op,
            "atanh": self._handle_numpy_unary_op,
            "ceil": self._handle_numpy_unary_op,
            "floor": self._handle_numpy_unary_op,
            "trunc": self._handle_numpy_unary_op,
            "rint": self._handle_numpy_unary_op,
            "hypot": self._handle_numpy_hypot,
            "cbrt": self._handle_numpy_cbrt,
            "sum": self._handle_numpy_reduce,
            "max": self._handle_numpy_reduce,
            "min": self._handle_numpy_reduce,
            "mean": self._handle_numpy_reduce,
            "std": self._handle_numpy_reduce,
            "argmax": self._handle_numpy_arg,
            "argsort": self._handle_numpy_arg,
            "any": self._handle_numpy_any,
            "all": self._handle_numpy_all,
            "matmul": self._handle_numpy_matmul,
            "dot": self._handle_numpy_matmul,
            "matvec": self._handle_numpy_matmul,
            "outer": self._handle_numpy_outer,
            "minimum": self._handle_numpy_binary_op,
            "maximum": self._handle_numpy_binary_op,
            "where": self._handle_numpy_where,
            "select": self._handle_numpy_select,
            "clip": self._handle_numpy_clip,
            "transpose": self._handle_numpy_transpose,
            "flip": self._handle_numpy_flip,
            "fliplr": self._handle_numpy_fliplr,
            "flipud": self._handle_numpy_flipud,
            "reshape": self._handle_numpy_reshape,
            "einsum": self._handle_numpy_einsum,
            "copy": self._handle_numpy_copy_func,
            "split": self._handle_numpy_split,
        }
        # Explicit NumPy scalar-type constructors used as casts, e.g.
        # np.float32(x), np.int32(arr). Each casts its single (scalar or array)
        # operand to the named dtype.
        for _dtype_name in (
            "float64",
            "float32",
            "int64",
            "int32",
            "int16",
            "int8",
            "uint64",
            "uint32",
            "uint16",
            "uint8",
            "bool_",
        ):
            self.function_handlers[_dtype_name] = self._handle_numpy_dtype_cast

    # Expose parent properties for convenience
    @property
    def tensor_table(self):
        return self._ev.tensor_table

    @property
    def builder(self):
        return self._ev.builder

    @property
    def container_table(self):
        return self._ev.container_table

    @property
    def globals_dict(self):
        return self._ev.globals_dict

    @property
    def shapes_runtime_info(self):
        return self._ev.shapes_runtime_info

    @property
    def memory_handler(self):
        """Access the memory handler owned by the parser."""
        return self._ev.memory_handler

    def _get_unique_id(self):
        return self._ev._get_unique_id()

    def _add_read(self, block, expr_str, debug_info=None):
        return self._ev._add_read(block, expr_str, debug_info)

    def _is_int(self, operand):
        return self._ev._is_int(operand)

    def visit(self, node):
        return self._ev.visit(node)

    # ========== Linear Algebra Helper Methods (from LinearAlgebraHandler) ==========

    def parse_arg(
        self, node: ast.expr
    ) -> (
        tuple[str, list[str], list[str], list[ast.AST]] | tuple[None, None, None, None]
    ):
        """Parse an array argument, returning (name, start_indices, slice_shape, indices).

        Returns None for 0-d arrays since they are scalars, not valid array operands
        for linear algebra operations.
        """
        if isinstance(node, ast.Name):
            if node.id in self.tensor_table:
                shape = self.tensor_table[node.id].shape
                # Reject 0-d arrays (scalars) - not valid for linalg ops
                if len(shape) == 0:
                    return None, None, None, None
                return node.id, [], shape, []
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id in self.tensor_table:
                name = node.value.id
                indices: list[ast.AST] = []
                if isinstance(node.slice, ast.Tuple):
                    indices = list(node.slice.elts)
                else:
                    indices = [node.slice]

                start_indices = []
                slice_shape = []

                for i, idx in enumerate(indices):
                    if isinstance(idx, ast.Slice):
                        start = "0"
                        if idx.lower:
                            start = self._ev.visit(idx.lower)
                        start_indices.append(start)

                        shapes = self.tensor_table[name].shape
                        dim_size = (
                            shapes[i] if i < len(shapes) else f"_{name}_shape_{i}"
                        )
                        stop = dim_size
                        if idx.upper:
                            stop = self._ev.visit(idx.upper)

                        size = f"({stop} - {start})"
                        slice_shape.append(size)
                    else:
                        if isinstance(idx, ast.Name) and idx.id in self.tensor_table:
                            # This is an array index (gather operation)
                            return None, None, None, None
                        val = cast(str, self._ev.visit(idx))
                        start_indices.append(val)

                # Missing trailing indices select whole dimensions, as in NumPy: W[e] is W[e, :, :].
                shapes = self.tensor_table[name].shape
                for dim_size in shapes[len(indices) :]:
                    start_indices.append("0")
                    slice_shape.append(dim_size)
                    indices.append(ast.Slice())

                return name, start_indices, slice_shape, indices

        return None, None, None, None

    def flatten_subset(self, name, start_indices):
        """Convert multi-dimensional start indices to a flattened linear offset."""
        if not start_indices:
            return []
        info = self.tensor_table[name]
        shapes = info.shape
        ndim = len(info.shape)

        if len(start_indices) != ndim:
            return start_indices

        strides = []
        current_stride = "1"
        strides.append(current_stride)
        for i in range(ndim - 1, 0, -1):
            dim_size = shapes[i]
            if current_stride == "1":
                current_stride = str(dim_size)
            else:
                current_stride = f"({current_stride} * {dim_size})"
            strides.append(current_stride)
        strides = list(reversed(strides))

        offset = "0"
        for i in range(ndim):
            idx = start_indices[i]
            stride = strides[i]
            term = f"({idx} * {stride})" if stride != "1" else idx
            if offset == "0":
                offset = term
            else:
                offset = f"({offset} + {term})"

        return [offset]

    def is_gemm(self, node):
        """Check if a node represents a GEMM operation (matrix multiplication)."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "dot":
                return True
            if isinstance(node.func, ast.Name) and node.func.id == "dot":
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == "matmul":
                return True
            if isinstance(node.func, ast.Name) and node.func.id == "matmul":
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.is_gemm(node.left) or self.is_gemm(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return self.is_gemm(node.left) or self.is_gemm(node.right)
        return False

    def _is_stride_1(self, name, indices):
        """Check if the sliced dimension has stride 1 (contiguous access)."""
        if name not in self.tensor_table:
            return True
        info = self.tensor_table[name]
        ndim = len(info.shape)

        if not indices:
            return True

        sliced_dim = -1
        for i, idx in enumerate(indices):
            if isinstance(idx, ast.Slice):
                sliced_dim = i
                break

        if sliced_dim == -1:
            if len(indices) < ndim:
                sliced_dim = ndim - 1
            else:
                return True

        return sliced_dim == ndim - 1

    def _is_target(self, node, target_name):
        """Check if node refers to the target."""
        if isinstance(target_name, ast.AST):
            return self._ev.visit(node) == self._ev.visit(target_name)

        if isinstance(node, ast.Name) and node.id == target_name:
            return True
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id == target_name:
                return True
        return False

    def _is_dot_call(self, node):
        """Check if node is a dot product call."""
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "dot":
                return True
            if isinstance(node.func, ast.Name) and node.func.id == "dot":
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return True
        return False

    def handle_gemm(self, target, value_node):
        """Handle GEMM (General Matrix Multiply) operations: C = alpha * A @ B + beta * C."""

        def static_scaling(node):
            if not isinstance(node, ast.BinOp):
                return True
            if isinstance(node.op, ast.Mult):
                for factor, operand in (
                    (node.left, node.right),
                    (node.right, node.left),
                ):
                    try:
                        value = ast.literal_eval(factor)
                    except (ValueError, TypeError):
                        continue
                    if type(value) in (int, float) and value != 0:
                        return static_scaling(operand)
                return False
            if isinstance(node.op, (ast.Add, ast.MatMult)):
                return static_scaling(node.left) and static_scaling(node.right)
            return True

        # BLAS skips operands for zero coefficients; NumPy multiplication still reads them.
        # Keep dynamic or zero scaling explicit rather than absorbing it into alpha/beta.
        if not static_scaling(value_node):
            return False

        target_name = None
        target_subset = []

        if isinstance(target, str):
            target_name = target
        elif isinstance(target, ast.Name):
            target_name = target.id
        elif isinstance(target, ast.Subscript):
            if isinstance(target.value, ast.Name):
                res = self.parse_arg(target)
                if res[0]:
                    target_name = res[0]
                    target_subset = self.flatten_subset(target_name, res[1])
                else:
                    target_name = target.value.id

        if not target_name or target_name not in self.tensor_table:
            return False

        alpha = "1.0"
        beta = "0.0"
        A = None
        B = None

        def extract_factor(node):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                operand = None
                if self.is_gemm(node.left):
                    operand, other = node.left, node.right
                elif self.is_gemm(node.right):
                    operand, other = node.right, node.left
                elif self.parse_arg(node.left)[0]:
                    operand, other = node.left, node.right
                elif self.parse_arg(node.right)[0]:
                    operand, other = node.right, node.left
                if operand is not None:
                    factor = self._ev.visit(other)
                    if (
                        factor not in self.tensor_table
                        or not self.tensor_table[factor].shape
                    ):
                        return operand, factor
                    # An array factor multiplies elementwise rather than as alpha.
                    product = self.handle_array_binary_op(
                        "mul", self._ev.visit(operand), factor
                    )
                    return ast.Name(id=product), "1.0"
            return node, "1.0"

        def parse_term(node):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                l, l_f = extract_factor(node.left)
                r, r_f = extract_factor(node.right)
                f = "1.0"
                if l_f != "1.0":
                    f = l_f
                if r_f != "1.0":
                    if f == "1.0":
                        f = r_f
                    else:
                        f = f"({f} * {r_f})"
                return l, r, f

            if isinstance(node, ast.Call):
                is_gemm_call = False
                if isinstance(node.func, ast.Attribute) and node.func.attr in [
                    "dot",
                    "matmul",
                ]:
                    is_gemm_call = True
                if isinstance(node.func, ast.Name) and node.func.id in [
                    "dot",
                    "matmul",
                ]:
                    is_gemm_call = True

                if is_gemm_call and len(node.args) == 2:
                    return node.args[0], node.args[1], "1.0"

            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                l, r, a = parse_term(node.left)
                if l:
                    return l, r, self._ev.visit(node.right)
                l, r, a = parse_term(node.right)
                if l:
                    return l, r, self._ev.visit(node.left)

            return None, None, None

        def is_product(node):
            """Whether parse_term finds a matrix product in node."""
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                return True
            if isinstance(node, ast.Call) and len(node.args) == 2:
                func = node.func
                if isinstance(func, ast.Attribute):
                    return func.attr in ["dot", "matmul"]
                return isinstance(func, ast.Name) and func.id in ["dot", "matmul"]
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                return is_product(node.left) or is_product(node.right)
            return False

        def target_term(node):
            """Whether node is the target or a multiple of it, and that multiple's factor (None for 1)."""
            if self._is_target(node, target_name):
                return True, None
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                if self._is_target(node.left, target_name):
                    return True, node.right
                if self._is_target(node.right, target_name):
                    return True, node.left
            return False, None

        if isinstance(value_node, ast.BinOp) and isinstance(value_node.op, ast.Add):
            # Only a product plus a multiple of the target is a GEMM; any other sum adds its terms elementwise.
            for term, other in (
                (value_node.left, value_node.right),
                (value_node.right, value_node.left),
            ):
                is_target, factor = target_term(other)
                if not is_target or not is_product(term):
                    continue
                l, r, a = parse_term(term)
                if l:
                    A = l
                    B = r
                    alpha = a
                    beta = "1.0" if factor is None else self._ev.visit(factor)
                    break
        else:
            l, r, a = parse_term(value_node)
            if l:
                A = l
                B = r
                alpha = a

        if A is None or B is None:
            return False

        def get_name_and_trans(node):
            if isinstance(node, ast.Attribute) and node.attr == "T":
                return node.value, True
            return node, False

        A_node, trans_a = get_name_and_trans(A)
        B_node, trans_b = get_name_and_trans(B)

        if self.is_gemm(A_node):
            tmp_name = self._ev.visit(A_node)
            A_node = ast.Name(id=tmp_name)

        if self.is_gemm(B_node):
            tmp_name = self._ev.visit(B_node)
            B_node = ast.Name(id=tmp_name)

        res_a = self.parse_arg(A_node)
        res_b = self.parse_arg(B_node)

        if res_a[0] is None or res_b[0] is None:
            return False

        A_name, subset_a, shape_a, indices_a = res_a
        B_name, subset_b, shape_b, indices_b = res_b

        def transposed_view(name, subset, shape):
            """Whether a whole 2-D operand is a view whose strides transpose row-major storage, like `x.T`."""
            if subset or len(shape) != 2 or name not in self.tensor_table:
                return False
            strides = getattr(self.tensor_table[name], "strides", None)
            return bool(strides) and (
                not self._strides_equal(strides, self._compute_strides(shape, "C"))
                and self._strides_equal(strides, self._compute_strides(shape, "F"))
            )

        # The GEMM reads such a view as its row-major storage, transposed.
        stored_ld = {}
        if transposed_view(A_name, subset_a, shape_a):
            trans_a = not trans_a
            shape_a = list(reversed(shape_a))
            stored_ld[A_name] = str(shape_a[-1])
        if transposed_view(B_name, subset_b, shape_b):
            trans_b = not trans_b
            shape_b = list(reversed(shape_b))
            stored_ld[B_name] = str(shape_b[-1])

        flat_subset_a = self.flatten_subset(A_name, subset_a)
        flat_subset_b = self.flatten_subset(B_name, subset_b)

        def get_ndim(name):
            if name not in self.tensor_table:
                return 1
            return len(self.tensor_table[name].shape)

        if len(shape_a) == 2:
            if not trans_a:
                m = shape_a[0]
                k = shape_a[1]
            else:
                m = shape_a[1]
                k = shape_a[0]
        else:
            m = "1"
            k = shape_a[0]
            if self._is_stride_1(A_name, indices_a):
                if get_ndim(A_name) == 1:
                    trans_a = True
                else:
                    trans_a = False
            else:
                trans_a = True

        if len(shape_b) == 2:
            if not trans_b:
                n = shape_b[1]
            else:
                n = shape_b[0]
        else:
            n = "1"
            if self._is_stride_1(B_name, indices_b):
                if get_ndim(B_name) == 1:
                    trans_b = False
                else:
                    trans_b = True
            else:
                trans_b = False

        def get_ld(name):
            if name in stored_ld:
                return stored_ld[name]
            if name not in self.tensor_table:
                return ""
            shapes = self.tensor_table[name].shape
            if len(shapes) >= 2:
                return str(shapes[-1])
            return "1"

        lda = get_ld(A_name)
        ldb = get_ld(B_name)

        ldc = ""
        if target_name:
            if get_ndim(target_name) == 1 and m == "1":
                ldc = n
            else:
                ldc = get_ld(target_name)

        self.builder.add_gemm(
            A_name,
            B_name,
            target_name,
            alpha,
            beta,
            m,
            n,
            k,
            trans_a,
            trans_b,
            flat_subset_a,
            flat_subset_b,
            target_subset,
            lda,
            ldb,
            ldc,
        )
        return True

    def handle_dot(self, target, value_node):
        """Handle dot product operations for 1D vectors."""
        dot_node = None
        is_accumulate = False

        if self._is_dot_call(value_node):
            dot_node = value_node
        elif isinstance(value_node, ast.BinOp) and isinstance(value_node.op, ast.Add):
            if self._is_dot_call(value_node.left):
                dot_node = value_node.left
                if self._is_target(value_node.right, target):
                    is_accumulate = True
            elif self._is_dot_call(value_node.right):
                dot_node = value_node.right
                if self._is_target(value_node.left, target):
                    is_accumulate = True

        if not dot_node:
            return False

        arg0 = None
        arg1 = None

        if isinstance(dot_node, ast.Call):
            args = dot_node.args
            if len(args) != 2:
                return False
            arg0 = args[0]
            arg1 = args[1]
        elif isinstance(dot_node, ast.BinOp) and isinstance(dot_node.op, ast.MatMult):
            arg0 = dot_node.left
            arg1 = dot_node.right

        if arg0 is None or arg1 is None:
            return False
        res_a = self.parse_arg(arg0)
        res_b = self.parse_arg(arg1)
        if res_a[0] is None or res_b[0] is None:
            return False

        name_a, subset_a, shape_a, indices_a = res_a
        name_b, subset_b, shape_b, indices_b = res_b

        if len(shape_a) != 1 or len(shape_b) != 1:
            return False

        # The BLAS dot computes in its operands' precision, as NumPy does for two
        # arrays of one float type; other operands take the generic lowering.
        element = self._ev._element_type(name_a)
        if (
            element.primitive_type not in (PrimitiveType.Float, PrimitiveType.Double)
            or self._ev._element_type(name_b).primitive_type != element.primitive_type
        ):
            return False

        n = shape_a[0]

        def get_stride(name, indices):
            info = self.tensor_table[name]
            shapes = info.shape
            ndim = len(shapes)

            # Determine which dimension is being iterated over (the 1D axis).
            sliced_dim = -1
            for i, idx in enumerate(indices):
                if isinstance(idx, ast.Slice):
                    sliced_dim = i
                    break
            if sliced_dim == -1:
                # Whole-array 1D operand: iterate over dimension 0.
                sliced_dim = 0

            # Prefer the tensor's actual strides so that views (e.g. np.flip,
            # np.transpose) with non-contiguous / negative strides are honored.
            strides = getattr(info, "strides", None)
            if strides and sliced_dim < len(strides):
                return str(strides[sliced_dim])

            # Fallback: contiguous row-major stride.
            stride = "1"
            for i in range(sliced_dim + 1, ndim):
                dim_size = shapes[i] if i < len(shapes) else f"_{name}_shape_{i}"
                if stride == "1":
                    stride = str(dim_size)
                else:
                    stride = f"({stride} * {dim_size})"
            return stride

        def add_view_offset(name, flat_subset):
            # Add the tensor's base offset (encodes the start element of views
            # such as np.flip) to the flattened start-index offset.
            info = self.tensor_table[name]
            offset = getattr(info, "offset", "0") or "0"
            if str(offset) in ("0", ""):
                return flat_subset
            if flat_subset:
                return [f"({flat_subset[0]} + {offset})"]
            return [str(offset)]

        incx = get_stride(name_a, indices_a)
        incy = get_stride(name_b, indices_b)

        flat_subset_a = add_view_offset(name_a, self.flatten_subset(name_a, subset_a))
        flat_subset_b = add_view_offset(name_b, self.flatten_subset(name_b, subset_b))

        tmp_res = f"_dot_res_{self._get_unique_id()}"
        self.builder.add_container(tmp_res, Scalar(element.primitive_type), False)
        block = self.builder.add_block()
        constant = self.builder.add_constant(
            block, "0.0", Scalar(element.primitive_type)
        )
        tasklet = self.builder.add_tasklet(block, TaskletCode.assign, ["_in"], ["_out"])
        self.builder.add_memlet(
            block, constant, "", tasklet, "_in", "", Scalar(element.primitive_type)
        )
        access = self.builder.add_access(block, tmp_res)
        self.builder.add_memlet(
            block, tasklet, "_out", access, "", "", Scalar(element.primitive_type)
        )

        self.container_table[tmp_res] = Scalar(element.primitive_type)

        self.builder.add_dot(
            name_a, name_b, tmp_res, n, incx, incy, flat_subset_a, flat_subset_b
        )

        target_str = target if isinstance(target, str) else self._ev.visit(target)

        if not self.builder.exists(target_str):
            self.builder.add_container(
                target_str, Scalar(element.primitive_type), False
            )
            self.container_table[target_str] = Scalar(element.primitive_type)

        if is_accumulate:
            self.builder.add_assignment(target_str, f"{target_str} + {tmp_res}")
        else:
            self.builder.add_assignment(target_str, tmp_res)

        return True

    def is_outer(self, node):
        """Check if a node represents an outer *product* operation.

        Only ``np.outer(...)`` and ``np.multiply.outer(...)`` are genuine outer
        products that can be lowered to a GEMM. Other ufunc outers such as
        ``np.add.outer`` or ``np.subtract.outer`` are element-wise outer
        operations and must not take this (multiplication) path.
        """
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "outer":
                # np.<ufunc>.outer(...): func.value is the Attribute naming the
                # ufunc (e.g. "add", "multiply"). Only multiplication is a true
                # outer product.
                if isinstance(node.func.value, ast.Attribute):
                    return node.func.value.attr == "multiply"
                # np.outer(...): func.value is the module name (Name).
                return True
            if isinstance(node.func, ast.Name) and node.func.id == "outer":
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.is_outer(node.left) or self.is_outer(node.right)
        return False

    def handle_outer(self, target, value_node):
        """Handle outer product operations."""
        target_name = None
        target_subset = []

        if isinstance(target, str):
            target_name = target
        elif isinstance(target, ast.Name):
            target_name = target.id
        elif isinstance(target, ast.Subscript):
            res = self.parse_arg(target)
            if res[0]:
                target_name = res[0]
                target_subset = self.flatten_subset(target_name, res[1])
            else:
                if isinstance(target.value, ast.Name):
                    target_name = target.value.id

        if not target_name:
            return False

        outer_calls = []
        target_found = False
        terms = []

        def collect_terms(node):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                collect_terms(node.left)
                collect_terms(node.right)
            else:
                terms.append(node)

        collect_terms(value_node)

        for term in terms:
            if self._is_target(term, target_name):
                target_found = True
            elif self.is_outer(term):
                if len(term.args) != 2:
                    return False
                outer_calls.append(term)
            else:
                return False

        if not outer_calls:
            return False

        parsed_outers = []
        for outer_node in outer_calls:
            arg0 = outer_node.args[0]
            arg1 = outer_node.args[1]

            res_a = self.parse_arg(arg0)
            res_b = self.parse_arg(arg1)

            if not res_a[0] or not res_b[0]:
                return False

            parsed_outers.append((res_a, res_b))

        if all(
            not subset and len(shape) == 1
            for operands in parsed_outers
            for _, subset, shape, _ in operands
        ):
            # Keep expression order when lowering outer products as elementwise multiplies.
            return False

        alpha = "1.0"
        beta = "1.0" if target_found else "0.0"

        def get_flattened_size(name, indices, shapes):
            size_expr = "1"
            for s in shapes:
                if size_expr == "1":
                    size_expr = str(s)
                else:
                    size_expr = f"({size_expr} * {str(s)})"
            return size_expr

        def get_ld_2d(name):
            if name in self.tensor_table:
                shapes = self.tensor_table[name].shape
                if len(shapes) >= 2:
                    return str(shapes[1])
            return "1"

        ldc = get_ld_2d(target_name)

        for res_a, res_b in parsed_outers:
            name_a, subset_a, shape_a, indices_a = res_a
            name_b, subset_b, shape_b, indices_b = res_b

            m = get_flattened_size(name_a, indices_a, shape_a)
            n = get_flattened_size(name_b, indices_b, shape_b)
            k = "1"

            trans_a = False
            trans_b = True

            flat_subset_a = self.flatten_subset(name_a, subset_a)
            flat_subset_b = self.flatten_subset(name_b, subset_b)

            lda = "1"
            ldb = "1"

            self.builder.add_gemm(
                name_a,
                name_b,
                target_name,
                alpha,
                beta,
                m,
                n,
                k,
                trans_a,
                trans_b,
                flat_subset_a,
                flat_subset_b,
                target_subset,
                lda,
                ldb,
                ldc,
            )
            beta = "1.0"

        return True

    # ========== Transpose Operations ==========

    def _parse_perm(self, node):
        """Parse a permutation list or tuple from an AST node."""
        if isinstance(node, (ast.List, ast.Tuple)):
            res = []
            for elt in node.elts:
                val = self._ev.visit(elt)
                res.append(int(val))
            return res
        return []

    def is_transpose(self, node):
        """Check if a node represents a transpose operation."""
        # Case 1: np.transpose(arr, ...)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "transpose":
                return True
            if isinstance(node.func, ast.Name) and node.func.id == "transpose":
                return True

        # Case 2: arr.T
        if isinstance(node, ast.Attribute) and node.attr == "T":
            return True

        return False

    def handle_transpose(self, target, value_node):
        """Handle transpose operations including .T and np.transpose()."""
        if not self.is_transpose(value_node):
            return False

        input_node = None
        perm = []

        if isinstance(value_node, ast.Attribute) and value_node.attr == "T":
            input_node = value_node.value
            perm = []  # Empty means reverse

        elif isinstance(value_node, ast.Call):
            args = value_node.args
            keywords = value_node.keywords

            is_numpy_func = False
            if isinstance(value_node.func, ast.Attribute):
                caller = ""
                if isinstance(value_node.func.value, ast.Name):
                    caller = value_node.func.value.id
                if caller in ["np", "numpy"]:
                    is_numpy_func = True
            elif isinstance(value_node.func, ast.Name):
                is_numpy_func = True

            if is_numpy_func:
                if len(args) < 1:
                    return False
                input_node = args[0]
                if len(args) > 1:
                    perm = self._parse_perm(args[1])
                for kw in keywords:
                    if kw.arg == "axes":
                        perm = self._parse_perm(kw.value)
            else:
                if isinstance(value_node.func, ast.Attribute):
                    input_node = value_node.func.value
                else:
                    return False
                if len(args) > 0:
                    perm = self._parse_perm(args[0])
                for kw in keywords:
                    if kw.arg == "axes":
                        perm = self._parse_perm(kw.value)

        input_name = self._ev.visit(input_node)
        if input_name not in self.tensor_table:
            return False

        in_info = self.tensor_table[input_name]
        in_shape = in_info.shape
        in_strings = [str(s) for s in in_shape]

        if not perm:
            perm = list(range(len(in_shape)))[::-1]

        out_shape = [in_strings[p] for p in perm]

        # Get input strides and check if input is contiguous
        in_strides = (
            in_info.strides if hasattr(in_info, "strides") and in_info.strides else None
        )
        if in_strides is None:
            in_strides = self._compute_strides(in_shape, "C")

        if self._is_contiguous(in_shape, in_strides):
            # For contiguous inputs, output strides are permuted input strides
            out_strides = [in_strides[p] for p in perm]
        else:
            # For non-contiguous inputs, output is C-order for the new shape
            out_strides = self._compute_strides(out_shape, "C")

        target_name = ""
        if isinstance(target, ast.Name):
            target_name = target.id
        elif isinstance(target, str):
            target_name = target

        dtype = Scalar(PrimitiveType.Double)
        if input_name in self.container_table:
            input_type = self.container_table[input_name]
            if isinstance(input_type, Pointer):
                dtype = input_type.pointee_type
            else:
                dtype = input_type
        if not isinstance(dtype, Scalar):
            raise TypeError("Array view element type must be scalar")

        ptr_type = Pointer(dtype)

        # Create target container if it doesn't exist
        if not self.builder.exists(target_name):
            self.builder.add_container(target_name, ptr_type, False)
            self.container_table[target_name] = ptr_type
        self.tensor_table[target_name] = Tensor(dtype, out_shape, out_strides)

        # Create reference memlet to alias the source array (view, not copy)
        block = self.builder.add_block()
        t_src = self.builder.add_access(block, input_name)
        t_dst = self.builder.add_access(block, target_name)
        self.builder.add_reference_memlet(block, t_src, t_dst, "0", ptr_type)

        return True

    def handle_transpose_expr(self, node):
        """Handle .T attribute access in expressions, returning a temp array name."""
        if not isinstance(node, ast.Attribute) or node.attr != "T":
            return None

        input_name = self._ev.visit(node.value)
        if input_name not in self.tensor_table:
            return None

        in_info = self.tensor_table[input_name]
        in_shape = in_info.shape
        perm = list(range(len(in_shape)))[::-1]

        return self._create_transpose_view(input_name, perm)

    def _handle_numpy_transpose(self, node, func_name):
        """Handle np.transpose(arr, axes=...) function call."""
        if len(node.args) < 1:
            raise ValueError("np.transpose requires at least one argument")

        input_node = node.args[0]
        input_name = self.visit(input_node)

        if input_name not in self.tensor_table:
            raise ValueError(f"Array {input_name} not found in tensor_table")

        in_info = self.tensor_table[input_name]
        in_shape = in_info.shape

        perm = []
        if len(node.args) > 1:
            perm = self._parse_perm(node.args[1])
        for kw in node.keywords:
            if kw.arg == "axes":
                perm = self._parse_perm(kw.value)

        if not perm:
            perm = list(range(len(in_shape)))[::-1]

        return self._create_transpose_view(input_name, perm)

    def _create_transpose_view(self, input_name, perm):
        in_info = self.tensor_table[input_name]
        in_shape = in_info.shape
        in_strings = [str(s) for s in in_shape]

        # Compute output shape by permuting
        out_shape = [in_strings[p] for p in perm]

        # Get input strides and check if input is contiguous
        in_strides = (
            in_info.strides if hasattr(in_info, "strides") and in_info.strides else None
        )
        if in_strides is None:
            in_strides = self._compute_strides(in_shape, "C")

        # Always permute input strides (works for both contiguous and view inputs)
        out_strides = [in_strides[p] for p in perm]

        # Inherit offset from input tensor (for chained views like flip->transpose)
        in_offset = getattr(in_info, "offset", "0") or "0"

        # Create new pointer container
        tmp_name = f"_tmp_{self._get_unique_id()}"
        ptr_type = Pointer(in_info.element_type)
        self.builder.add_container(tmp_name, ptr_type, False)
        self.container_table[tmp_name] = ptr_type

        # Register tensor with permuted shape, strides, and inherited offset
        self.tensor_table[tmp_name] = Tensor(
            in_info.element_type, out_shape, out_strides, in_offset
        )

        # Create reference memlet to alias the source array
        block = self.builder.add_block()
        t_src = self.builder.add_access(block, input_name)
        t_dst = self.builder.add_access(block, tmp_name)
        self.builder.add_reference_memlet(block, t_src, t_dst, "0", ptr_type)

        return tmp_name

    def _handle_numpy_flip(self, node, func_name):
        """Handle np.flip(arr, axis=None) - flip array along specified axis.

        Uses negative strides and offset to create a view without copying.
        """
        if len(node.args) < 1:
            raise ValueError("np.flip requires at least one argument")

        input_name = self.visit(node.args[0])
        if input_name not in self.tensor_table:
            raise ValueError(f"Array {input_name} not found in tensor_table")

        in_info = self.tensor_table[input_name]
        in_shape = in_info.shape
        ndim = len(in_shape)

        # Parse axis argument
        axis = None
        if len(node.args) > 1:
            axis = _literal_int(node.args[1])
        for kw in node.keywords:
            if kw.arg == "axis":
                axis = _literal_int(kw.value)

        # Determine which axes to flip
        if axis is None:
            # Flip all axes
            axes_to_flip = list(range(ndim))
        else:
            if axis < 0:
                axis = ndim + axis
            axes_to_flip = [axis]

        return self._create_flip_view(input_name, axes_to_flip)

    def _handle_numpy_fliplr(self, node, func_name):
        """Handle np.fliplr(arr) - flip array left-right (axis=1)."""
        if len(node.args) < 1:
            raise ValueError("np.fliplr requires one argument")

        input_name = self.visit(node.args[0])
        if input_name not in self.tensor_table:
            raise ValueError(f"Array {input_name} not found in tensor_table")

        in_info = self.tensor_table[input_name]
        if len(in_info.shape) < 2:
            raise ValueError("np.fliplr requires array with ndim >= 2")

        return self._create_flip_view(input_name, [1])

    def _handle_numpy_flipud(self, node, func_name):
        """Handle np.flipud(arr) - flip array up-down (axis=0)."""
        if len(node.args) < 1:
            raise ValueError("np.flipud requires one argument")

        input_name = self.visit(node.args[0])
        if input_name not in self.tensor_table:
            raise ValueError(f"Array {input_name} not found in tensor_table")

        return self._create_flip_view(input_name, [0])

    def _create_flip_view(self, input_name, axes_to_flip):
        """Create a flipped view of an array using Tensor.flip().

        Uses the Tensor type's flip() method which computes the correct
        negative strides and offset adjustment.
        """
        in_tensor = self.tensor_table[input_name]

        # Apply flip for each axis
        flipped_tensor = in_tensor
        for axis in axes_to_flip:
            flipped_tensor = flipped_tensor.flip(axis)

        # Create new pointer container pointing to same data
        tmp_name = f"_tmp_{self._get_unique_id()}"
        ptr_type = Pointer(in_tensor.element_type)
        self.builder.add_container(tmp_name, ptr_type, False)
        self.container_table[tmp_name] = ptr_type

        # Store the flipped tensor with its offset in tensor_table
        self.tensor_table[tmp_name] = flipped_tensor

        # Create reference memlet (offset is handled by tensor's offset property)
        block = self.builder.add_block()
        t_src = self.builder.add_access(block, input_name)
        t_dst = self.builder.add_access(block, tmp_name)
        self.builder.add_reference_memlet(block, t_src, t_dst, "0", ptr_type)

        return tmp_name

    def _handle_numpy_reshape(self, node, func_name):
        """Handle np.reshape(arr, newshape) - reshape array without copying.

        Only works for contiguous arrays; creates a view with new shape/strides.
        """
        if len(node.args) < 2:
            raise ValueError("np.reshape requires array and new shape")

        input_name = self.visit(node.args[0])
        if input_name not in self.tensor_table:
            raise ValueError(f"Array {input_name} not found in tensor_table")

        in_info = self.tensor_table[input_name]
        in_shape = in_info.shape

        # Parse new shape
        new_shape = self._parse_shape(node.args[1])

        # Get input strides
        in_strides = (
            in_info.strides if hasattr(in_info, "strides") and in_info.strides else None
        )
        if in_strides is None:
            in_strides = self._compute_strides(in_shape, "C")

        # Check if input is contiguous (C or F order)
        c_contig = self._is_contiguous(in_shape, in_strides)
        f_contig = self._is_contiguous_f(in_shape, in_strides)

        if c_contig:
            out_strides = self._compute_strides(new_shape, "C")
        elif f_contig:
            out_strides = self._compute_strides(new_shape, "F")
        else:
            # Non-contiguous array cannot be reshaped without copy
            raise NotImplementedError(
                "np.reshape on non-contiguous array not supported (would require copy)"
            )

        # Create new pointer container
        tmp_name = f"_tmp_{self._get_unique_id()}"
        ptr_type = Pointer(in_info.element_type)
        self.builder.add_container(tmp_name, ptr_type, False)
        self.container_table[tmp_name] = ptr_type

        # Register tensor with new shape and computed strides
        self.tensor_table[tmp_name] = Tensor(
            in_info.element_type, new_shape, out_strides
        )

        # Create reference memlet to alias the source array (view, no copy)
        block = self.builder.add_block()
        t_src = self.builder.add_access(block, input_name)
        t_dst = self.builder.add_access(block, tmp_name)
        self.builder.add_reference_memlet(block, t_src, t_dst, "0", ptr_type)

        return tmp_name

    def _handle_numpy_split(self, node, func_name):
        """Handle np.split(ary, sections, axis=0) -> list of sub-array views.

        Only the "integer number of equal sections" form is supported (which is
        what pylulesh uses, e.g. ``np.split(x[:, idx], 6, axis=1)``). Each
        section is produced as a strided slice view along ``axis`` (no copy),
        keeping the split dimension (matching NumPy semantics). Splitting at an
        explicit list of indices, a non-constant number of sections, a
        non-constant axis, or an axis length not evenly divisible by the number
        of sections is not supported and raises clearly.
        """
        if len(node.args) < 2:
            raise NotImplementedError(
                "np.split requires (array, sections[, axis]) arguments"
            )

        def _const_int(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, int):
                return n.value
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                inner = _const_int(n.operand)
                return None if inner is None else -inner
            return None

        # Parse the number of sections (must be a constant integer).
        sections = _const_int(node.args[1])
        if sections is None:
            raise NotImplementedError(
                "np.split is only supported with a constant integer number of "
                "equal sections (splitting at an explicit list of indices is "
                "not supported)"
            )
        if sections <= 0:
            raise NotImplementedError("np.split: number of sections must be positive")

        # Parse the axis (positional 3rd arg or `axis=` keyword), default 0.
        axis_node = node.args[2] if len(node.args) >= 3 else None
        for kw in node.keywords:
            if kw.arg == "axis":
                axis_node = kw.value
            else:
                raise NotImplementedError(
                    f"np.split keyword argument '{kw.arg}' is not supported"
                )
        axis = 0
        if axis_node is not None:
            axis = _const_int(axis_node)
            if axis is None:
                raise NotImplementedError("np.split axis must be a constant integer")

        # Materialize the array operand once, then slice it repeatedly.
        ary_name = self.visit(node.args[0])
        if ary_name not in self.tensor_table:
            raise NotImplementedError("np.split argument must be an array")
        tensor = self.tensor_table[ary_name]
        shape = tensor.shape
        ndim = len(shape)
        if axis < 0:
            axis += ndim
        if axis < 0 or axis >= ndim:
            raise NotImplementedError(
                f"np.split axis {axis} out of range for {ndim}-D array"
            )

        # The axis length may be a compile-time constant or a runtime-symbolic
        # expression. NumPy requires it to be evenly divisible by `sections`
        # (raising otherwise at runtime); we assume that holds and build each
        # section as a zero-copy view of shape `[..., step, ...]` where
        # `step = axis_len // sections`, offset by `j*step` along `axis`. Shapes
        # and offsets are kept symbolic in terms of the source array's own
        # shape/stride symbols so the (return-)shape marshaling can evaluate
        # them. If the axis length is a known constant, verify divisibility
        # eagerly for a clearer error.
        axis_len_str = str(shape[axis])
        if not axis_len_str:
            raise NotImplementedError("np.split requires a determinable axis length")
        try:
            axis_len_int = int(axis_len_str)
        except ValueError:
            axis_len_int = None
        if axis_len_int is not None and axis_len_int % sections != 0:
            raise NotImplementedError(
                f"np.split: axis length {axis_len_int} is not evenly divisible "
                f"into {sections} sections (uneven split / np.array_split is not "
                "supported)"
            )
        step_str = f"idiv({axis_len_str}, {sections})"

        dtype = tensor.element_type
        in_strides = (
            tensor.strides
            if hasattr(tensor, "strides") and tensor.strides
            else self._compute_strides(shape, "C")
        )
        in_offset = getattr(tensor, "offset", "0") or "0"
        stride_axis = in_strides[axis]

        results = []
        for j in range(sections):
            out_shape = list(shape)
            out_shape[axis] = step_str
            out_strides = list(in_strides)

            if j == 0:
                out_offset = in_offset
            else:
                term = f"(({j}) * {step_str} * {stride_axis})"
                out_offset = (
                    term if in_offset in ("0", "") else f"({in_offset} + {term})"
                )

            tmp_name = f"_tmp_{self._get_unique_id()}"
            ptr_type = Pointer(dtype)
            self.builder.add_container(tmp_name, ptr_type, False)
            self.container_table[tmp_name] = ptr_type
            self.tensor_table[tmp_name] = Tensor(
                dtype, out_shape, out_strides, out_offset
            )

            block = self.builder.add_block()
            t_src = self.builder.add_access(block, ary_name)
            t_dst = self.builder.add_access(block, tmp_name)
            self.builder.add_reference_memlet(block, t_src, t_dst, "0", ptr_type)

            results.append(tmp_name)

        return results

    def _parse_shape(self, shape_node):
        """Parse a shape argument (tuple, list, single int, or a variable
        bound to a tuple/list)."""
        elts = self._ev._resolve_tuple(shape_node)
        if elts is not None:
            result = []
            for elt in elts:
                if isinstance(elt, ast.Constant):
                    result.append(str(elt.value))
                elif isinstance(elt, ast.Name):
                    result.append(elt.id)
                elif isinstance(elt, ast.UnaryOp) and isinstance(elt.op, ast.USub):
                    value = _literal_int(elt)
                    if value is not None:
                        result.append(str(value))
                    else:
                        result.append(self._shape_to_runtime_expr(elt))
                else:
                    result.append(self._shape_to_runtime_expr(elt))
            return result
        elif isinstance(shape_node, ast.Constant):
            return [str(shape_node.value)]
        elif isinstance(shape_node, ast.Name):
            raise NotImplementedError(
                "Shape variable not supported unless it holds a tuple/list literal"
            )
        else:
            raise ValueError(f"Cannot parse shape: {ast.dump(shape_node)}")

    def _is_contiguous_f(self, shape, strides):
        """Check if array is F-order contiguous."""
        if not shape or not strides:
            return True
        f_strides = self._compute_strides(shape, "F")
        return self._strides_equal(strides, f_strides)

    def _handle_numpy_dtype_cast(self, node, func_name):
        """Handle explicit NumPy scalar-type casts, e.g. np.float32(x), np.int32(arr).

        Casts the single (scalar or array) operand to the dtype named by
        ``func_name``, returning a new container of that dtype. Mirrors NumPy,
        where ``np.<dtype>(x)`` yields a value/array of that dtype.
        """
        if len(node.args) != 1:
            raise NotImplementedError(
                f"np.{func_name}() cast requires exactly one argument"
            )
        dtype_node = ast.Attribute(value=ast.Name(id="np"), attr=func_name)
        target_type = element_type_from_ast_node(
            dtype_node, self.container_table, self.globals_dict
        )
        operand = self.visit(node.args[0])
        return self._cast_to_type(operand, target_type)

    def handle_numpy_call(self, node, func_name):
        if func_name in self.function_handlers:
            return self.function_handlers[func_name](node, func_name)
        raise NotImplementedError(f"NumPy function {func_name} not supported")

    def has_handler(self, func_name):
        return func_name in self.function_handlers

    def handle_array_unary_op(self, op_type, operand, numpy_ufunc=None):
        dtype = self._ev._element_type(operand)
        if numpy_ufunc is not None and op_type != "abs":
            input_dtype = numpy_dtype_for_primitive(dtype.primitive_type)
            result_dtype = numpy_ufunc(np.empty(0, dtype=input_dtype)).dtype
            dtype = scalar_type_for_dtype(result_dtype)
            if dtype is None:
                raise NotImplementedError(
                    f"NumPy {numpy_ufunc.__name__} result dtype {result_dtype} is unsupported"
                )
            operand = self._cast_to_type(operand, dtype)
        if operand in self.tensor_table:
            tensor = self.tensor_table[operand]
        else:
            tensor = Tensor(dtype, [])

        # Ufuncs without a dedicated tensor node map elementwise onto their C math function.
        cmath_only = {
            "sin": CMathFunction.sin,
            "cos": CMathFunction.cos,
            "tan": CMathFunction.tan,
            "log2": CMathFunction.log2,
            "exp2": CMathFunction.exp2,
            "log": CMathFunction.log,
            "log10": CMathFunction.log10,
            "log1p": CMathFunction.log1p,
            "expm1": CMathFunction.expm1,
            "sinh": CMathFunction.sinh,
            "cosh": CMathFunction.cosh,
            "arcsin": CMathFunction.asin,
            "arccos": CMathFunction.acos,
            "arctan": CMathFunction.atan,
            "arcsinh": CMathFunction.asinh,
            "arccosh": CMathFunction.acosh,
            "arctanh": CMathFunction.atanh,
            "asin": CMathFunction.asin,
            "acos": CMathFunction.acos,
            "atan": CMathFunction.atan,
            "asinh": CMathFunction.asinh,
            "acosh": CMathFunction.acosh,
            "atanh": CMathFunction.atanh,
            "ceil": CMathFunction.ceil,
            "floor": CMathFunction.floor,
            "trunc": CMathFunction.trunc,
            "rint": CMathFunction.rint,
        }

        if len(tensor.shape) == 0:
            tmp_name = self._create_array_temp([], dtype)

            if (
                op_type in ("ceil", "floor", "trunc")
                and dtype.primitive_type not in FLOAT_PRIMITIVE_TYPES
            ):
                block = self.builder.add_block()
                src, subset = self._add_read(block, operand)
                dst = self.builder.add_access(block, tmp_name)
                tasklet = self.builder.add_tasklet(
                    block, TaskletCode.assign, ["_in"], ["_out"]
                )
                self.builder.add_memlet(block, src, "void", tasklet, "_in", subset)
                self.builder.add_memlet(block, tasklet, "_out", dst, "void", "")
                return tmp_name

            func_map = {
                "sqrt": CMathFunction.sqrt,
                "abs": CMathFunction.fabs,
                "absolute": CMathFunction.fabs,
                "exp": CMathFunction.exp,
                "tanh": CMathFunction.tanh,
                "cbrt": CMathFunction.cbrt,
                **cmath_only,
            }

            block = self.builder.add_block()
            t_src = self.builder.add_access(block, operand)
            t_dst = self.builder.add_access(block, tmp_name)
            t_task = self.builder.add_cmath(
                block, func_map[op_type], dtype.primitive_type
            )

            self.builder.add_memlet(block, t_src, "void", t_task, "_in1", "", dtype)
            self.builder.add_memlet(block, t_task, "_out", t_dst, "void", "", dtype)

            return tmp_name

        output_strides = self._get_contiguous_output_strides(
            tensor.shape, tensor.strides
        )
        tmp_name = self._create_array_temp(tensor.shape, dtype, strides=output_strides)
        tmp_tensor = self.tensor_table[tmp_name]
        if (
            op_type in ("ceil", "floor", "trunc")
            and dtype.primitive_type not in FLOAT_PRIMITIVE_TYPES
        ):
            self.builder.add_copy_op(operand, tensor, tmp_name, tmp_tensor)
            return tmp_name
        if op_type in cmath_only:
            self.builder.add_elementwise_unary_cmath_op(
                cmath_only[op_type], operand, tensor, tmp_name, tmp_tensor
            )
            return tmp_name
        self.builder.add_elementwise_unary_op(
            op_type, operand, tensor, tmp_name, tmp_tensor
        )

        return tmp_name

    def handle_array_binary_op(self, op_type, left, right, cmath_func=None):
        """Elementwise ``op_type`` of ``left`` and ``right``, broadcast as NumPy does, or
        the binary C math function ``cmath_func``, which computes in floats as NumPy's
        float ufuncs do."""
        # NumPy promotion (scalars adapt to arrays) via the shared TypeSystem.
        # 0-d arrays count as arrays; only literals/Python scalars adapt.
        dtype = self._ev.type_system.array_result_type(left, right)
        if cmath_func is not None and dtype.primitive_type not in FLOAT_PRIMITIVE_TYPES:
            dtype = Scalar(PrimitiveType.Double)

        # Cast operands to result type if needed
        real_left = self._cast_to_type(left, dtype)
        real_right = self._cast_to_type(right, dtype)

        # Get tensor info for the (possibly casted) operands
        if real_left in self.tensor_table:
            left_tensor = self.tensor_table[real_left]
        else:
            left_tensor = Tensor(dtype, [])

        if real_right in self.tensor_table:
            right_tensor = self.tensor_table[real_right]
        else:
            right_tensor = Tensor(dtype, [])

        left_shape = left_tensor.shape
        right_shape = right_tensor.shape

        # Compute broadcast output shape
        output_shape = self._compute_broadcast_shape(left_shape, right_shape)

        # Check if broadcasting is needed
        left_needs_broadcast = (
            self._needs_broadcast(left_shape, output_shape) if left_shape else False
        )
        right_needs_broadcast = (
            self._needs_broadcast(right_shape, output_shape) if right_shape else False
        )

        real_left_tensor = left_tensor
        real_right_tensor = right_tensor

        # Broadcast left operand if needed (stride-based, no copy)
        if left_needs_broadcast:
            left_strides = left_tensor.strides if left_tensor.strides else []
            broadcast_strides = self._compute_broadcast_strides(
                left_shape, left_strides, output_shape
            )
            # Create a new tensor view with broadcast shape and strides
            # Preserve the offset from the original tensor (important for views like flip)
            left_offset = left_tensor.offset if left_tensor.offset else "0"
            real_left_tensor = Tensor(
                dtype, output_shape, broadcast_strides, left_offset
            )

        # Broadcast right operand if needed (stride-based, no copy)
        if right_needs_broadcast:
            right_strides = right_tensor.strides if right_tensor.strides else []
            broadcast_strides = self._compute_broadcast_strides(
                right_shape, right_strides, output_shape
            )
            # Create a new tensor view with broadcast shape and strides
            # Preserve the offset from the original tensor (important for views like flip)
            right_offset = right_tensor.offset if right_tensor.offset else "0"
            real_right_tensor = Tensor(
                dtype, output_shape, broadcast_strides, right_offset
            )

        # Create output array with broadcast shape
        # Preserve F-order if both inputs are F-order and no broadcasting needed
        if not left_needs_broadcast and not right_needs_broadcast:
            # Use left tensor strides to determine output order
            output_strides = self._get_contiguous_output_strides(
                output_shape, left_tensor.strides
            )
        else:
            output_strides = self._compute_strides(output_shape, "C")
        tmp_name = self._create_array_temp(output_shape, dtype, strides=output_strides)
        tmp_tensor = self.tensor_table[tmp_name]

        if cmath_func is not None:
            if not output_shape:
                block = self.builder.add_block()
                t_task = self.builder.add_cmath(block, cmath_func, dtype.primitive_type)
                for connector, operand in (("_in1", real_left), ("_in2", real_right)):
                    t_src, src_sub = self._add_read(block, operand)
                    self.builder.add_memlet(
                        block, t_src, "void", t_task, connector, src_sub, dtype
                    )
                t_dst = self.builder.add_access(block, tmp_name)
                self.builder.add_memlet(block, t_task, "_out", t_dst, "void", "", dtype)
                return tmp_name
            # The C math tensor node reads its operands from containers.
            if real_left not in self.tensor_table:
                real_left = self._scalar_container(real_left, dtype)
            if real_right not in self.tensor_table:
                real_right = self._scalar_container(real_right, dtype)
            self.builder.add_elementwise_cmath_op(
                cmath_func,
                real_left,
                real_left_tensor,
                real_right,
                real_right_tensor,
                tmp_name,
                tmp_tensor,
            )
            return tmp_name

        self.builder.add_elementwise_op(
            op_type,
            real_left,
            real_left_tensor,
            real_right,
            real_right_tensor,
            tmp_name,
            tmp_tensor,
        )

        return tmp_name

    def handle_array_negate(self, operand):
        operand_tensor = self.tensor_table[operand]
        dtype = self._ev._element_type(operand)

        output_strides = self._get_contiguous_output_strides(
            operand_tensor.shape, operand_tensor.strides
        )
        tmp_name = self._create_array_temp(
            operand_tensor.shape, dtype, strides=output_strides
        )
        tmp_tensor = self.tensor_table[tmp_name]

        zero_name = f"_tmp_{self._get_unique_id()}"
        self.builder.add_container(zero_name, dtype, False)
        self.container_table[zero_name] = dtype
        self.tensor_table[zero_name] = Tensor(dtype, [])

        zero_block = self.builder.add_block()
        t_const = self.builder.add_constant(
            zero_block,
            "0.0" if dtype.primitive_type == PrimitiveType.Double else "0",
            dtype,
        )
        t_zero = self.builder.add_access(zero_block, zero_name)
        t_assign = self.builder.add_tasklet(
            zero_block, TaskletCode.assign, ["_in"], ["_out"]
        )
        self.builder.add_memlet(zero_block, t_const, "void", t_assign, "_in", "")
        self.builder.add_memlet(zero_block, t_assign, "_out", t_zero, "void", "")

        zero_tensor = self.tensor_table[zero_name]
        self.builder.add_elementwise_op(
            "sub", zero_name, zero_tensor, operand, operand_tensor, tmp_name, tmp_tensor
        )

        return tmp_name

    def handle_array_compare(self, left, op, right, left_is_array, right_is_array):
        """Handle elementwise comparison of arrays, returning a boolean array."""
        if left_is_array:
            shape = self.tensor_table[left].shape
            arr_name = left
        else:
            shape = self.tensor_table[right].shape
            arr_name = right

        use_int_cmp = False
        arr_dtype = self._ev._element_type(arr_name)
        if arr_dtype.primitive_type in (PrimitiveType.Int32, PrimitiveType.Int64):
            use_int_cmp = True

        dtype = Scalar(PrimitiveType.Bool)
        tmp_name = self._create_array_temp(shape, dtype)

        if use_int_cmp:
            cmp_ops = {
                ">": TaskletCode.int_sgt,
                ">=": TaskletCode.int_sge,
                "<": TaskletCode.int_slt,
                "<=": TaskletCode.int_sle,
                "==": TaskletCode.int_eq,
                "!=": TaskletCode.int_ne,
            }
        else:
            cmp_ops = {
                ">": TaskletCode.fp_ogt,
                ">=": TaskletCode.fp_oge,
                "<": TaskletCode.fp_olt,
                "<=": TaskletCode.fp_ole,
                "==": TaskletCode.fp_oeq,
                # NumPy's != is true when either operand is NaN.
                "!=": TaskletCode.fp_une,
            }

        if op not in cmp_ops:
            raise NotImplementedError(
                f"Comparison operator {op} not supported for arrays"
            )

        tasklet_code = cmp_ops[op]

        scalar_name = None
        if not left_is_array:
            scalar_name = left
        elif not right_is_array:
            scalar_name = right

        if scalar_name is not None and not use_int_cmp:
            if self._is_int(scalar_name):
                float_name = f"_tmp_{self._get_unique_id()}"
                self.builder.add_container(
                    float_name, Scalar(PrimitiveType.Double), False
                )
                self.container_table[float_name] = Scalar(PrimitiveType.Double)

                block_conv = self.builder.add_block()
                t_const = self.builder.add_constant(
                    block_conv, f"{scalar_name}.0", Scalar(PrimitiveType.Double)
                )
                t_float = self.builder.add_access(block_conv, float_name)
                t_assign = self.builder.add_tasklet(
                    block_conv, TaskletCode.assign, ["_in"], ["_out"]
                )
                self.builder.add_memlet(
                    block_conv, t_const, "void", t_assign, "_in", ""
                )
                self.builder.add_memlet(
                    block_conv, t_assign, "_out", t_float, "void", ""
                )

                if not left_is_array:
                    left = float_name
                else:
                    right = float_name

        # Get tensor info for array operands
        left_tensor = self.tensor_table.get(left) if left_is_array else None
        right_tensor = self.tensor_table.get(right) if right_is_array else None
        tmp_tensor = self.tensor_table[tmp_name]

        loop_vars = []
        for i, dim in enumerate(shape):
            loop_var = f"_cmp_i{i}_{self._get_unique_id()}"
            if not self.builder.exists(loop_var):
                self.builder.add_container(loop_var, Scalar(PrimitiveType.Int64), False)
                self.container_table[loop_var] = Scalar(PrimitiveType.Int64)
            loop_vars.append(loop_var)
            self.builder.begin_for(loop_var, "0", str(dim), "1")

        # Multi-dimensional subset - TensorToPointerConversion handles strides/offset
        multi_dim_subset = ",".join(loop_vars)

        block = self.builder.add_block()

        if left_is_array:
            t_left = self.builder.add_access(block, left)
            left_sub = multi_dim_subset
        else:
            t_left, left_sub = self._add_read(block, left)

        if right_is_array:
            t_right = self.builder.add_access(block, right)
            right_sub = multi_dim_subset
        else:
            t_right, right_sub = self._add_read(block, right)

        t_out = self.builder.add_access(block, tmp_name)

        t_task = self.builder.add_tasklet(
            block, tasklet_code, ["_in1", "_in2"], ["_out"]
        )

        # Pass tensor type so TensorToPointerConversion uses correct strides/offset
        if left_is_array and left_tensor:
            self.builder.add_memlet(
                block, t_left, "void", t_task, "_in1", left_sub, left_tensor
            )
        else:
            self.builder.add_memlet(block, t_left, "void", t_task, "_in1", left_sub)

        if right_is_array and right_tensor:
            self.builder.add_memlet(
                block, t_right, "void", t_task, "_in2", right_sub, right_tensor
            )
        else:
            self.builder.add_memlet(block, t_right, "void", t_task, "_in2", right_sub)

        self.builder.add_memlet(
            block, t_task, "_out", t_out, "void", multi_dim_subset, tmp_tensor
        )

        for _ in loop_vars:
            self.builder.end_for()

        return tmp_name

    def handle_array_bitwise_op(self, op, left, right):
        """Elementwise integer bitwise op (``&``, ``|``, ``^``, ``<<``, ``>>``)
        for arrays. Supports array-op-array (same shape) and array-op-scalar.
        Returns the name of the result array."""
        left_is_array = left in self.tensor_table
        right_is_array = right in self.tensor_table

        if left_is_array:
            shape = self.tensor_table[left].shape
            arr_name = left
        else:
            shape = self.tensor_table[right].shape
            arr_name = right

        dtype = self._ev._element_type(arr_name)
        if dtype.primitive_type not in (
            PrimitiveType.Int32,
            PrimitiveType.Int64,
            PrimitiveType.Bool,
        ):
            raise NotImplementedError(
                f"Bitwise operator {op} requires integer/boolean arrays"
            )

        is_signed = dtype.primitive_type in (PrimitiveType.Int32, PrimitiveType.Int64)
        bit_ops = {
            "&": TaskletCode.int_and,
            "|": TaskletCode.int_or,
            "^": TaskletCode.int_xor,
            "<<": TaskletCode.int_shl,
            ">>": TaskletCode.int_ashr if is_signed else TaskletCode.int_lshr,
        }
        if op not in bit_ops:
            raise NotImplementedError(f"Bitwise operator {op} not supported for arrays")
        tasklet_code = bit_ops[op]

        tmp_name = self._create_array_temp(shape, dtype)
        left_tensor = self.tensor_table.get(left) if left_is_array else None
        right_tensor = self.tensor_table.get(right) if right_is_array else None
        tmp_tensor = self.tensor_table[tmp_name]

        loop_vars = []
        for i, dim in enumerate(shape):
            loop_var = f"_bit_i{i}_{self._get_unique_id()}"
            if not self.builder.exists(loop_var):
                self.builder.add_container(loop_var, Scalar(PrimitiveType.Int64), False)
                self.container_table[loop_var] = Scalar(PrimitiveType.Int64)
            loop_vars.append(loop_var)
            self.builder.begin_for(loop_var, "0", str(dim), "1")

        multi_dim_subset = ",".join(loop_vars)
        block = self.builder.add_block()

        if left_is_array:
            t_left = self.builder.add_access(block, left)
            left_sub = multi_dim_subset
        else:
            t_left, left_sub = self._add_read(block, left)

        if right_is_array:
            t_right = self.builder.add_access(block, right)
            right_sub = multi_dim_subset
        else:
            t_right, right_sub = self._add_read(block, right)

        t_out = self.builder.add_access(block, tmp_name)
        t_task = self.builder.add_tasklet(
            block, tasklet_code, ["_in1", "_in2"], ["_out"]
        )

        if left_is_array and left_tensor:
            self.builder.add_memlet(
                block, t_left, "void", t_task, "_in1", left_sub, left_tensor
            )
        else:
            self.builder.add_memlet(block, t_left, "void", t_task, "_in1", left_sub)

        if right_is_array and right_tensor:
            self.builder.add_memlet(
                block, t_right, "void", t_task, "_in2", right_sub, right_tensor
            )
        else:
            self.builder.add_memlet(block, t_right, "void", t_task, "_in2", right_sub)

        self.builder.add_memlet(
            block, t_task, "_out", t_out, "void", multi_dim_subset, tmp_tensor
        )

        for _ in loop_vars:
            self.builder.end_for()

        return tmp_name

    # ========== NumPy Function Handlers ==========

    def _element_type_for_dtype_arg(self, dtype_arg):
        """Resolve the element type for a ``dtype=`` argument.

        Extends ``element_type_from_ast_node`` (which handles ``np.float64``,
        builtins, global aliases, and ``<name>.dtype``) with ``.dtype`` on an
        arbitrary array *expression* -- e.g. a struct member ``domain.x.dtype``
        -- by resolving the array and reading its element type.
        """
        if (
            isinstance(dtype_arg, ast.Attribute)
            and dtype_arg.attr == "dtype"
            and not isinstance(dtype_arg.value, ast.Name)
        ):
            arr = self.visit(dtype_arg.value)
            if arr in self.tensor_table:
                return self.tensor_table[arr].element_type
        return element_type_from_ast_node(
            dtype_arg, self.container_table, self.globals_dict
        )

    def _handle_numpy_alloc(self, node, func_name):
        """Handle np.empty, np.zeros, np.ones, np.ndarray."""
        shape_arg = node.args[0]
        dims = []
        dims_runtime = []
        # A tuple/list shape -- either a literal or a variable bound to one
        # (e.g. `shp = (a.shape[0], a.shape[1]); np.ndarray(shp, ...)`).
        shape_elts = self._ev._resolve_tuple(shape_arg)
        if shape_elts is not None:
            dims = [self.visit(elt) for elt in shape_elts]
            dims_runtime = [self._shape_to_runtime_expr(elt) for elt in shape_elts]
        else:
            val = self.visit(shape_arg)
            runtime_val = self._shape_to_runtime_expr(shape_arg)
            if val.startswith("_shape_proxy_"):
                array_name = val[len("_shape_proxy_") :]
                if array_name in self.tensor_table:
                    info = self.tensor_table[array_name]
                    dims = info.shape
                    dims_runtime = self.shapes_runtime_info.get(array_name, dims)
                else:
                    dims = [val]
                    dims_runtime = [runtime_val]
            else:
                dims = [val]
                dims_runtime = [runtime_val]

        dtype_arg = None
        order = "C"  # Default to C-order (row-major)
        explicit_strides = None
        if len(node.args) > 1:
            dtype_arg = node.args[1]

        for kw in node.keywords:
            if kw.arg == "dtype":
                dtype_arg = kw.value
            elif kw.arg == "order":
                if isinstance(kw.value, ast.Constant):
                    if not isinstance(kw.value.value, str):
                        raise ValueError("Array allocation order must be a string")
                    order = kw.value.value
            elif kw.arg == "strides":
                # Parse explicit strides tuple/list
                if isinstance(kw.value, (ast.Tuple, ast.List)):
                    explicit_strides = [
                        self._shape_to_runtime_expr(elt) for elt in kw.value.elts
                    ]

        element_type = self._element_type_for_dtype_arg(dtype_arg)

        # Use explicit strides if provided, otherwise compute from order
        if explicit_strides is not None:
            # Convert byte strides to element strides by dividing by element size
            element_size = self.builder.get_sizeof(element_type)
            strides = [f"(({s}) / {element_size})" for s in explicit_strides]
        else:
            strides = self._compute_strides(dims, order)

        return self._create_array_temp(
            dims,
            element_type,
            zero_init=(func_name == "zeros"),
            ones_init=(func_name == "ones"),
            shapes_runtime=dims_runtime,
            strides=strides,
        )

    def _handle_numpy_empty_like(self, node, func_name):
        """Handle np.empty_like."""
        prototype_arg = node.args[0]
        prototype_name = self.visit(prototype_arg)

        dims = []
        if prototype_name in self.tensor_table:
            dims = self.tensor_table[prototype_name].shape

        dtype_arg = None
        order = "C"  # Default to C-order
        if len(node.args) > 1:
            dtype_arg = node.args[1]

        for kw in node.keywords:
            if kw.arg == "dtype":
                dtype_arg = kw.value
            elif kw.arg == "order":
                if isinstance(kw.value, ast.Constant):
                    if not isinstance(kw.value.value, str):
                        raise ValueError("Array allocation order must be a string")
                    order = kw.value.value

        element_type = None
        if dtype_arg:
            element_type = element_type_from_ast_node(
                dtype_arg, self.container_table, self.globals_dict
            )
        else:
            if prototype_name in self.container_table:
                sym_type = self.container_table[prototype_name]
                if isinstance(sym_type, Pointer) and sym_type.has_pointee_type():
                    element_type = sym_type.pointee_type

        if element_type is None:
            element_type = Scalar(PrimitiveType.Double)

        strides = self._compute_strides(dims, order)
        return self._create_array_temp(
            dims, element_type, zero_init=False, ones_init=False, strides=strides
        )

    def _handle_numpy_zeros_like(self, node, func_name):
        """Handle np.zeros_like."""
        prototype_arg = node.args[0]
        prototype_name = self.visit(prototype_arg)

        dims = []
        if prototype_name in self.tensor_table:
            dims = self.tensor_table[prototype_name].shape

        dtype_arg = None
        order = "C"  # Default to C-order
        if len(node.args) > 1:
            dtype_arg = node.args[1]

        for kw in node.keywords:
            if kw.arg == "dtype":
                dtype_arg = kw.value
            elif kw.arg == "order":
                if isinstance(kw.value, ast.Constant):
                    if not isinstance(kw.value.value, str):
                        raise ValueError("Array allocation order must be a string")
                    order = kw.value.value

        element_type = None
        if dtype_arg:
            element_type = element_type_from_ast_node(
                dtype_arg, self.container_table, self.globals_dict
            )
        else:
            if prototype_name in self.container_table:
                sym_type = self.container_table[prototype_name]
                if isinstance(sym_type, Pointer) and sym_type.has_pointee_type():
                    element_type = sym_type.pointee_type

        if element_type is None:
            element_type = Scalar(PrimitiveType.Double)

        strides = self._compute_strides(dims, order)
        return self._create_array_temp(
            dims, element_type, zero_init=True, ones_init=False, strides=strides
        )

    def _handle_numpy_eye(self, node, func_name):
        """Handle np.eye."""
        N_arg = node.args[0]
        N_str = self.visit(N_arg)
        N_runtime = self._shape_to_runtime_expr(N_arg)

        M_str = N_str
        M_arg = N_arg  # Default M = N
        if len(node.args) > 1:
            M_arg = node.args[1]
            M_str = self.visit(M_arg)

        k_str = "0"
        if len(node.args) > 2:
            k_str = self.visit(node.args[2])

        dtype_arg = None
        for kw in node.keywords:
            if kw.arg == "M":
                M_arg = kw.value
                M_str = self.visit(M_arg)
                if M_str == "None":
                    M_str = N_str
                    M_arg = N_arg
            elif kw.arg == "k":
                k_str = self.visit(kw.value)
            elif kw.arg == "dtype":
                dtype_arg = kw.value

        M_runtime = self._shape_to_runtime_expr(M_arg)

        element_type = element_type_from_ast_node(
            dtype_arg, self.container_table, self.globals_dict
        )

        ptr_name = self._create_array_temp(
            [N_str, M_str],
            element_type,
            zero_init=True,
            shapes_runtime=[N_runtime, M_runtime],
        )

        loop_var = f"_i_{self._get_unique_id()}"
        if not self.builder.exists(loop_var):
            self.builder.add_container(loop_var, Scalar(PrimitiveType.Int64), False)
            self.container_table[loop_var] = Scalar(PrimitiveType.Int64)

        self.builder.begin_for(loop_var, "0", N_str, "1")

        cond = f"(({loop_var} + {k_str}) >= 0) & (({loop_var} + {k_str}) < {M_str})"
        self.builder.begin_if(cond)

        val = "1.0"
        if element_type.primitive_type in [
            PrimitiveType.Int64,
            PrimitiveType.Int32,
            PrimitiveType.Int8,
            PrimitiveType.Int16,
            PrimitiveType.UInt64,
            PrimitiveType.UInt32,
            PrimitiveType.UInt8,
            PrimitiveType.UInt16,
        ]:
            val = "1"

        block_assign = self.builder.add_block()
        t_const = self.builder.add_constant(block_assign, val, element_type)
        t_arr = self.builder.add_access(block_assign, ptr_name)
        flat_index = f"(({loop_var}) * ({M_str}) + ({loop_var}) + ({k_str}))"
        subset = flat_index

        t_task = self.builder.add_tasklet(
            block_assign, TaskletCode.assign, ["_in"], ["_out"]
        )
        self.builder.add_memlet(
            block_assign, t_const, "void", t_task, "_in", "", element_type
        )
        self.builder.add_memlet(block_assign, t_task, "_out", t_arr, "void", subset)

        self.builder.end_if()
        self.builder.end_for()

        return ptr_name

    def _handle_numpy_binary_op(self, node, func_name):
        """Handle np.add, np.subtract, np.multiply, np.divide, etc."""
        args = [self.visit(arg) for arg in node.args]
        if len(args) != 2:
            raise NotImplementedError(
                f"Numpy function {func_name} requires 2 arguments"
            )

        op_map = {
            "add": "add",
            "subtract": "sub",
            "multiply": "mul",
            "divide": "div",
            "power": "pow",
            "minimum": "min",
            "maximum": "max",
        }
        return self.handle_array_binary_op(op_map[func_name], args[0], args[1])

    def _handle_numpy_hypot(self, node, func_name):
        """Handle np.hypot, elementwise sqrt(a**2 + b**2) with broadcasting."""
        args = [self.visit(arg) for arg in node.args]
        if len(args) != 2:
            raise NotImplementedError(
                f"Numpy function {func_name} requires 2 arguments"
            )
        return self.handle_array_binary_op(
            "hypot", args[0], args[1], cmath_func=CMathFunction.hypot
        )

    def _scalar_container(self, value, dtype):
        """A scalar container holding the literal or Python scalar ``value``."""
        name = f"_tmp_{self._get_unique_id()}"
        self.builder.add_container(name, dtype, False)
        self.container_table[name] = dtype
        self.tensor_table[name] = Tensor(dtype, [])

        block = self.builder.add_block()
        t_src, src_sub = self._add_read(block, value)
        t_dst = self.builder.add_access(block, name)
        t_task = self.builder.add_tasklet(block, TaskletCode.assign, ["_in"], ["_out"])
        self.builder.add_memlet(block, t_src, "void", t_task, "_in", src_sub)
        self.builder.add_memlet(block, t_task, "_out", t_dst, "void", "")
        return name

    def _handle_numpy_unary_op(self, node, func_name):
        """Handle np.exp, np.sqrt, np.abs, etc."""
        if node.keywords:
            raise NotImplementedError(
                f"NumPy function {func_name} keyword arguments are unsupported"
            )
        args = [self.visit(arg) for arg in node.args]
        if len(args) != 1:
            raise NotImplementedError(f"Numpy function {func_name} requires 1 argument")

        op_name = func_name
        if op_name == "absolute":
            op_name = "abs"

        return self.handle_array_unary_op(op_name, args[0], getattr(np, func_name))

    def _handle_numpy_cbrt(self, node, func_name):
        """Handle np.cbrt (cube root).

        There is no tensor library node for cube root, so an array operand is
        lowered to an explicit elementwise loop that applies the ``cbrt`` C math
        function per element. A scalar (0-d) operand reuses the scalar cmath
        path. Unlike ``x ** (1/3)`` this is correct for negative inputs.
        """
        if len(node.args) != 1:
            raise NotImplementedError("np.cbrt requires exactly one argument")

        operand = self.visit(node.args[0])

        # Scalar / 0-d operand: reuse the scalar cmath path.
        if (
            operand not in self.tensor_table
            or len(self.tensor_table[operand].shape) == 0
        ):
            return self.handle_array_unary_op("cbrt", operand)

        in_tensor = self.tensor_table[operand]

        # The loop uses flat pointer indexing, so ensure the source is
        # contiguous with zero offset; otherwise copy it first.
        in_strides = getattr(in_tensor, "strides", None)
        in_offset = getattr(in_tensor, "offset", "0") or "0"
        needs_copy = str(in_offset) != "0"
        if in_strides is not None and not (
            self._is_contiguous(in_tensor.shape, in_strides)
            or self._is_contiguous_f(in_tensor.shape, in_strides)
        ):
            needs_copy = True
        if needs_copy:
            operand = self.handle_numpy_copy(None, operand)
            in_tensor = self.tensor_table[operand]

        dtype = in_tensor.element_type
        shape = in_tensor.shape
        tmp_name = self._create_array_temp(
            shape, dtype, strides=self._compute_strides(shape, "C")
        )

        total = "1"
        for d in shape:
            total = f"({total} * ({d}))"

        loop_var = self.builder.find_new_name("_cbrt_i_")
        self.builder.add_container(loop_var, Scalar(PrimitiveType.Int64), False)
        self.container_table[loop_var] = Scalar(PrimitiveType.Int64)

        self.builder.begin_for(loop_var, "0", total, "1")
        block = self.builder.add_block()
        t_src = self.builder.add_access(block, operand)
        t_dst = self.builder.add_access(block, tmp_name)
        t_task = self.builder.add_cmath(block, CMathFunction.cbrt, dtype.primitive_type)
        self.builder.add_memlet(block, t_src, "void", t_task, "_in1", loop_var, None)
        self.builder.add_memlet(block, t_task, "_out", t_dst, "void", loop_var, None)
        self.builder.end_for()

        return tmp_name

    def _handle_numpy_select(self, node, func_name):
        """Handle np.select(condlist, choicelist, default=0).

        Lowered to a chain of nested np.where so that the first matching
        condition wins: np.select([c0,c1],[v0,v1],default=d) becomes
        np.where(c0, v0, np.where(c1, v1, d)).
        """
        if len(node.args) < 2:
            raise NotImplementedError(
                "np.select requires condlist and choicelist arguments"
            )

        conds = self._ev._resolve_tuple(node.args[0])
        choices = self._ev._resolve_tuple(node.args[1])
        if conds is None or choices is None:
            raise NotImplementedError(
                "np.select condlist/choicelist must be list/tuple literals"
            )
        if len(conds) != len(choices):
            raise ValueError("np.select condlist and choicelist must be same length")

        default_node = None
        if len(node.args) >= 3:
            default_node = node.args[2]
        for kw in node.keywords:
            if kw.arg == "default":
                default_node = kw.value
        if default_node is None:
            default_node = ast.Constant(value=0)

        # Build nested where bottom-up; process reversed so condlist[0] is the
        # outermost (highest-priority) selection.
        result_node = default_node
        result_name = None
        for cond_ast, choice_ast in zip(reversed(conds), reversed(choices)):
            where_node = ast.Call(
                func=node.func,
                args=[cond_ast, choice_ast, result_node],
                keywords=[],
            )
            result_name = self._handle_numpy_where(where_node, "where")
            result_node = ast.Name(id=result_name, ctx=ast.Load())
        return result_name

    def _handle_numpy_where(self, node, func_name):
        """Handle np.where(condition, x, y) - elementwise ternary selection."""
        if len(node.args) != 3:
            raise NotImplementedError("np.where requires 3 arguments (condition, x, y)")

        cond_name = self.visit(node.args[0])
        x_name = self.visit(node.args[1])
        y_name = self.visit(node.args[2])

        shape = []
        dtype = Scalar(PrimitiveType.Double)

        if cond_name in self.tensor_table:
            shape = self.tensor_table[cond_name].shape

        if not shape and y_name in self.tensor_table:
            shape = self.tensor_table[y_name].shape

        if not shape and x_name in self.tensor_table:
            shape = self.tensor_table[x_name].shape

        if not shape:
            raise NotImplementedError("np.where requires at least one array argument")

        if y_name in self.container_table:
            y_type = self.container_table[y_name]
            if isinstance(y_type, Pointer) and y_type.has_pointee_type():
                dtype = y_type.pointee_type
            elif isinstance(y_type, Scalar):
                dtype = y_type

        tmp_name = self._create_array_temp(shape, dtype)
        tmp_tensor = self.tensor_table[tmp_name]

        loop_vars = []
        for i, dim in enumerate(shape):
            loop_var = f"_where_i{i}_{self._get_unique_id()}"
            if not self.builder.exists(loop_var):
                self.builder.add_container(loop_var, Scalar(PrimitiveType.Int64), False)
                self.container_table[loop_var] = Scalar(PrimitiveType.Int64)
            loop_vars.append(loop_var)
            self.builder.begin_for(loop_var, "0", str(dim), "1")
        multi_dim_subset = ",".join(loop_vars)

        cond_tmp = f"_where_cond_{self._get_unique_id()}"
        self.builder.add_container(cond_tmp, Scalar(PrimitiveType.Bool), False)
        self.container_table[cond_tmp] = Scalar(PrimitiveType.Bool)

        block_cond = self.builder.add_block()
        if cond_name in self.tensor_table:
            cond_tensor = self.tensor_table[cond_name]
            t_cond_arr = self.builder.add_access(block_cond, cond_name)
            t_cond_out = self.builder.add_access(block_cond, cond_tmp)
            t_cond_task = self.builder.add_tasklet(
                block_cond, TaskletCode.assign, ["_in"], ["_out"]
            )
            self.builder.add_memlet(
                block_cond,
                t_cond_arr,
                "void",
                t_cond_task,
                "_in",
                multi_dim_subset,
                cond_tensor,
            )
            self.builder.add_memlet(
                block_cond, t_cond_task, "_out", t_cond_out, "void", ""
            )
        else:
            t_cond_src, cond_sub = self._add_read(block_cond, cond_name)
            t_cond_out = self.builder.add_access(block_cond, cond_tmp)
            t_cond_task = self.builder.add_tasklet(
                block_cond, TaskletCode.assign, ["_in"], ["_out"]
            )
            self.builder.add_memlet(
                block_cond, t_cond_src, "void", t_cond_task, "_in", cond_sub
            )
            self.builder.add_memlet(
                block_cond, t_cond_task, "_out", t_cond_out, "void", ""
            )

        self.builder.begin_if(f"{cond_tmp} == true")

        block_true = self.builder.add_block()
        t_out_true = self.builder.add_access(block_true, tmp_name)
        if x_name in self.tensor_table:
            x_tensor = self.tensor_table[x_name]
            t_x = self.builder.add_access(block_true, x_name)
            t_task_true = self.builder.add_tasklet(
                block_true, TaskletCode.assign, ["_in"], ["_out"]
            )
            self.builder.add_memlet(
                block_true, t_x, "void", t_task_true, "_in", multi_dim_subset, x_tensor
            )
        else:
            t_x, x_sub = self._add_read(block_true, x_name)
            t_task_true = self.builder.add_tasklet(
                block_true, TaskletCode.assign, ["_in"], ["_out"]
            )
            self.builder.add_memlet(block_true, t_x, "void", t_task_true, "_in", x_sub)
        self.builder.add_memlet(
            block_true,
            t_task_true,
            "_out",
            t_out_true,
            "void",
            multi_dim_subset,
            tmp_tensor,
        )

        self.builder.begin_else()

        # False branch: read from y, write to output
        block_false = self.builder.add_block()
        t_out_false = self.builder.add_access(block_false, tmp_name)
        if y_name in self.tensor_table:
            y_tensor = self.tensor_table[y_name]
            t_y = self.builder.add_access(block_false, y_name)
            t_task_false = self.builder.add_tasklet(
                block_false, TaskletCode.assign, ["_in"], ["_out"]
            )
            self.builder.add_memlet(
                block_false,
                t_y,
                "void",
                t_task_false,
                "_in",
                multi_dim_subset,
                y_tensor,
            )
        else:
            t_y, y_sub = self._add_read(block_false, y_name)
            t_task_false = self.builder.add_tasklet(
                block_false, TaskletCode.assign, ["_in"], ["_out"]
            )
            self.builder.add_memlet(
                block_false, t_y, "void", t_task_false, "_in", y_sub
            )
        self.builder.add_memlet(
            block_false,
            t_task_false,
            "_out",
            t_out_false,
            "void",
            multi_dim_subset,
            tmp_tensor,
        )

        self.builder.end_if()

        for _ in loop_vars:
            self.builder.end_for()

        return tmp_name

    def _handle_numpy_clip(self, node, func_name):
        """Handle np.clip(a, a_min, a_max) - elementwise clipping."""
        if len(node.args) != 3:
            raise NotImplementedError("np.clip requires 3 arguments (a, a_min, a_max)")

        arr_name = self.visit(node.args[0])
        a_min = self.visit(node.args[1])
        a_max = self.visit(node.args[2])

        tmp1 = self.handle_array_binary_op("max", arr_name, a_min)
        result = self.handle_array_binary_op("min", tmp1, a_max)

        return result

    def _contiguous_matmul_operand(self, name, node):
        """Copy a matmul operand to contiguous storage if it has a base offset.

        The GEMM/GEMV code generation ignores an operand's base offset, so an
        offset view (e.g. a row `gamma[i]` of a 2-D array) would otherwise be
        read from the wrong location. Returns (name, node), replacing both with
        a contiguous copy when the operand's tensor has a non-zero offset.
        """
        if name in self.tensor_table:
            tensor = self.tensor_table[name]
            offset = getattr(tensor, "offset", "0") or "0"
            if str(offset) != "0":
                new_name = self.handle_numpy_copy(None, name)
                return new_name, ast.Name(id=new_name)
        return name, node

    def _handle_numpy_matmul(self, node, func_name):
        """Handle np.matmul, np.dot."""
        if len(node.args) != 2:
            raise NotImplementedError("matmul/dot requires 2 arguments")
        return self._handle_matmul_helper(node.args[0], node.args[1])

    def handle_numpy_matmul_op(self, left_node, right_node):
        """Handle the @ operator for matrix multiplication."""
        return self._handle_matmul_helper(left_node, right_node)

    def _handle_matmul_helper(self, left_node, right_node):
        """Helper for matrix multiplication operations."""
        res_a = self.parse_arg(left_node)
        res_b = self.parse_arg(right_node)
        if res_a[0] is None:
            left_name = self.visit(left_node)
            left_node = ast.Name(id=left_name)
            res_a = self.parse_arg(left_node)

        if res_b[0] is None:
            right_name = self.visit(right_node)
            right_node = ast.Name(id=right_name)
            res_b = self.parse_arg(right_node)

        if res_a[0] is None or res_b[0] is None:
            raise NotImplementedError("Could not resolve matmul operands")
        name_a, subset_a, shape_a, indices_a = res_a
        name_b, subset_b, shape_b, indices_b = res_b

        if not name_a or not name_b:
            raise NotImplementedError("Could not resolve matmul operands")

        # The GEMM/GEMV lowering does not honor a non-zero base offset on an
        # operand (e.g. a row view `gamma[i]`). Materialize a contiguous copy
        # of any offset operand so the multiplication reads the correct data.
        name_a, left_node = self._contiguous_matmul_operand(name_a, left_node)
        name_b, right_node = self._contiguous_matmul_operand(name_b, right_node)

        real_shape_a = shape_a
        real_shape_b = shape_b

        ndim_a = len(real_shape_a)
        ndim_b = len(real_shape_b)

        output_shape = []
        is_scalar = False

        if ndim_a == 1 and ndim_b == 1:
            is_scalar = True
            output_shape = []
        elif ndim_a == 2 and ndim_b == 2:
            output_shape = [real_shape_a[0], real_shape_b[1]]
        elif ndim_a == 2 and ndim_b == 1:
            output_shape = [real_shape_a[0]]
        elif ndim_a == 1 and ndim_b == 2:
            output_shape = [real_shape_b[1]]
        elif ndim_a > 2 or ndim_b > 2:
            # Batched matmul with NumPy broadcasting of the leading (batch)
            # dimensions. The trailing two dimensions are the matrix dims; the
            # leading dims are broadcast (aligned to the right, size-1 dims and
            # missing dims broadcast).
            batch_a = [str(s) for s in real_shape_a[:-2]]
            batch_b = [str(s) for s in real_shape_b[:-2]]
            nb = max(len(batch_a), len(batch_b))
            batch_a = ["1"] * (nb - len(batch_a)) + batch_a
            batch_b = ["1"] * (nb - len(batch_b)) + batch_b
            batch_out = []
            for da, db in zip(batch_a, batch_b):
                if da == "1":
                    batch_out.append(db)
                else:
                    batch_out.append(da)
            output_shape = batch_out + [real_shape_a[-2], real_shape_b[-1]]
        else:
            raise NotImplementedError(
                f"Matmul with ranks {ndim_a} and {ndim_b} not supported"
            )

        # The operands' common type; bfloat16 and FP8 products return Float, as ml_dtypes' matmul does.
        operand_type = self._ev.type_system.promote(name_a, name_b)
        dtype = operand_type
        narrow = operand_type.primitive_type in NARROW_FLOAT_PRIMITIVE_TYPES
        if operand_type.primitive_type in MATMUL_TO_FLOAT_PRIMITIVE_TYPES:
            dtype = Scalar(PrimitiveType.Float)

        if is_scalar:
            tmp_name = f"_tmp_{self._get_unique_id()}"
            self.builder.add_container(tmp_name, dtype, False)
            self.container_table[tmp_name] = dtype
        else:
            tmp_name = self._create_array_temp(output_shape, dtype)

        if (
            (ndim_a > 2 or (narrow and ndim_a == 2 and not is_scalar))
            and ndim_b == 2
            and not subset_a
            and not subset_b
            and str(real_shape_a[-1]) == str(real_shape_b[-2])
        ):
            # Keep shared-weight batches intact for layout-checked flattening before precision lowering. Products of
            # narrow floats, which BLAS does not compute, are MatMuls too, of operands in their own type, which a
            # contraction precision slices by it.
            tensor_a = self._cast_to_type(name_a, operand_type)
            tensor_b = self._cast_to_type(name_b, operand_type)
            self.builder.add_matmul_op(
                tensor_a,
                self.tensor_table[tensor_a],
                tensor_b,
                self.tensor_table[tensor_b],
                tmp_name,
                self.tensor_table[tmp_name],
            )
        elif ndim_a > 2 or ndim_b > 2:
            batch_dims = len(output_shape) - 2
            batch_shape = output_shape[:batch_dims]

            loop_vars = []
            for i in range(batch_dims):
                loop_var = f"_i{self._get_unique_id()}"
                self.builder.add_container(loop_var, Scalar(PrimitiveType.Int64), False)
                loop_vars.append(loop_var)
                dim_size = batch_shape[i]
                self.builder.begin_for(loop_var, "0", str(dim_size), "1")

            def make_operand_slice(name, op_shape):
                # Build name[b0, b1, ..., :, :] where each batch index is either
                # the corresponding output loop var, or 0 when this operand
                # broadcasts that dimension (size-1 or a missing leading dim).
                op_batch = len(op_shape) - 2
                elts = []
                for b in range(op_batch):
                    out_b = batch_dims - op_batch + b
                    op_dim = str(op_shape[b])
                    out_dim = str(batch_shape[out_b])
                    if op_dim == "1" and out_dim != "1":
                        elts.append(ast.Name(id="0"))
                    else:
                        elts.append(ast.Name(id=loop_vars[out_b]))
                elts.append(ast.Slice())
                elts.append(ast.Slice())
                return ast.Subscript(
                    value=ast.Name(id=name), slice=ast.Tuple(elts=elts), ctx=ast.Load()
                )

            slice_a = make_operand_slice(name_a, real_shape_a)
            slice_b = make_operand_slice(name_b, real_shape_b)
            slice_c = make_operand_slice(tmp_name, output_shape)

            self.handle_gemm(
                slice_c, ast.BinOp(left=slice_a, op=ast.MatMult(), right=slice_b)
            )

            for _ in range(batch_dims):
                self.builder.end_for()
        else:
            if is_scalar:
                self.handle_dot(
                    tmp_name,
                    ast.BinOp(left=left_node, op=ast.MatMult(), right=right_node),
                )
            else:
                self.handle_gemm(
                    tmp_name,
                    ast.BinOp(left=left_node, op=ast.MatMult(), right=right_node),
                )

        return tmp_name

    def _handle_numpy_outer(self, node, func_name):
        """Handle np.outer."""
        if len(node.args) != 2:
            raise NotImplementedError("outer requires 2 arguments")

        arg0 = node.args[0]
        arg1 = node.args[1]

        res_a = self.parse_arg(arg0)
        res_b = self.parse_arg(arg1)

        if res_a[0] is None:
            left_name = self.visit(arg0)
            arg0 = ast.Name(id=left_name)
            res_a = self.parse_arg(arg0)

        if res_b[0] is None:
            right_name = self.visit(arg1)
            arg1 = ast.Name(id=right_name)
            res_b = self.parse_arg(arg1)

        if res_a[0] is None or res_b[0] is None:
            raise NotImplementedError("Could not resolve outer operands")
        name_a, subset_a, shape_a, indices_a = res_a
        name_b, subset_b, shape_b, indices_b = res_b

        if not name_a or not name_b:
            raise NotImplementedError("Could not resolve outer operands")

        def get_flattened_size_expr(name, indices, shapes):
            size_expr = "1"
            for s in shapes:
                if size_expr == "1":
                    size_expr = str(s)
                else:
                    size_expr = f"({size_expr} * {str(s)})"
            return size_expr

        m_expr = get_flattened_size_expr(name_a, indices_a, shape_a)
        n_expr = get_flattened_size_expr(name_b, indices_b, shape_b)

        dtype = self._ev.type_system.promote(name_a, name_b)

        tmp_name = self._create_array_temp([m_expr, n_expr], dtype)

        if len(shape_a) == len(shape_b) == 1 and not subset_a and not subset_b:
            name_a = self._cast_to_type(name_a, dtype)
            name_b = self._cast_to_type(name_b, dtype)
            a, b = self.tensor_table[name_a], self.tensor_table[name_b]
            self.builder.add_elementwise_op(
                "mul",
                name_a,
                Tensor(dtype, [m_expr, n_expr], [a.strides[0], "0"], a.offset),
                name_b,
                Tensor(dtype, [m_expr, n_expr], ["0", b.strides[0]], b.offset),
                tmp_name,
                self.tensor_table[tmp_name],
            )
            return tmp_name

        new_call_node = ast.Call(
            func=node.func, args=[arg0, arg1], keywords=node.keywords
        )

        self.handle_outer(tmp_name, new_call_node)

        return tmp_name

    def handle_ufunc_outer(self, node, ufunc_name):
        """Handle np.add.outer, np.subtract.outer, np.multiply.outer, etc."""
        if len(node.args) != 2:
            raise NotImplementedError(f"{ufunc_name}.outer requires 2 arguments")

        if ufunc_name == "multiply":
            return self._handle_numpy_outer(node, "outer")

        op_map = {
            "add": ("add", TaskletCode.fp_add, TaskletCode.int_add),
            "subtract": ("sub", TaskletCode.fp_sub, TaskletCode.int_sub),
            "divide": ("div", TaskletCode.fp_div, TaskletCode.int_sdiv),
            "minimum": ("min", CMathFunction.fmin, TaskletCode.int_smin),
            "maximum": ("max", CMathFunction.fmax, TaskletCode.int_smax),
        }

        if ufunc_name not in op_map:
            raise NotImplementedError(f"{ufunc_name}.outer not supported")

        op_name, fp_opcode, int_opcode = op_map[ufunc_name]

        arg0 = node.args[0]
        arg1 = node.args[1]

        res_a = self.parse_arg(arg0)
        res_b = self.parse_arg(arg1)

        if not res_a[0]:
            left_name = self.visit(arg0)
            arg0 = ast.Name(id=left_name)
            res_a = self.parse_arg(arg0)

        if not res_b[0]:
            right_name = self.visit(arg1)
            arg1 = ast.Name(id=right_name)
            res_b = self.parse_arg(arg1)

        name_a, subset_a, shape_a, indices_a = res_a
        name_b, subset_b, shape_b, indices_b = res_b

        if not name_a or not name_b:
            raise NotImplementedError("Could not resolve ufunc outer operands")

        def get_flattened_size_expr(shapes):
            if not shapes:
                return "1"
            size_expr = str(shapes[0])
            for s in shapes[1:]:
                size_expr = f"({size_expr} * {str(s)})"
            return size_expr

        m_expr = get_flattened_size_expr(shape_a)
        n_expr = get_flattened_size_expr(shape_b)

        dtype = self._ev.type_system.promote(name_a, name_b)

        is_int = dtype.primitive_type in [
            PrimitiveType.Int64,
            PrimitiveType.Int32,
            PrimitiveType.Int8,
            PrimitiveType.Int16,
            PrimitiveType.UInt64,
            PrimitiveType.UInt32,
            PrimitiveType.UInt8,
            PrimitiveType.UInt16,
        ]

        tmp_name = self._create_array_temp([m_expr, n_expr], dtype)

        i_var = self.builder.find_new_name("_outer_i_")
        j_var = self.builder.find_new_name("_outer_j_")

        if not self.builder.exists(i_var):
            self.builder.add_container(i_var, Scalar(PrimitiveType.Int64), False)
            self.container_table[i_var] = Scalar(PrimitiveType.Int64)
        if not self.builder.exists(j_var):
            self.builder.add_container(j_var, Scalar(PrimitiveType.Int64), False)
            self.container_table[j_var] = Scalar(PrimitiveType.Int64)

        def compute_linear_index(name, subset, indices, loop_var):
            if not indices:
                return loop_var

            if name in self.tensor_table:
                info = self.tensor_table[name]
                shapes = info.shape
                ndim = len(shapes)
            else:
                shapes = []
                ndim = 0

            if ndim == 0:
                return loop_var

            strides = []
            current_stride = "1"
            for i in range(ndim - 1, -1, -1):
                strides.insert(0, current_stride)
                if i > 0:
                    dim_size = shapes[i] if i < len(shapes) else f"_{name}_shape_{i}"
                    if current_stride == "1":
                        current_stride = str(dim_size)
                    else:
                        current_stride = f"({current_stride} * {dim_size})"

            terms = []
            loop_var_used = False

            for i, idx in enumerate(indices):
                stride = strides[i] if i < len(strides) else "1"
                start = subset[i] if i < len(subset) else "0"

                if isinstance(idx, ast.Slice):
                    if stride == "1":
                        term = f"({start} + {loop_var})"
                    else:
                        term = f"(({start} + {loop_var}) * {stride})"
                    loop_var_used = True
                else:
                    if stride == "1":
                        term = start
                    else:
                        term = f"({start} * {stride})"

                terms.append(term)

            if not terms:
                return loop_var

            result = terms[0]
            for t in terms[1:]:
                result = f"({result} + {t})"

            return result

        self.builder.begin_for(i_var, "0", m_expr, "1")
        self.builder.begin_for(j_var, "0", n_expr, "1")

        block = self.builder.add_block()

        t_a = self.builder.add_access(block, name_a)
        t_b = self.builder.add_access(block, name_b)
        t_c = self.builder.add_access(block, tmp_name)

        if ufunc_name in ["minimum", "maximum"]:
            if is_int:
                t_task = self.builder.add_tasklet(
                    block, int_opcode, ["_in1", "_in2"], ["_out"]
                )
            else:
                t_task = self.builder.add_cmath(block, fp_opcode, dtype.primitive_type)
        else:
            tasklet_code = int_opcode if is_int else fp_opcode
            t_task = self.builder.add_tasklet(
                block, tasklet_code, ["_in1", "_in2"], ["_out"]
            )

        a_index = compute_linear_index(name_a, subset_a, indices_a, i_var)
        b_index = compute_linear_index(name_b, subset_b, indices_b, j_var)

        self.builder.add_memlet(block, t_a, "void", t_task, "_in1", a_index)
        self.builder.add_memlet(block, t_b, "void", t_task, "_in2", b_index)

        flat_index = f"(({i_var}) * ({n_expr}) + ({j_var}))"
        self.builder.add_memlet(block, t_task, "_out", t_c, "void", flat_index)

        self.builder.end_for()
        self.builder.end_for()

        return tmp_name

    def _handle_numpy_any(self, node, func_name):
        """Handle np.any(arr): truthy if any element is truthy.

        Implemented as the maximum over the mask cast to float (1.0/0.0). The
        cast is required because the max reduction's identity element is -inf,
        which is not a valid value for a boolean/integer array.
        """
        return self._reduce_mask(node, "max")

    def _handle_numpy_all(self, node, func_name):
        """Handle np.all(arr): truthy iff all elements are truthy.

        Implemented as the minimum over the mask cast to float (1.0/0.0).
        """
        return self._reduce_mask(node, "min")

    def _reduce_mask(self, node, reduce_op):
        if len(node.args) < 1:
            raise ValueError("np.any/np.all require an array argument")
        mask_name = self.visit(node.args[0])
        if mask_name not in self.tensor_table:
            raise ValueError(
                f"np.any/np.all argument must resolve to an array, got {mask_name}"
            )
        float_name = self._cast_array(mask_name, Scalar(PrimitiveType.Double))
        reduce_node = ast.Call(
            func=node.func,
            args=[ast.Name(id=float_name, ctx=ast.Load())],
            keywords=[],
        )
        return self._handle_numpy_reduce(reduce_node, reduce_op)

    def _handle_numpy_reduce(self, node, func_name):
        """Handle np.sum, np.max, np.min, np.mean, np.std."""
        args = node.args
        keywords = {kw.arg: kw.value for kw in node.keywords}

        array_node = args[0]
        array_name = self.visit(array_node)

        if array_name not in self.tensor_table:
            raise ValueError(f"Reduction input must be an array, got {array_name}")

        # NumPy computes mean and std of integer and boolean arrays in float64, of float arrays in their own precision
        if func_name in ("mean", "std"):
            element_type = self._ev._element_type(array_name)
            if element_type.primitive_type not in FLOAT_PRIMITIVE_TYPES:
                float64_type = Scalar(PrimitiveType.Double)
                array_name = self._cast_array(array_name, float64_type)

        input_tensor = self.tensor_table[array_name]
        input_shape = input_tensor.shape
        ndim = len(input_shape)

        axis = None
        if len(args) > 1:
            axis = args[1]
        elif "axis" in keywords:
            axis = keywords["axis"]

        keepdims = False
        if "keepdims" in keywords:
            keepdims_node = keywords["keepdims"]
            if isinstance(keepdims_node, ast.Constant):
                keepdims = bool(keepdims_node.value)

        axes = []
        if axis is None:
            axes = list(range(ndim))
        elif isinstance(axis, ast.Constant):
            val = _literal_int(axis)
            if val is not None:
                if val < 0:
                    val += ndim
                axes = [val]
        elif isinstance(axis, ast.Tuple):
            for elt in axis.elts:
                val = _literal_int(elt)
                if val is not None:
                    if val < 0:
                        val += ndim
                    axes.append(val)
        elif isinstance(axis, ast.UnaryOp):
            val = _literal_int(axis)
            if val is None:
                raise NotImplementedError("Reduction axis must be an integer")
            if val < 0:
                val += ndim
            axes = [val]
        else:
            try:
                val = int(self.visit(axis))
                if val < 0:
                    val += ndim
                axes = [val]
            except:
                raise NotImplementedError("Dynamic axis not supported")

        output_shape = []
        for i in range(ndim):
            if i in axes:
                if keepdims:
                    output_shape.append("1")
            else:
                output_shape.append(input_shape[i])

        dtype = self._ev._element_type(array_name)

        if not output_shape:
            tmp_name = f"_tmp_{self._get_unique_id()}"
            self.builder.add_container(tmp_name, dtype, False)
            self.container_table[tmp_name] = dtype
            self.tensor_table[tmp_name] = Tensor(dtype, [])
        else:
            output_strides = self._compute_strides(output_shape, "C")
            tmp_name = self._create_array_temp(
                output_shape, dtype, strides=output_strides
            )

        output_tensor = self.tensor_table[tmp_name]
        self.builder.add_reduce_op(
            func_name, array_name, input_tensor, tmp_name, output_tensor, axes, keepdims
        )

        return tmp_name

    def _handle_numpy_arg(self, node, func_name):
        """Handle np.argmax(a, axis=None, keepdims=False) and np.argsort(a, axis=-1, kind=...), into Int64 indices.

        argsort sorts stably, a valid result for every kind, with NaNs last. Without an axis, both take a 1-D array.
        """
        keywords = {kw.arg: kw.value for kw in node.keywords}
        array_name = self.visit(node.args[0])
        if array_name not in self.tensor_table:
            raise ValueError(f"np.{func_name} input must be an array, got {array_name}")
        input_tensor = self.tensor_table[array_name]
        input_shape = input_tensor.shape
        ndim = len(input_shape)

        axis = node.args[1] if len(node.args) > 1 else keywords.get("axis")
        if axis is None and func_name == "argsort":
            axis = ast.Constant(value=-1)
        if axis is None or (isinstance(axis, ast.Constant) and axis.value is None):
            if ndim != 1:
                raise NotImplementedError(
                    f"np.{func_name} over a flattened {ndim}-D array"
                )
            axis_value = 0
        else:
            try:
                axis_value = int(ast.literal_eval(axis))
            except (TypeError, ValueError):
                raise NotImplementedError(f"np.{func_name} along a dynamic axis")
        if not -ndim <= axis_value < ndim:
            raise ValueError(
                f"np.{func_name}: axis {axis_value} is out of bounds for {ndim} dimensions"
            )
        axis_value %= ndim

        keepdims = False
        if func_name == "argmax" and "keepdims" in keywords:
            if not isinstance(keywords["keepdims"], ast.Constant):
                raise NotImplementedError("np.argmax with a dynamic keepdims")
            keepdims = bool(keywords["keepdims"].value)

        if func_name == "argsort":
            output_shape = list(input_shape)
        else:
            output_shape = [
                ("1" if keepdims else None) if i == axis_value else dim
                for i, dim in enumerate(input_shape)
            ]
            output_shape = [dim for dim in output_shape if dim is not None]

        dtype = Scalar(PrimitiveType.Int64)
        if not output_shape:
            tmp_name = f"_tmp_{self._get_unique_id()}"
            self.builder.add_container(tmp_name, dtype, False)
            self.container_table[tmp_name] = dtype
            self.tensor_table[tmp_name] = Tensor(dtype, [])
        else:
            tmp_name = self._create_array_temp(
                output_shape, dtype, strides=self._compute_strides(output_shape, "C")
            )
        self.builder.add_reduce_op(
            func_name,
            array_name,
            input_tensor,
            tmp_name,
            self.tensor_table[tmp_name],
            [axis_value],
            keepdims,
        )
        return tmp_name

    # ========== Einsum Operations ==========

    def _parse_einsum_subscripts(self, subscripts, operand_shapes):
        """Parse einsum subscripts string and return parsed components.

        Args:
            subscripts: Einsum notation string, e.g., "ij,jk->ik" or "ij,jk"
            operand_shapes: List of shapes for each operand

        Returns:
            Tuple of (input_subscripts, output_subscripts, index_to_dim)
            - input_subscripts: List of index strings per operand, e.g., ["ij", "jk"]
            - output_subscripts: Output index string, e.g., "ik"
            - index_to_dim: Dict mapping index char to dimension size string
        """
        # Remove whitespace
        subscripts = subscripts.replace(" ", "")

        # Split into inputs and output
        if "->" in subscripts:
            input_part, output_subscripts = subscripts.split("->")
        else:
            input_part = subscripts
            output_subscripts = None  # Implicit output

        # Split inputs by comma
        input_subscripts = input_part.split(",")

        if len(input_subscripts) != len(operand_shapes):
            raise ValueError(
                f"Number of operands ({len(operand_shapes)}) does not match "
                f"number of subscripts ({len(input_subscripts)})"
            )

        # Map each index to its dimension size
        index_to_dim = {}
        for subscript, shape in zip(input_subscripts, operand_shapes):
            if len(subscript) != len(shape):
                raise ValueError(
                    f"Subscript '{subscript}' has {len(subscript)} indices but "
                    f"operand has {len(shape)} dimensions"
                )
            for idx_char, dim_size in zip(subscript, shape):
                if idx_char in index_to_dim:
                    # Validate dimensions match (at least symbolically)
                    existing = index_to_dim[idx_char]
                    if str(existing) != str(dim_size):
                        # Could be symbolic - just warn or trust the user
                        pass
                else:
                    index_to_dim[idx_char] = dim_size

        # Compute implicit output if not provided
        if output_subscripts is None:
            output_subscripts = self._compute_implicit_output(input_subscripts)

        return input_subscripts, output_subscripts, index_to_dim

    def _compute_implicit_output(self, input_subscripts):
        """Compute implicit output indices (sorted indices appearing exactly once).

        Args:
            input_subscripts: List of index strings, e.g., ["ij", "jk"]

        Returns:
            Output index string with sorted non-contracted indices, e.g., "ik"
        """
        counts = {}
        for subscript in input_subscripts:
            for idx in subscript:
                counts[idx] = counts.get(idx, 0) + 1

        # Output = sorted indices with count == 1 (non-contracted)
        return "".join(sorted(idx for idx, cnt in counts.items() if cnt == 1))

    def _handle_numpy_einsum(self, node, func_name):
        """Handle np.einsum(subscripts, *operands) calls.

        Parses the subscripts string to extract index structure, computes output
        shape, and emits an EinsumNode to the IR.
        """
        if len(node.args) < 2:
            raise ValueError("np.einsum requires at least subscripts and one operand")

        # First argument is the subscripts string
        subscripts_arg = node.args[0]
        if not isinstance(subscripts_arg, ast.Constant) or not isinstance(
            subscripts_arg.value, str
        ):
            raise NotImplementedError("np.einsum subscripts must be a string literal")
        subscripts = subscripts_arg.value

        # Remaining arguments are operands
        operand_nodes = node.args[1:]
        operand_names = [self.visit(op) for op in operand_nodes]

        # Validate all operands are in tensor_table
        for name in operand_names:
            if name not in self.tensor_table:
                raise ValueError(f"Einsum operand '{name}' not found in tensor_table")

        # Get shapes for all operands
        operand_shapes = [self.tensor_table[name].shape for name in operand_names]

        # Parse subscripts
        input_subscripts, output_subscripts, index_to_dim = (
            self._parse_einsum_subscripts(subscripts, operand_shapes)
        )

        # Build dimension specs: (indvar, init, bound) for each unique index
        # Collect all unique indices in order of first appearance
        seen_indices = []
        for subscript in input_subscripts:
            for idx in subscript:
                if idx not in seen_indices:
                    seen_indices.append(idx)

        # Remap the (single-letter) einsum indices to collision-safe symbol
        # names. A bare letter like 'e' or 'i' is parsed by the symbolic engine
        # as a reserved constant (Euler's number / imaginary unit) rather than a
        # symbol, which breaks the EinsumNode index/indvar matching. Use unique
        # opaque names instead.
        idx_map = {c: f"__einidx_{k}" for k, c in enumerate(seen_indices)}

        dims = []
        for idx in seen_indices:
            dims.append((idx_map[idx], "0", str(index_to_dim[idx])))

        # Build output indices (the index variables for output dimensions)
        out_indices = [idx_map[idx] for idx in output_subscripts]

        # Build input indices for each operand
        in_indices = [
            [idx_map[idx] for idx in subscript] for subscript in input_subscripts
        ]

        # Compute output shape from output subscripts
        output_shape = [str(index_to_dim[idx]) for idx in output_subscripts]

        # Determine element type (promote from inputs)
        dtype = self._ev.type_system.promote_many(operand_names)

        # Create output container
        if output_shape:
            output_strides = self._compute_strides(output_shape, "C")
            tmp_name = self._create_array_temp(
                output_shape, dtype, strides=output_strides, zero_init=True
            )
        else:
            # Scalar output
            tmp_name = f"_tmp_{self._get_unique_id()}"
            self.builder.add_container(tmp_name, dtype, False)
            self.container_table[tmp_name] = dtype
            self.tensor_table[tmp_name] = Tensor(dtype, [])

        # Get tensor types for builder call
        input_types = [self.tensor_table[name] for name in operand_names]
        output_type = self.tensor_table[tmp_name]

        # Call builder.add_einsum
        self.builder.add_einsum(
            operand_names,
            tmp_name,
            dims,
            out_indices,
            in_indices,
            input_types,
            output_type,
        )

        return tmp_name

    def handle_numpy_astype(self, node, array_name):
        """Handle numpy array.astype(dtype) method calls."""
        if len(node.args) < 1:
            raise ValueError("astype requires at least one argument (dtype)")

        # Check for copy=False which we don't support (we always copy)
        for kw in node.keywords:
            if kw.arg == "copy":
                if isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    raise NotImplementedError("astype with copy=False is not supported")

        dtype_arg = node.args[0]
        target_dtype = element_type_from_ast_node(
            dtype_arg, self.container_table, self.globals_dict
        )

        if array_name not in self.tensor_table:
            raise ValueError(f"Array {array_name} not found in tensor_table")

        input_tensor = self.tensor_table[array_name]
        input_shape = input_tensor.shape
        input_strides = getattr(input_tensor, "strides", None)

        # Determine output order: preserve F-order if input is F-contiguous
        order = "C"
        if input_strides and len(input_strides) >= 2 and len(input_shape) >= 2:
            # F-order: first stride is 1, subsequent strides are products of preceding dims
            f_strides = self._compute_strides(input_shape, "F")
            if input_strides == f_strides:
                order = "F"

        output_strides = self._compute_strides(input_shape, order)
        tmp_name = self._create_array_temp(
            input_shape, target_dtype, strides=output_strides
        )

        output_tensor = self.tensor_table[tmp_name]
        self.builder.add_cast_op(array_name, input_tensor, tmp_name, output_tensor)

        return tmp_name

    def _handle_numpy_copy_func(self, node, func_name):
        """Handle np.copy(arr) - function form of the array .copy() method.

        The argument may be an arbitrary array expression (e.g. a gather like
        ``np.copy(domain.e[region_elems])``); resolve it to an array container
        first, then reuse the method-form copy.
        """
        if len(node.args) < 1:
            raise ValueError("np.copy requires an array argument")
        array_name = self.visit(node.args[0])
        if array_name not in self.tensor_table:
            raise ValueError(
                f"np.copy argument must resolve to an array, got {array_name}"
            )
        return self.handle_numpy_copy(node, array_name)

    def handle_numpy_copy(self, node, array_name):
        """Handle numpy array.copy() method calls using memcpy."""
        if array_name not in self.tensor_table:
            raise ValueError(f"Array {array_name} not found in tensor_table")
        input_tensor = self.tensor_table[array_name]
        input_shape = input_tensor.shape
        input_strides = getattr(input_tensor, "strides", None)

        element_type = Scalar(PrimitiveType.Double)
        if array_name in self.container_table:
            sym_type = self.container_table[array_name]
            if isinstance(sym_type, Pointer) and sym_type.has_pointee_type():
                element_type = sym_type.pointee_type

        # Determine output order: preserve F-order if input is F-contiguous
        order = "C"
        if input_strides and len(input_strides) >= 2 and len(input_shape) >= 2:
            f_strides = self._compute_strides(input_shape, "F")
            if input_strides == f_strides:
                order = "F"

        output_strides = self._compute_strides(input_shape, order)
        tmp_name = self._create_array_temp(
            input_shape, element_type, strides=output_strides
        )

        output_tensor = self.tensor_table[tmp_name]
        # Workaround: "assign-op"
        self.builder.add_cast_op(array_name, input_tensor, tmp_name, output_tensor)

        return tmp_name

    def _get_contiguous_output_strides(self, shape, input_strides):
        """Get contiguous output strides, preserving C or F order if input is contiguous.

        For non-contiguous input strides (e.g., from slices), returns C-order strides.
        This ensures output allocation matches the stride pattern.

        Args:
            shape: Output shape
            input_strides: Strides from input tensor

        Returns:
            List of stride expressions for a contiguous output array
        """
        if not shape or not input_strides:
            return self._compute_strides(shape, "C")

        # Preserve order if contiguous, otherwise default to C-order
        c_strides = self._compute_strides(shape, "C")
        if input_strides == c_strides:
            return c_strides
        f_strides = self._compute_strides(shape, "F")
        if input_strides == f_strides:
            return f_strides
        return c_strides

    def _compute_strides(self, shape, order="C"):
        """Compute strides for a given shape and memory order.

        Args:
            shape: List of dimension sizes
            order: "C" for row-major (default), "F" for column-major

        Returns:
            List of stride expressions as strings
        """
        if not shape:
            return []

        ndim = len(shape)
        strides = []

        if order == "F":
            # Column-major (Fortran order): stride[i] = product of shape[:i]
            for dim_idx in range(ndim):
                if dim_idx == 0:
                    strides.append("1")
                else:
                    # Wrap each shape in parens to ensure correct precedence
                    prefix_shapes = [f"({s})" for s in shape[:dim_idx]]
                    if len(prefix_shapes) == 1:
                        strides.append(prefix_shapes[0])
                    else:
                        strides.append("(" + " * ".join(prefix_shapes) + ")")
        else:
            # Row-major (C order): stride[i] = product of shape[i+1:]
            for dim_idx in range(ndim):
                if dim_idx == ndim - 1:
                    strides.append("1")
                else:
                    # Wrap each shape in parens to ensure correct precedence
                    suffix_shapes = [f"({s})" for s in shape[dim_idx + 1 :]]
                    if len(suffix_shapes) == 1:
                        strides.append(suffix_shapes[0])
                    else:
                        strides.append("(" + " * ".join(suffix_shapes) + ")")

        return strides

    def _exprs_equal(self, a: object, b: object) -> bool:
        """Return True if two stride/shape expressions are mathematically equal.

        Stride expressions are produced by different code paths with different
        formatting (e.g. ``"(_s1 * _s2)"`` vs ``"((_s1) * (_s2))"``) and may
        contain additions, so a purely textual comparison is insufficient. Fall
        back to symbolic comparison via sympy, forcing every identifier to a
        plain symbol so reserved names (``N``, ``E``, ``I``, ...) are not given
        special meaning.
        """
        a_text, b_text = str(a), str(b)
        if a_text.replace(" ", "") == b_text.replace(" ", ""):
            return True
        try:
            import re
            import sympy
            from sympy.parsing.sympy_parser import (
                convert_xor,
                parse_expr,
                standard_transformations,
            )

            names = set(re.findall(r"[A-Za-z_]\w*", a_text + " " + b_text))
            local_dict: dict[str, object] = {n: sympy.Symbol(n) for n in names}
            transformations = standard_transformations + (convert_xor,)
            expr_a = parse_expr(a_text, local_dict, transformations)
            expr_b = parse_expr(b_text, local_dict, transformations)
            if not isinstance(expr_a, sympy.Expr) or not isinstance(expr_b, sympy.Expr):
                return False
            return sympy.simplify(expr_a - expr_b) == 0
        except Exception:
            return False

    def _strides_equal(self, a_strides, b_strides):
        """Compare two stride lists element-wise up to mathematical equality."""
        if len(a_strides) != len(b_strides):
            return False
        return all(self._exprs_equal(a, b) for a, b in zip(a_strides, b_strides))

    def _is_contiguous(self, shape, strides):
        """Check if strides represent a contiguous (C or F order) layout."""
        if not shape or not strides:
            return True

        c_strides = self._compute_strides(shape, "C")
        if self._strides_equal(strides, c_strides):
            return True
        f_strides = self._compute_strides(shape, "F")
        return self._strides_equal(strides, f_strides)

    def _create_array_temp(
        self,
        shape,
        dtype,
        zero_init=False,
        ones_init=False,
        shapes_runtime=None,
        strides=None,
    ):
        """Create a temporary array."""
        tmp_name = f"_tmp_{self._get_unique_id()}"

        # Handle 0-dimensional arrays as scalars
        if not shape or (len(shape) == 0):
            self.builder.add_container(tmp_name, dtype, False)
            self.container_table[tmp_name] = dtype
            self.tensor_table[tmp_name] = Tensor(dtype, [])

            if zero_init:
                self.builder.add_assignment(
                    tmp_name,
                    "0.0" if dtype.primitive_type == PrimitiveType.Double else "0",
                )
            elif ones_init:
                self.builder.add_assignment(
                    tmp_name,
                    "1.0" if dtype.primitive_type == PrimitiveType.Double else "1",
                )

            return tmp_name

        # Calculate size - wrap each dimension in parentheses to ensure correct
        # parsing when dimensions are expressions like "-2 + _s0"
        size_str = "1"
        for dim in shape:
            size_str = f"({size_str} * ({dim}))"

        element_size = self.builder.get_sizeof(dtype)
        total_size = f"({size_str} * {element_size})"

        # Use provided strides or compute C-order strides
        if strides is None:
            strides = self._compute_strides(shape, "C")

        # Create pointer
        ptr_type = Pointer(dtype)
        self.builder.add_container(tmp_name, ptr_type, False)
        self.container_table[tmp_name] = ptr_type
        tensor_entry = Tensor(dtype, shape, strides, "0")
        if shapes_runtime is not None:
            self.shapes_runtime_info[tmp_name] = shapes_runtime
        self.tensor_table[tmp_name] = tensor_entry

        # Try to hoist allocation to function entry
        init_type = (
            ManagedMemoryHandler.INIT_ZERO
            if zero_init
            else ManagedMemoryHandler.INIT_NONE
        )
        if not ones_init and self.memory_handler.allocate(
            tmp_name, ptr_type, total_size, init=init_type
        ):
            pass  # Allocation registered for hoisting
        else:
            # Emit allocation immediately (size depends on loop variables or needs loop init)
            self._emit_malloc(
                tmp_name, total_size, ptr_type, zero_init, ones_init, size_str, dtype
            )

        return tmp_name

    def _emit_malloc(
        self, tmp_name, total_size, ptr_type, zero_init, ones_init, size_str, dtype
    ):
        """Emit malloc and optional initialization for a temporary array."""
        block1 = self.builder.add_block()
        t_malloc = self.builder.add_malloc(block1, total_size)
        t_ptr1 = self.builder.add_access(block1, tmp_name)
        self.builder.add_memlet(block1, t_malloc, "_ret", t_ptr1, "void", "", ptr_type)

        if zero_init:
            block2 = self.builder.add_block()
            t_memset = self.builder.add_memset(block2, "0", total_size)
            t_ptr2 = self.builder.add_access(block2, tmp_name)
            self.builder.add_memlet(
                block2, t_ptr2, "void", t_memset, "_ptr", "", ptr_type
            )
        elif ones_init:
            loop_var = f"_i_{self._get_unique_id()}"
            if not self.builder.exists(loop_var):
                self.builder.add_container(loop_var, Scalar(PrimitiveType.Int64), False)
                self.container_table[loop_var] = Scalar(PrimitiveType.Int64)

            self.builder.begin_for(loop_var, "0", size_str, "1")

            val = "1.0"
            if dtype.primitive_type in [
                PrimitiveType.Int64,
                PrimitiveType.Int32,
                PrimitiveType.Int8,
                PrimitiveType.Int16,
                PrimitiveType.UInt64,
                PrimitiveType.UInt32,
                PrimitiveType.UInt8,
                PrimitiveType.UInt16,
            ]:
                val = "1"

            block_assign = self.builder.add_block()
            t_const = self.builder.add_constant(block_assign, val, dtype)
            t_arr = self.builder.add_access(block_assign, tmp_name)

            t_task = self.builder.add_tasklet(
                block_assign, TaskletCode.assign, ["_in"], ["_out"]
            )
            self.builder.add_memlet(
                block_assign, t_const, "void", t_task, "_in", "", dtype
            )
            self.builder.add_memlet(
                block_assign, t_task, "_out", t_arr, "void", loop_var
            )

            self.builder.end_for()

    def _compute_linear_index(self, indices, shapes, array_name, ndim):
        """Compute linear index from multi-dimensional indices.

        Uses strides from tensor_table if available (supporting F-order arrays),
        otherwise falls back to computing strides assuming C-order.
        """
        if ndim == 0:
            return "0"

        # Try to get strides from tensor_table
        strides = None
        if array_name in self.tensor_table:
            tensor_info = self.tensor_table[array_name]
            if hasattr(tensor_info, "strides") and tensor_info.strides:
                strides = tensor_info.strides

        if strides and len(strides) == ndim:
            # Use explicit strides from tensor_table
            linear_index = ""
            for i in range(ndim):
                stride = strides[i]
                if stride == "1":
                    term = str(indices[i])
                else:
                    term = f"(({indices[i]}) * ({stride}))"

                if i == 0:
                    linear_index = term
                else:
                    linear_index = f"({linear_index} + {term})"
            return linear_index
        else:
            # Fall back to C-order (row-major) stride computation
            linear_index = ""
            for i in range(ndim):
                term = str(indices[i])
                for j in range(i + 1, ndim):
                    shape_val = (
                        shapes[j] if j < len(shapes) else f"_{array_name}_shape_{j}"
                    )
                    term = f"(({term}) * {shape_val})"

                if i == 0:
                    linear_index = term
                else:
                    linear_index = f"({linear_index} + {term})"

            return linear_index

    def _compute_broadcast_shape(self, shape_a, shape_b):
        """Compute the broadcast output shape following NumPy broadcasting rules."""
        if not shape_a:
            return shape_b
        if not shape_b:
            return shape_a

        max_ndim = max(len(shape_a), len(shape_b))
        padded_a = ["1"] * (max_ndim - len(shape_a)) + [str(s) for s in shape_a]
        padded_b = ["1"] * (max_ndim - len(shape_b)) + [str(s) for s in shape_b]

        result = []
        for a, b in zip(padded_a, padded_b):
            if a == "1":
                result.append(b)
            elif b == "1":
                result.append(a)
            elif a == b:
                result.append(a)
            else:
                result.append(a)

        return result

    def _needs_broadcast(self, input_shape, output_shape):
        """Check if input shape needs broadcasting to match output shape."""
        if len(input_shape) != len(output_shape):
            return True
        for in_dim, out_dim in zip(input_shape, output_shape):
            if str(in_dim) != str(out_dim):
                return True
        return False

    def _compute_broadcast_strides(self, input_shape, input_strides, output_shape):
        """Compute strides for broadcasting input to output shape.

        For broadcast dimensions (size 1), stride is set to 0 so the same
        value is repeated. This enables stride-based broadcasting without copying.
        """
        # Pad input shape and strides on the left to match output ndim
        ndim_diff = len(output_shape) - len(input_shape)
        padded_shape = ["1"] * ndim_diff + [str(s) for s in input_shape]
        padded_strides = ["0"] * ndim_diff + [str(s) for s in input_strides]

        broadcast_strides = []
        for in_dim, in_stride, out_dim in zip(
            padded_shape, padded_strides, output_shape
        ):
            # Only use stride 0 when input dimension is exactly "1" (broadcast case).
            # For other cases (including symbolic dimensions that may be equal at runtime),
            # keep the original stride.
            if str(in_dim) == "1" and str(out_dim) != "1":
                # Broadcast dimension: use stride 0
                broadcast_strides.append("0")
            else:
                # Non-broadcast dimension or potentially equal symbolic dimensions:
                # keep original stride
                broadcast_strides.append(in_stride)

        return broadcast_strides

    def _shape_to_runtime_expr(self, shape_node):
        """Convert a shape expression AST node to a runtime-evaluable string."""
        if isinstance(shape_node, ast.Constant):
            return str(shape_node.value)
        elif isinstance(shape_node, ast.Name):
            return shape_node.id
        elif isinstance(shape_node, ast.BinOp):
            left = self._shape_to_runtime_expr(shape_node.left)
            right = self._shape_to_runtime_expr(shape_node.right)
            op = self.visit(shape_node.op)
            return f"({left} {op} {right})"
        elif isinstance(shape_node, ast.UnaryOp):
            operand = self._shape_to_runtime_expr(shape_node.operand)
            if isinstance(shape_node.op, ast.USub):
                return f"(-{operand})"
            elif isinstance(shape_node.op, ast.UAdd):
                return operand
            else:
                return self.visit(shape_node)
        elif isinstance(shape_node, ast.Subscript):
            val = shape_node.value
            if isinstance(val, ast.Attribute) and val.attr == "shape":
                if isinstance(val.value, ast.Name):
                    arr_name = val.value.id
                    if isinstance(shape_node.slice, ast.Constant):
                        idx = shape_node.slice.value
                        if isinstance(idx, int) and arr_name in self.tensor_table:
                            shapes = self.tensor_table[arr_name].shape
                            if idx < len(shapes):
                                return shapes[idx]
                        return f"{arr_name}.shape[{idx}]"
            return self.visit(shape_node)
        elif isinstance(shape_node, ast.Tuple):
            return [self._shape_to_runtime_expr(elt) for elt in shape_node.elts]
        elif isinstance(shape_node, ast.List):
            return [self._shape_to_runtime_expr(elt) for elt in shape_node.elts]
        else:
            return self.visit(shape_node)

    # ========== Type Casting Helpers ==========

    def _cast_scalar(self, name, target_type):
        """
        Cast a scalar value to a different type using an assign tasklet.

        The backend detects the specific conversion (fpext, sitofp, etc.)
        from the type mismatch between input and output.

        Args:
            name: Name of the scalar to cast
            target_type: Target element type (Scalar)

        Returns:
            Name of the casted scalar (or original if no cast needed)
        """
        ts = self._ev.type_system
        literal_type = (
            ts.literal_string_type(name, use_defaults=False)
            if ts.is_weak_literal(name)
            else None
        )
        current_type = literal_type or self._ev._element_type(name)
        if (
            literal_type is None
            and current_type.primitive_type == target_type.primitive_type
        ):
            return name

        cast_name = f"_cast_{self._get_unique_id()}"
        self.builder.add_container(cast_name, target_type, False)
        self.container_table[cast_name] = target_type
        self.tensor_table[cast_name] = Tensor(target_type, [])

        block = self.builder.add_block()
        if literal_type is not None:
            t_src = self.builder.add_constant(block, name, literal_type)
            src_sub = ""
        else:
            t_src, src_sub = self._add_read(block, name)
        t_dst = self.builder.add_access(block, cast_name)
        t_task = self.builder.add_tasklet(block, TaskletCode.assign, ["_in"], ["_out"])
        self.builder.add_memlet(block, t_src, "void", t_task, "_in", src_sub)
        self.builder.add_memlet(block, t_task, "_out", t_dst, "void", "")

        return cast_name

    def _cast_array(self, name, target_type):
        """
        Cast an array to a different element type using the CastNode library node.

        This is an elementwise cast operation that creates a new array.
        Reuses the same infrastructure as handle_numpy_astype().

        Args:
            name: Name of the array to cast
            target_type: Target element type (Scalar)

        Returns:
            Name of the casted array (or original if no cast needed)
        """
        current_type = self._ev._element_type(name)
        if current_type.primitive_type == target_type.primitive_type:
            return name

        src_tensor = self.tensor_table[name]

        # Create output array with same shape but new dtype
        # Preserve strides order (C or F contiguous)
        output_strides = self._get_contiguous_output_strides(
            src_tensor.shape, src_tensor.strides
        )
        tmp_name = self._create_array_temp(
            src_tensor.shape, target_type, strides=output_strides
        )
        tmp_tensor = self.tensor_table[tmp_name]

        # Use existing cast infrastructure (CastNode)
        self.builder.add_cast_op(name, src_tensor, tmp_name, tmp_tensor)

        return tmp_name

    def _cast_to_type(self, name, target_type):
        """
        Cast an operand (scalar or array) to the target type.

        Dispatches to _cast_scalar or _cast_array based on whether
        the operand is in tensor_table (includes 0-d arrays).

        Args:
            name: Name of the operand to cast
            target_type: Target element type (Scalar)

        Returns:
            Name of the casted operand (or original if no cast needed)
        """
        if name in self.tensor_table:
            # In tensor_table means it's an array (including 0-d arrays)
            return self._cast_array(name, target_type)
        else:
            # Not in tensor_table means it's a literal or Python scalar
            return self._cast_scalar(name, target_type)
