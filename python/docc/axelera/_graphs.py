"""Helpers for the rewrites of dynamo graphs."""

import torch
import torch.fx

# Significand bits of the float types, the implicit bit included: the precision of their values.
SIGNIFICAND_BITS = {
    torch.float64: 53,
    torch.float32: 24,
    torch.float16: 11,
    torch.bfloat16: 8,
    torch.float8_e4m3fn: 4,
    torch.float8_e5m2: 3,
}

# Graph metadata of an input the host computes once from parameters and buffers (see host_evaluation): the narrowest
# float type it is computed from, whose precision its values have, such as FP8 for a weight dequantized from FP8.
SOURCE_DTYPE = "docc_source_dtype"


def narrowest(dtypes) -> torch.dtype | None:
    """The float type of fewest significand bits among ``dtypes``; None if there is none."""
    floats = [dtype for dtype in dtypes if dtype in SIGNIFICAND_BITS]
    return min(floats, key=SIGNIFICAND_BITS.__getitem__) if floats else None


def mutates(node: torch.fx.Node) -> bool:
    """Whether ``node`` writes an operand in place, such as a KV cache's ``index_copy_``, whose effect is not its
    result."""
    if node.op == "call_method":
        name = node.target
    elif node.op == "call_function":
        # Python's operators are never in place under such names (operator.and_ is &, operator.iand is &=).
        if getattr(node.target, "__module__", None) in ("_operator", "operator"):
            return False
        name = getattr(node.target, "__name__", "")
    else:
        return False
    return name.endswith("_") and not name.startswith("__")


def eliminate_dead_code(graph: torch.fx.Graph) -> None:
    """Removes the nodes of ``graph`` whose results nothing uses, keeping those that write an operand in place."""
    graph.eliminate_dead_code(
        is_impure_node=lambda node: node.is_impure() or mutates(node)
    )
