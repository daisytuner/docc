"""Grouped-query attention without copies of the shared heads, for torch programs compiled for Axelera.

Models with grouped-query attention, such as Llama's and Qwen's, repeat each of the G key and value heads for the R
query heads that share it (``repeat_interleave``) before the matmuls, which copies K and V R times. Rewritten, each
group's R query heads multiply its shared head as one matrix of R times the rows:

    q @ repeat_interleave(k, R, dim).transpose(-1, -2)  ->  (q.reshape(.., G, R M, K) @ k.transpose(-1, -2)).reshape(..)
    p @ repeat_interleave(v, R, dim)                    ->  (p.reshape(.., G, R M, N) @ v).reshape(..)

This computes the same products, only reading each shared head once; and without the copy, which is addressed as
both G and H = G R heads, the program stays affine, so that the scheduler can plan it.
"""

import operator

import torch

from ._graphs import eliminate_dead_code

_MATMULS = (operator.matmul, torch.matmul, torch.bmm)


def _value(node):
    return node.meta.get("example_value") if isinstance(node, torch.fx.Node) else None


def _is_method(node, *names) -> bool:
    """Whether ``node`` calls the tensor method, or the torch function, of one of ``names``."""
    if not isinstance(node, torch.fx.Node):
        return False
    if node.op == "call_method":
        return node.target in names
    return node.op == "call_function" and any(
        node.target is getattr(torch, name, None) for name in names
    )


def _expanded_repeat(node):
    """``(x, repeats, dim)`` if ``node`` repeats ``x``'s dimension ``dim`` as Hugging Face's ``repeat_kv`` does: a new
    dimension after it, expanded to ``repeats`` and merged into it (``x[:, :, None].expand(..).reshape(..)``).
    """
    if not _is_method(node, "reshape", "view") or not _is_method(
        node.args[0], "expand"
    ):
        return None
    expand = node.args[0]
    inserted = expand.args[0]
    if not isinstance(inserted, torch.fx.Node):
        return None
    if _is_method(inserted, "unsqueeze") or (
        inserted.op == "call_function"
        and inserted.target is operator.getitem
        and isinstance(inserted.args[1], tuple)
        and all(
            index is None or index is Ellipsis or index == slice(None)
            for index in inserted.args[1]
        )
    ):
        x = inserted.args[0]
    else:
        return None
    x_value, inserted_value = _value(x), _value(inserted)
    expanded, result = _value(expand), _value(node)
    if None in (x_value, inserted_value, expanded, result) or not isinstance(
        x, torch.fx.Node
    ):
        return None
    x_shape, expanded_shape = tuple(x_value.shape), tuple(expanded.shape)
    # The one new dimension, of size 1 before expand, the only one expand changes, right after the repeated one.
    for new in range(1, len(x_shape) + 1):
        dim = new - 1
        if (
            tuple(inserted_value.shape) == (*x_shape[:new], 1, *x_shape[new:])
            and expanded_shape[:new] == x_shape[:new]
            and expanded_shape[new + 1 :] == x_shape[new:]
            and tuple(result.shape)
            == (*x_shape[:dim], x_shape[dim] * expanded_shape[new], *x_shape[new:])
        ):
            return x, expanded_shape[new], dim
    return None


def _repeat(node):
    """``(x, repeats, dim)`` if ``node`` repeats its input's heads, dim counted from the front, else None."""
    if not isinstance(node, torch.fx.Node):
        return None
    if (expanded := _expanded_repeat(node)) is not None:
        return expanded
    if (
        node.op == "call_method"
        and node.target == "repeat_interleave"
        or node.op == "call_function"
        and node.target is torch.repeat_interleave
    ):
        pass
    else:
        return None
    args = list(node.args)
    x = args[0]
    repeats = args[1] if len(args) > 1 else node.kwargs.get("repeats")
    dim = args[2] if len(args) > 2 else node.kwargs.get("dim")
    value = _value(x)
    if not isinstance(repeats, int) or not isinstance(dim, int) or value is None:
        return None
    return x, repeats, dim % value.dim()


def _transposes_last(node) -> bool:
    """Whether ``node`` swaps the last two dimensions of its input."""
    if (
        node.op == "call_method"
        and node.target == "transpose"
        or node.op == "call_function"
        and node.target is torch.transpose
    ):
        dims = node.args[1:3]
    else:
        return False
    value = _value(node.args[0])
    if value is None or len(dims) != 2:
        return False
    return sorted(d % value.dim() for d in dims) == [value.dim() - 2, value.dim() - 1]


def _grouped(graph: torch.fx.Graph, node: torch.fx.Node) -> bool:
    """Rewrites the matmul ``node`` if its second operand repeats shared heads; whether it did."""
    if node.op != "call_function" or node.target not in _MATMULS or len(node.args) != 2:
        return False
    a, b = node.args
    transposed = isinstance(b, torch.fx.Node) and _transposes_last(b)
    repeated = _repeat(b.args[0] if transposed else b)
    a_value, result = _value(a), _value(node)
    if repeated is None or a_value is None or result is None:
        return False
    x, repeats, dim = repeated
    x_value = _value(x)
    # The heads are the third dimension from the end, as in (heads, rows, columns) or (batch, heads, rows, columns).
    if (
        a_value.dim() < 3
        or a_value.dim() != x_value.dim()
        or dim != a_value.dim() - 3
        or a_value.shape[dim] != x_value.shape[dim] * repeats
        or tuple(a_value.shape[:dim]) != tuple(x_value.shape[:dim])
    ):
        return False
    lead = tuple(a_value.shape[:dim])
    groups, rows, inner = x_value.shape[dim], a_value.shape[-2], a_value.shape[-1]
    with graph.inserting_before(node):
        grouped_a = graph.call_method(
            "reshape", (a, (*lead, groups, repeats * rows, inner))
        )
        shared = graph.call_method("transpose", (x, -1, -2)) if transposed else x
        product = graph.call_function(operator.matmul, (grouped_a, shared))
        restored = graph.call_method("reshape", (product, tuple(result.shape)))
    node.replace_all_uses_with(restored)
    graph.erase_node(node)
    return True


def rewrite(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """A copy of ``gm`` whose matmuls with repeated shared heads multiply the shared heads, or ``gm`` itself if it has
    none. Dynamo still inspects ``gm`` after its backend returns, so it is left as it is.
    """
    graph = torch.fx.Graph()
    graph.output(graph.graph_copy(gm.graph, {}))
    changed = False
    for node in list(graph.nodes):
        changed |= _grouped(graph, node)
    if not changed:
        return gm
    eliminate_dead_code(graph)
    graph.lint()
    return torch.fx.GraphModule(gm, graph)
