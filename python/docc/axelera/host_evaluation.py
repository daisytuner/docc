"""Evaluates the parts of a dynamo graph the AI cores cannot or need not compute on the host, with PyTorch.

Three kinds of tensors are computed on the host, each passed to the program as an input of its own:

- **Constants** depend on no per-call input, only on literals and the model's parameters and buffers. Models build
  them from shapes and buffers: causal masks from aranges and comparisons, the positions of the tokens, the cos and
  sin tables of rotary embeddings from ``inv_freq``. They are the same on every call, so they are computed once, and
  again only when a parameter or buffer they read changes, rather than on the AI cores, whose DPU has no comparisons
  and no select. A loaded module keeps them in DDR, as the prepared weights.
- **Gathers**, such as embedding lookups, read rows at addresses given by the data, the token ids. Datapaths stream
  only addresses known when the module is compiled, so the host looks the rows up on every call, and the program takes
  the rows instead of the ids and the table.
- **Indices** depend only on constants and on integer or boolean inputs, such as the position a KV cache counts:
  positions, the causal mask over a static cache and the rotary tables at the positions, which change with every
  call. They are index arithmetic and comparisons, few values, which the host computes on every call.

Inputs the device no longer reads, such as the ids, an embedding table nothing else reads and ``inv_freq``, are not
passed to the program. The floats passed are clamped to the range of float18 (see ``FLOAT18_MAX``).
"""

from typing import Any, Optional

import torch
import torch.fx

from ._graphs import SOURCE_DTYPE, eliminate_dead_code, mutates, narrowest

# Operations whose result is not determined by their arguments.
_NONDETERMINISTIC = {
    torch.rand,
    torch.rand_like,
    torch.randn,
    torch.randn_like,
    torch.randint,
    torch.randint_like,
    torch.randperm,
    torch.bernoulli,
    torch.multinomial,
    torch.normal,
    torch.nn.functional.dropout,
}

# Operations that read rows at addresses given by their arguments' values.
_GATHERS = {torch.nn.functional.embedding, torch.embedding}

# The largest float18: the DPU rounds what lies beyond to infinity. Masks built with float32's extremes, as Hugging
# Face builds them from finfo.min, would turn into -inf there, and a row masked whole into NaN, which the next layer's
# attention spreads to every row (0 * NaN). Clamped, a row masked whole attends uniformly, as in float32.
FLOAT18_MAX = (2 - 2**-10) * 2.0**63


def _evaluable(node: torch.fx.Node, values: dict) -> bool:
    if (
        node.op not in ("call_function", "call_method")
        or node.target in _NONDETERMINISTIC
    ):
        return False
    return all(arg in values for arg in node.all_input_nodes)


def _evaluate(node: torch.fx.Node, values: dict, clone: bool = False) -> Any:
    """``node``'s result from ``values``; an in-place update writes a copy of its operand if ``clone``."""
    if clone and mutates(node):
        values = dict(values)
        values[node.args[0]] = values[node.args[0]].clone()
    args = torch.fx.node.map_arg(node.args, lambda arg: values[arg])
    kwargs = torch.fx.node.map_arg(node.kwargs, lambda arg: values[arg])
    if node.op == "call_method":
        return getattr(args[0], node.target)(*args[1:], **kwargs)
    return node.target(*args, **kwargs)


def _is_state(node: torch.fx.Node, value: Any) -> bool:
    """Whether the placeholder ``node`` is a parameter or buffer of the model, which stays the same across calls until
    the model changes it."""
    if isinstance(value, torch.nn.Parameter):
        return True
    source = getattr(node.meta.get("grapharg"), "source", None)
    name = getattr(source, "name", "")
    name = name() if callable(name) else name
    return "._parameters[" in name or "._buffers[" in name


def _key(arg: Any) -> Any:
    if isinstance(arg, torch.Tensor):
        return (arg.untyped_storage().data_ptr(), arg._version, arg.shape, arg.dtype)
    return arg


def _input(value: torch.Tensor) -> torch.Tensor:
    """``value`` as a program input of its own: contiguous, not sharing memory with the model's tensors, and with its
    floats clamped to the range of float18, in which the DPU computes."""
    value = value.detach()
    if value.is_floating_point():
        return value.clamp(-FLOAT18_MAX, FLOAT18_MAX).contiguous()
    return value.clone().contiguous()


class HostEvaluation:
    """What the host computes for a rewritten graph: the inputs it drops and the tensors it appends after the others."""

    def __init__(
        self,
        inputs: list[tuple[int, torch.fx.Node]],
        state: set[int],
        constant: list[torch.fx.Node],
        per_call: list[torch.fx.Node],
        lifted: list[torch.fx.Node],
        names: list[str],
        dropped: list[int],
    ) -> None:
        # The program's inputs the host reads, by position, as placeholders of the host's graph.
        self._inputs = inputs
        # Positions of the parameters and buffers among them.
        self._state = state
        # The host's nodes in order: those computed once, and those computed on every call.
        self._constant = constant
        self._per_call = per_call
        # The nodes whose tensors the program takes, appended in this order, and the names of those inputs.
        self._lifted = lifted
        self.inputs = names
        # The names of those that stay the same across calls.
        self.constant_inputs = [
            name for node, name in zip(lifted, names) if node in set(constant)
        ]
        # Positions of the program's inputs the device does not read.
        self._dropped = set(dropped)
        self._constants: tuple[Any, dict] | None = None

    @staticmethod
    def rewrite(
        gm: torch.fx.GraphModule, example_inputs: tuple[Any, ...] | None = None
    ) -> tuple[torch.fx.GraphModule, Optional["HostEvaluation"]]:
        """A copy of ``gm`` in which each constant and each gather that a node computed on the device reads is an input
        of its own, without the inputs only those read, and what the host computes; ``gm`` itself and None if there is
        nothing to compute on the host. Without ``example_inputs``, only what depends on no input at all is computed
        on the host. A tensor only the graph returns stays computed, as the module writes its outputs. Dynamo still
        inspects ``gm`` after its backend returns, so it is left as it is."""
        graph = torch.fx.Graph()
        graph.output(graph.graph_copy(gm.graph, {}))
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        values: dict = {}
        constant: set = set()
        # Values computed only from integer or boolean inputs and constants (see the module docstring).
        indices: set = set()
        if example_inputs is not None:
            for node, value in zip(placeholders, example_inputs):
                values[node] = value
                if _is_state(node, value):
                    constant.add(node)
                elif isinstance(value, torch.Tensor) and (
                    value.dtype == torch.bool or not value.is_floating_point()
                ):
                    indices.add(node)
        host: list[torch.fx.Node] = []
        # The narrowest float type each constant is computed from.
        sources: dict = {
            node: value.dtype
            for node, value in values.items()
            if node in constant and isinstance(value, torch.Tensor)
        }
        with torch.no_grad():
            for node in graph.nodes:
                if not _evaluable(node, values):
                    continue
                is_constant = all(arg in constant for arg in node.all_input_nodes)
                # A gather's rows are data, which the device computes from.
                is_index = (
                    not is_constant
                    and node.target not in _GATHERS
                    and all(
                        arg in constant or arg in indices
                        for arg in node.all_input_nodes
                    )
                )
                if not is_constant and not is_index and node.target not in _GATHERS:
                    continue
                # Only index inputs are updated in place on the host, such as the length a KV cache counts, on every
                # call, before the device reads them; the example inputs stay as they are.
                if mutates(node) and not (is_index and node.args[0] in indices):
                    continue
                try:
                    values[node] = _evaluate(node, values, clone=True)
                except (RuntimeError, TypeError, ValueError, NotImplementedError):
                    # Left to the parser, which reports what it cannot handle.
                    continue
                if is_constant:
                    constant.add(node)
                    sources[node] = narrowest(
                        sources.get(arg) for arg in node.all_input_nodes
                    )
                elif is_index:
                    indices.add(node)
                host.append(node)

        # The host's own graph, as the rewritten one drops the nodes it computes.
        host_graph = torch.fx.Graph()
        copies: dict = {}
        inputs = []
        for position, node in enumerate(placeholders):
            if any(user in host for user in node.users):
                copies[node] = host_graph.placeholder(node.name)
                inputs.append((position, copies[node]))
        for node in host:
            copies[node] = host_graph.node_copy(node, lambda arg: copies[arg])

        hoisted = set(host)
        last = placeholders[-1] if placeholders else None
        lifted: list[torch.fx.Node] = []
        names: list[str] = []
        for node in host:
            value = values[node]
            live = [
                user
                for user in node.users
                if user not in hoisted and user.op != "output"
            ]
            # An empty tensor carries no data to pass, and the parser drops it where it is read.
            if not isinstance(value, torch.Tensor) or not value.numel() or not live:
                continue
            if last is None:
                with graph.inserting_before(next(iter(graph.nodes))):
                    placeholder = graph.placeholder(f"_docc_host{len(lifted)}")
            else:
                with graph.inserting_after(last):
                    placeholder = graph.placeholder(f"_docc_host{len(lifted)}")
            last = placeholder
            placeholder.meta = dict(node.meta)
            placeholder.meta["example_value"] = _input(value)
            if node in constant and sources.get(node) is not None:
                placeholder.meta[SOURCE_DTYPE] = sources[node]
            for user in live:
                user.replace_input_with(node, placeholder)
            lifted.append(copies[node])
            names.append(placeholder.name)
        if not lifted:
            return gm, None
        eliminate_dead_code(graph)
        # The updates the host applies leave the device's graph, unless the device reads what they update, which it
        # would read updated already.
        for node in reversed(host):
            if (
                mutates(node)
                and not node.users
                and all(user is node for user in node.args[0].users)
            ):
                graph.erase_node(node)
        eliminate_dead_code(graph)
        dropped = []
        for position, node in enumerate(placeholders):
            if not node.users:
                dropped.append(position)
                graph.erase_node(node)
        graph.lint()
        state = {
            position for position, node in enumerate(placeholders) if node in constant
        }
        return torch.fx.GraphModule(gm, graph), HostEvaluation(
            inputs,
            state,
            [copies[node] for node in host if node in constant],
            [copies[node] for node in host if node not in constant],
            lifted,
            names,
            dropped,
        )

    def arguments(self, args: tuple[Any, ...], update: bool = True) -> tuple[Any, ...]:
        """``args`` without the inputs the device does not read, and with the tensors the host computes appended:
        constants computed again only if a parameter or buffer they read changed, gathers and indices on every call.
        The in-place updates of index inputs, such as a KV cache's length, are applied to ``args`` as the model
        applies them, once per call, unless not ``update``, as for the example inputs, which are a call's own.
        """
        values = {node: args[position] for position, node in self._inputs}
        key = tuple(
            _key(args[position])
            for position, _ in self._inputs
            if position in self._state
        )
        with torch.no_grad():
            if self._constants is None or self._constants[0] != key:
                computed = dict(values)
                for node in self._constant:
                    computed[node] = _evaluate(node, computed)
                    if node in self._lifted:
                        computed[node] = _input(computed[node])
                self._constants = (
                    key,
                    {node: computed[node] for node in self._constant},
                )
            values.update(self._constants[1])
            for node in self._per_call:
                values[node] = _evaluate(node, values, clone=not update)
        kept = (arg for i, arg in enumerate(args) if i not in self._dropped)
        lifted = (
            values[node] if node in self._constants[1] else _input(values[node])
            for node in self._lifted
        )
        return (*kept, *lifted)
