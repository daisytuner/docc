"""What a torch program computes from shapes, parameters and buffers alone, and its embedding lookups, are computed
on the host and become inputs of the program (see docc.axelera.host_evaluation), as Hugging Face's models build their
causal masks, positions and rotary tables and look up their token embeddings."""

import torch
from docc.axelera.host_evaluation import HostEvaluation
from torch import nn

from models.torch_testing import assert_close

# Budgets in float18 roundings of the largest result: the copy rounds the embeddings once; softmax as in
# test_layers.py.
EMBEDDING = 1
SOFTMAX = 5


class CausalSoftmax(nn.Module):
    """Softmax of scores under a causal mask built from their shape, with comparisons and a selection, as Hugging
    Face's masking builds it, which calls some comparisons as methods (``__eq__``)."""

    def forward(self, scores):
        length = scores.shape[-1]
        rows = torch.arange(length).unsqueeze(1)
        columns = torch.arange(length).unsqueeze(0)
        allowed = (columns <= rows) & columns.__ne__(length)
        mask = torch.where(allowed, torch.tensor(0.0), torch.tensor(-1e9))
        return torch.softmax(scores + mask, dim=-1)


def _capture(model, *inputs):
    """The graph dynamo captures of ``model`` on ``inputs``, its inputs, which are those and the model's parameters
    and buffers, and the graph rewritten for the host's evaluation, as docc's backend rewrites it: dynamo keeps where
    its inputs come from only until the backend returns."""
    graphs = []

    def backend(gm, example_inputs):
        example = tuple(example_inputs)
        graphs.append((gm, example, *HostEvaluation.rewrite(gm, example)))
        return gm.forward

    torch._dynamo.reset()
    torch.compile(model, backend=backend, dynamic=False)(*inputs)
    return graphs[0]


def _captured(model, *inputs):
    return _capture(model, *inputs)[0]


def test_folds_what_depends_on_no_input():
    scores = torch.randn(8, 8)
    gm = _captured(CausalSoftmax(), scores)

    folded, host = HostEvaluation.rewrite(gm, (scores,))

    assert host.inputs == host.constant_inputs == ["_docc_host0"]
    targets = {node.target for node in folded.graph.nodes}
    assert torch.arange not in targets and torch.where not in targets
    torch.testing.assert_close(
        folded(*host.arguments((scores,)))[0], CausalSoftmax()(scores)
    )
    # Dynamo still inspects the graph it handed over.
    assert torch.where in {node.target for node in gm.graph.nodes}


def test_keeps_what_depends_on_inputs_or_chance():
    class Noisy(nn.Module):
        def forward(self, x):
            return x * torch.arange(x.shape[0]) + torch.rand(x.shape)

    x = torch.randn(4)
    folded, host = HostEvaluation.rewrite(_captured(Noisy(), x), (x,))

    assert len(host.inputs) == 1
    assert torch.rand in {node.target for node in folded.graph.nodes}


def test_leaves_graphs_without_constants():
    gm = _captured(nn.ReLU(), torch.randn(4))

    assert HostEvaluation.rewrite(gm, (torch.randn(4),)) == (gm, None)


class Rotary(nn.Module):
    """cos and sin of the tokens' positions times a buffer of frequencies, as Hugging Face's rotary embedding."""

    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / 10000 ** (torch.arange(0, 8, 2) / 8.0))

    def forward(self, x):
        positions = torch.arange(x.shape[0]).float()[:, None]
        angles = torch.cat((positions * self.inv_freq,) * 2, dim=-1)
        return x * angles.cos() + x * angles.sin()


def test_computes_constants_from_buffers_once_until_they_change():
    model, x = Rotary(), torch.randn(16, 8)
    _, example, rewritten, host = _capture(model, x)
    position = next(i for i, arg in enumerate(example) if arg is model.inv_freq)

    def arguments():
        return host.arguments(
            tuple(
                model.inv_freq if i == position else arg
                for i, arg in enumerate(example)
            )
        )

    # cos and sin are inputs the module keeps; inv_freq, read by nothing else, is not passed.
    assert host.inputs == host.constant_inputs
    assert len(host.inputs) == 2
    args = arguments()
    assert len(args) == 3
    torch.testing.assert_close(rewritten(*args)[0], model(x))
    assert all(a is b for a, b in zip(arguments()[1:], args[1:]))

    model.inv_freq.mul_(2.0)
    changed = arguments()
    assert changed[1] is not args[1]
    torch.testing.assert_close(rewritten(*changed)[0], model(x))


class Embedded(nn.Module):
    """Token embeddings, scaled."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(1000, 64)

    def forward(self, ids):
        return self.embed(ids) * 2.0


def test_looks_up_embeddings_on_every_call():
    model, ids = Embedded().eval(), torch.randint(0, 1000, (64,))
    with torch.no_grad():
        _, example, rewritten, host = _capture(model, ids)

        # The program takes the rows, not the ids and the table.
        assert host.constant_inputs == []
        assert [
            n.name for n in rewritten.graph.nodes if n.op == "placeholder"
        ] == host.inputs
        for seed in range(2):
            other = torch.randint(
                0, 1000, (64,), generator=torch.Generator().manual_seed(seed)
            )
            args = tuple(other if arg is ids else arg for arg in example)
            torch.testing.assert_close(
                rewritten(*host.arguments(args))[0], model(other)
            )


class CountedPositions(nn.Module):
    """Rotary-like scaling at a position a cache counts, then advanced in place, as a static KV cache does."""

    def forward(self, x, length):
        positions = torch.arange(x.shape[0]) + length
        length.add_(x.shape[0])
        return x * positions.float().unsqueeze(1)


def test_computes_indices_on_every_call_and_advances_them_once():
    x, length = torch.randn(2, 64), torch.tensor(5)
    with torch.no_grad():
        _, example, rewritten, host = _capture(CountedPositions(), x, length.clone())
        # The positions are computed on the host; the device gets them, not the length.
        assert len(host.inputs) == 1 and host.constant_inputs == []
        # Preparing the example inputs, as the program does when it is created, leaves them as they are.
        before = example[1].clone()
        host.arguments(example, update=False)
        assert torch.equal(example[1], before)
        # A call advances the length once, after the positions are read.
        expected = CountedPositions()(x, length.clone())
        actual = rewritten(*host.arguments((x, length)))[0]
        torch.testing.assert_close(actual, expected)
        assert length.item() == 7


def test_embedding_runs_on_axelera():
    assert_close(Embedded().eval(), (torch.randint(0, 1000, (64,)),), EMBEDDING)


class PaddedSoftmax(nn.Module):
    """Softmax under a causal mask that also hides the first rows whole, as padding does, built with float32's
    smallest value, as Hugging Face's eager attention builds it."""

    def forward(self, scores):
        length = scores.shape[-1]
        rows = torch.arange(length).unsqueeze(1)
        columns = torch.arange(length).unsqueeze(0)
        allowed = (columns <= rows) & (rows >= 4)
        mask = torch.where(allowed, 0.0, torch.finfo(torch.float32).min)
        return torch.softmax(scores + mask, dim=-1)


def test_rows_masked_whole_stay_finite_on_axelera():
    """float18 rounds float32's smallest value to -inf, which would make the rows masked whole NaN; clamped, they
    attend uniformly, as in float32."""
    assert_close(PaddedSoftmax(), (torch.randn(64, 64),), SOFTMAX)


def test_causal_softmax_runs_on_axelera():
    """The mask is an argument the module keeps in DDR, which the datapaths add to the scores."""
    assert_close(CausalSoftmax(), (torch.randn(64, 64),), SOFTMAX)
