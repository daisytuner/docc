"""Qwen2.5-0.5B's decoder layer on Axelera, built up inductively.

Each case is a piece of the layer, from single ops to blocks, the layer and a stack of layers, compiled for Axelera on
the activations it sees in the model (see qwen2.build). Two tests check each case:

- test_case: the case compiles into one AxScript module that the scheduler planned, runs on the card within its budget of
  float18 roundings of the largest result, and moves exactly the traffic it records (see traffic_testing.py), so that
  every change shows, better or worse;
- test_schedule_quality: the module moves at most PLAN_BUDGET times the plan and DDR_BUDGET and L1_BUDGET times
  the I/O lower bounds (see models/measure.py), except for the case's gaps, each with its reason. A gap that closes
  fails the test as much as a new one, so that the list stays the to-do list.

The budgets follow from those of the ops and layers (tests/ops, models/test_layers.py): a composition's is the sum of
its components'.

The decode_ cases decode the token after a prompt of QWEN_CACHE tokens (255): one token's row through the layer,
whose attention reads the prompt's keys and values from a KV cache (see qwen2.build_decode).

The single ops run by default. QWEN_SLOW=1 adds the blocks, the layers and lm_head, which compile for minutes, and
QWEN_LAYERS=2 the stack of two layers. The records and gaps are for Metis with QWEN_TOKENS=64, QWEN_CORES=2 and
QWEN_CACHE=255; with other settings, the cases check only their accuracy and plan. QWEN_WEIGHTS=random ignores Qwen's
own weights in the Hugging Face cache.
"""

import functools
import os
from dataclasses import dataclass, field

import pytest
import torch
from axelera_testing import FLOAT18_EPS, MATMUL_ROUNDINGS, not_yet
from docc.axelera import arch
from traffic_testing import Traffic, assert_traffic

from models import qwen2
from models.measure import measure
from models.torch_testing import compiled

TOKENS = int(os.environ.get("QWEN_TOKENS", "64"))
CORES = int(os.environ.get("QWEN_CORES", "2"))
LAYERS = int(os.environ.get("QWEN_LAYERS", "1"))
SLOW = os.environ.get("QWEN_SLOW") == "1"
CACHE = int(os.environ.get("QWEN_CACHE", "255"))

# The setup the cases' traffic and gaps are recorded for.
RECORDED = (arch(), TOKENS, CORES, CACHE) == ("metis", 64, 2, 255)

# How close the module's traffic must come to the I/O lower bound, and to the plan.
DDR_BUDGET = 1.10
L1_BUDGET = 1.25
PLAN_BUDGET = 1.05

# Budgets in float18 roundings of the largest result. A norm, softmax and the rotation as in test_layers.py; SwiGLU
# as sigmoid there and the rounding of its two products; a projection as a matmul on the MVM, and its bias as one
# more rounding.
NORM = 4
SOFTMAX = 5
ROPE = 3
SWIGLU = 3 + 2
RESIDUAL = 1
LINEAR = MATMUL_ROUNDINGS
BIAS = 1
SDPA = 2 * LINEAR + SOFTMAX
ATTENTION = NORM + LINEAR + BIAS + ROPE + SDPA + LINEAR + RESIDUAL
MLP = NORM + 2 * LINEAR + SWIGLU + RESIDUAL
LAYER = ATTENTION + MLP
# With Qwen's own weights, attention's logits reach about 800 in the first layer, where float18 resolves only 0.5:
# rounding the logits alone errs by 3.6% of the attention's output.
LOGITS = 0.036 / FLOAT18_EPS


@dataclass
class Case:
    name: str
    level: int  # 1 ops, 2 blocks, 3 layer, 4 layers
    build: callable  # qwen2.Model -> (module, inputs)
    budget: float  # float18 roundings of the largest result
    # Computes attention's logits, which take LOGITS more with Qwen's own weights.
    attends: bool = False
    gaps: dict = field(default_factory=dict)  # quality check -> why the case misses it
    slow: bool = False  # compiles for minutes, so it runs only with QWEN_SLOW=1
    # The module's exact traffic, the plan and the I/O lower bounds; see traffic_testing.py.
    traffic: Traffic = None
    fails: str = None  # why test_case fails yet (strict xfail)
    decode: bool = False  # runs on the decoding model, see qwen2.build_decode

    def allowed(self, real_weights):
        return self.budget + (LOGITS if self.attends and real_weights else 0)


def _norm(get, source):
    def build(model):
        module = qwen2.Norm().eval()
        module.norm.load_state_dict(get(model).state_dict())
        return module, (model.activations[source],)

    return build


def _projection(get, n_in, n_out, bias, source):
    def build(model):
        module = qwen2.Projection(n_in, n_out, bias).eval()
        module.proj.load_state_dict(get(model).state_dict())
        return module, (model.activations[source],)

    return build


def _attention(model):
    return model.layer.attention


def _mlp(model):
    return model.layer.mlp


_ROWS_SPLIT = (
    "the cores split the tokens' rows, so each core loads all of the weight's int8 slices into its IMC; split by "
    "columns, each core would load its share once"
)
_PRODUCTS_THROUGH_L2 = (
    "Ozaki's three int8 products over a core's columns do not fit L1 together with their combination, so they pass "
    "between the matmul programs and the combination through L2, which the plan keeps in L1"
)
_BOTH_SLICED = (
    "both operands of attention's matmuls are activations, which Ozaki slices on the device: even the plan "
    "moves well beyond the bound"
)
_ACTIVATIONS_TWICE = (
    "the two cores split the weight's columns and each reads all of the float activations to slice them; slicing "
    "them once and sharing their int8 slices through L2 would duplicate half the bytes, which the plan does not "
    "consider"
)
_L2_BEYOND_PLAN = (
    "the module hands values between its steps through L2, which the plan keeps in L1"
)
_ROPE_STEPS = "the lane relayout transposes q, cos and sin through L2, and the rotation runs as split steps handing values through L2"
_SWIZZLE = (
    "rotate_half moves lanes: for a single token on the RISC-V, which reads the token's lanes back from memory, and the "
    "rotation's steps hand values on through L2"
)
_LOGITS = (
    "Ozaki's three int8 products of the logits each go to DDR and come back to be summed and scaled, and one slice of "
    "the weights is loaded for two of them; with 64 tokens, the logits are more than a quarter of the int8 weights"
)
_TWO_PASSES = (
    "with a single token, the sum of squares and the scaling run as steps of their own, which read the token twice "
    "and hand the sum on through L2"
)
_GENERIC_SDPA = (
    "backlog: the scheduler's realize hands attention's steps their values through L2, 3.5x the bytes the target's own "
    "staging moved"
)
_GENERIC_DOWN_PROJ = (
    "backlog: the scheduler's realize reads 1.4x the int8 weight bytes from DDR that the target's own staging did, 1.5x its "
    "bytes in all"
)
_ALL = ("follows_plan", "ddr_bound", "l1_bound")


def _gaps(reason, checks=_ALL):
    return {check: reason for check in checks}


CASES = [
    Case(
        "input_layernorm",
        1,
        _norm(lambda m: _attention(m).input_layernorm, "x"),
        NORM,
        traffic=Traffic(
            bound_ddr=462336, bound_l1=462336, planned=465920, ddr=465920, l1=465920
        ),
    ),
    Case(
        "q_proj",
        1,
        _projection(lambda m: _attention(m).q_proj, 896, 896, True, "h"),
        LINEAR + BIAS,
        gaps=_gaps(_ROWS_SPLIT, ("ddr_bound", "l1_bound")),
        traffic=Traffic(
            bound_ddr=2071552,
            bound_l1=2071552,
            planned=3684352,
            ddr=3684352,
            l1=3684352,
        ),
    ),
    Case(
        "k_proj",
        1,
        _projection(lambda m: _attention(m).k_proj, 896, 128, True, "h"),
        LINEAR + BIAS,
        gaps=_gaps(_ACTIVATIONS_TWICE, ("ddr_bound", "l1_bound")),
        traffic=Traffic(
            bound_ddr=492544, bound_l1=492544, planned=722944, ddr=722944, l1=722944
        ),
    ),
    Case(
        "v_proj",
        1,
        _projection(lambda m: _attention(m).v_proj, 896, 128, True, "h"),
        LINEAR + BIAS,
        gaps=_gaps(_ACTIVATIONS_TWICE, ("ddr_bound", "l1_bound")),
        traffic=Traffic(
            bound_ddr=492544, bound_l1=492544, planned=722944, ddr=722944, l1=722944
        ),
    ),
    Case(
        "rope_q",
        1,
        lambda m: (
            qwen2.Rotary(qwen2.HEADS).eval(),
            (m.activations["q"], m.cos, m.sin),
        ),
        ROPE,
        gaps=_gaps(_ROPE_STEPS, ("follows_plan", "l1_bound")),
        traffic=Traffic(
            bound_ddr=491520, bound_l1=491520, planned=1392640, ddr=491520, l1=2195456
        ),
    ),
    Case(
        "rope_k",
        1,
        lambda m: (
            qwen2.Rotary(qwen2.KV_HEADS).eval(),
            (m.activations["k"], m.cos, m.sin),
        ),
        ROPE,
        gaps=_gaps(_ROPE_STEPS, ("follows_plan", "l1_bound")),
        traffic=Traffic(
            bound_ddr=98304, bound_l1=98304, planned=311296, ddr=98304, l1=425984
        ),
    ),
    Case(
        "sdpa",
        1,
        lambda m: (
            qwen2.Sdpa().eval(),
            (
                m.activations["q_heads"],
                m.activations["k_heads"],
                m.activations["v_heads"],
                m.mask,
            ),
        ),
        SDPA,
        attends=True,
        gaps={
            "follows_plan": _GENERIC_SDPA,
            "l1_bound": _BOTH_SLICED,
        },
        traffic=Traffic(
            bound_ddr=540672, bound_l1=540672, planned=2013184, ddr=557056, l1=3833856
        ),
    ),
    Case(
        "o_proj",
        1,
        _projection(lambda m: _attention(m).o_proj, 896, 896, False, "attended"),
        LINEAR,
        gaps=_gaps(_ROWS_SPLIT, ("ddr_bound", "l1_bound")),
        traffic=Traffic(
            bound_ddr=2067968,
            bound_l1=2067968,
            planned=3677184,
            ddr=3677184,
            l1=3677184,
        ),
    ),
    Case(
        "post_attention_layernorm",
        1,
        _norm(lambda m: _mlp(m).post_attention_layernorm, "x2"),
        NORM,
        traffic=Traffic(
            bound_ddr=462336, bound_l1=462336, planned=465920, ddr=465920, l1=465920
        ),
    ),
    Case(
        "gate_proj",
        1,
        _projection(lambda m: _mlp(m).mlp.gate_proj, 896, 4864, False, "h2"),
        LINEAR,
        gaps=_gaps(_PRODUCTS_THROUGH_L2, ("follows_plan", "l1_bound")),
        traffic=Traffic(
            bound_ddr=10210304,
            bound_l1=10210304,
            planned=10439680,
            ddr=10210304,
            l1=15322112,
        ),
    ),
    Case(
        "up_proj",
        1,
        _projection(lambda m: _mlp(m).mlp.up_proj, 896, 4864, False, "h2"),
        LINEAR,
        gaps=_gaps(_PRODUCTS_THROUGH_L2, ("follows_plan", "l1_bound")),
        traffic=Traffic(
            bound_ddr=10210304,
            bound_l1=10210304,
            planned=10439680,
            ddr=10210304,
            l1=15322112,
        ),
    ),
    Case(
        "swiglu",
        1,
        lambda m: (qwen2.SwiGlu().eval(), (m.activations["gate"], m.activations["up"])),
        SWIGLU,
        traffic=Traffic(
            bound_ddr=3735552,
            bound_l1=3735552,
            planned=3735552,
            ddr=3735552,
            l1=3735552,
        ),
    ),
    Case(
        "down_proj",
        1,
        _projection(lambda m: _mlp(m).mlp.down_proj, 4864, 896, False, "activated"),
        LINEAR,
        gaps=_gaps(_GENERIC_DOWN_PROJ, ("ddr_bound", "l1_bound")),
        traffic=Traffic(
            bound_ddr=10194432,
            bound_l1=10194432,
            planned=18455552,
            ddr=14556160,
            l1=18455552,
        ),
    ),
    Case(
        "attention_block",
        2,
        lambda m: (_attention(m), (m.x, m.cos, m.sin, m.mask)),
        ATTENTION,
        attends=True,
        gaps={
            "follows_plan": _L2_BEYOND_PLAN,
            "ddr_bound": _ROWS_SPLIT,
            "l1_bound": _BOTH_SLICED,
        },
        slow=True,
        traffic=Traffic(
            bound_ddr=7856128,
            bound_l1=7856128,
            planned=8947712,
            ddr=11763712,
            l1=31098880,
        ),
    ),
    Case(
        "mlp_block",
        2,
        lambda m: (_mlp(m), (m.activations["x2"],)),
        MLP,
        gaps=_gaps(_ROWS_SPLIT),
        slow=True,
        traffic=Traffic(
            bound_ddr=52760064,
            bound_l1=52760064,
            planned=64710656,
            ddr=79226880,
            l1=102606848,
        ),
    ),
    Case(
        "layer",
        3,
        lambda m: (m.layer, (m.x, m.cos, m.sin, m.mask)),
        LAYER,
        attends=True,
        gaps={
            "follows_plan": _L2_BEYOND_PLAN,
            "ddr_bound": _ROWS_SPLIT,
            "l1_bound": _BOTH_SLICED,
        },
        slow=True,
        traffic=Traffic(
            bound_ddr=60157440,
            bound_l1=60157440,
            planned=73428992,
            ddr=90302464,
            l1=133476352,
        ),
    ),
    Case(
        "two_layers",
        4,
        lambda m: (m.layers, (m.x, m.cos, m.sin, m.mask)),
        2 * LAYER,
        attends=True,
        gaps=_gaps(_L2_BEYOND_PLAN, ("follows_plan", "l1_bound")),
        slow=True,
        traffic=Traffic(
            bound_ddr=119806976,
            bound_l1=119806976,
            planned=128195072,
            ddr=90900992,
            l1=184982016,
        ),
    ),
    Case(
        "lm_head",
        1,
        lambda m: (qwen2.lm_head(), (m.activations["final"],)),
        LINEAR,
        gaps={
            "follows_plan": _L2_BEYOND_PLAN,
            "ddr_bound": _LOGITS,
            "l1_bound": _LOGITS,
        },
        slow=True,
        traffic=Traffic(
            bound_ddr=583663616,
            bound_l1=583663616,
            planned=682018304,
            ddr=682118144,
            l1=955714560,
        ),
    ),
]


def _decode(name, **kwargs):
    """The prefill case ``name`` on the decoding model."""
    case = next(c for c in CASES if c.name == name)
    return Case(
        f"decode_{name}",
        case.level,
        case.build,
        case.budget,
        attends=case.attends,
        slow=case.slow,
        decode=True,
        **kwargs,
    )


def _decode_inputs(m):
    return (m.x, m.cos, m.sin, m.activations["k_cache"], m.activations["v_cache"])


CASES += [
    _decode(
        "input_layernorm",
        gaps=_gaps(_TWO_PASSES, ("ddr_bound", "l1_bound")),
        traffic=Traffic(
            bound_ddr=10752, bound_l1=10752, planned=21504, ddr=14592, l1=21760
        ),
    ),
    _decode(
        "q_proj",
        traffic=Traffic(
            bound_ddr=1619968,
            bound_l1=1619968,
            planned=1627136,
            ddr=1623808,
            l1=1629184,
        ),
    ),
    _decode(
        "k_proj",
        traffic=Traffic(
            bound_ddr=234496, bound_l1=234496, planned=241664, ddr=238336, l1=243712
        ),
    ),
    _decode(
        "rope_q",
        gaps=_gaps(_SWIZZLE),
        traffic=Traffic(
            bound_ddr=7680, bound_l1=7680, planned=15360, ddr=11776, l1=29696
        ),
    ),
    _decode(
        "rope_k",
        gaps=_gaps(_SWIZZLE),
        traffic=Traffic(bound_ddr=1536, bound_l1=1536, planned=3072, ddr=2560, l1=5120),
    ),
    _decode(
        "sdpa",
        gaps={"follows_plan": _GENERIC_SDPA, "l1_bound": _BOTH_SLICED},
        traffic=Traffic(
            bound_ddr=270336, bound_l1=270336, planned=555176, ddr=270336, l1=608256
        ),
    ),
    _decode(
        "o_proj",
        traffic=Traffic(
            bound_ddr=1616384,
            bound_l1=1616384,
            planned=1623552,
            ddr=1620224,
            l1=1625600,
        ),
    ),
    _decode(
        "gate_proj",
        traffic=Traffic(
            bound_ddr=8758784,
            bound_l1=8758784,
            planned=8765952,
            ddr=8762624,
            l1=8768000,
        ),
    ),
    _decode(
        "down_proj",
        traffic=Traffic(
            bound_ddr=8742912,
            bound_l1=8742912,
            planned=8781824,
            ddr=8762624,
            l1=8856320,
        ),
    ),
    _decode(
        "mlp_block",
        traffic=Traffic(
            bound_ddr=52308480,
            bound_l1=52308480,
            planned=52555776,
            ddr=39284736,
            l1=40003584,
        ),
    ),
    Case(
        "decode_attention_block",
        2,
        lambda m: (qwen2.DecodeAttention(_attention(m)), _decode_inputs(m)),
        ATTENTION,
        attends=True,
        slow=True,
        decode=True,
        traffic=Traffic(
            bound_ddr=7617024,
            bound_l1=7617024,
            planned=7993056,
            ddr=6061824,
            l1=8266880,
        ),
    ),
    Case(
        "decode_layer",
        3,
        lambda m: (qwen2.DecodeLayer(m.layer), _decode_inputs(m)),
        LAYER,
        attends=True,
        slow=True,
        decode=True,
        traffic=Traffic(
            bound_ddr=59918336,
            bound_l1=59918336,
            planned=60541664,
            ddr=45332224,
            l1=48270464,
        ),
    ),
]


@functools.cache
def _model():
    return qwen2.build(TOKENS, layers=max(LAYERS, 1))


@functools.cache
def _decode_model():
    return qwen2.build_decode(CACHE)


@functools.cache
def _measured(name):
    case = next(c for c in CASES if c.name == name)
    module, inputs = case.build(_decode_model() if case.decode else _model())
    return measure(name, module, inputs, CORES)


def _cases(check):
    params = []
    for case in CASES:
        marks = []
        if case.slow and not SLOW:
            marks.append(
                pytest.mark.skip(reason="compiles for minutes; set QWEN_SLOW=1 to run")
            )
        if case.level == 4 and LAYERS < 2:
            marks.append(
                pytest.mark.skip(
                    reason="set QWEN_LAYERS=2 to compile a stack of layers"
                )
            )
        if check == "case" and case.fails:
            marks.append(pytest.mark.xfail(reason=case.fails, strict=True))
        params.append(pytest.param(case, id=case.name, marks=marks))
    return pytest.mark.parametrize("case", params)


def _misses(m):
    """The quality checks the measurement ``m`` misses, each with what it measured."""
    misses = {}
    if m.plan_ratio is None or m.plan_ratio > PLAN_BUDGET:
        planned = f"{m.plan_ratio:.2f}x" if m.plan_ratio else "without"
        misses["follows_plan"] = f"moves {planned} the plan, allowed {PLAN_BUDGET}x"
    if m.ddr_ratio > DDR_BUDGET:
        misses["ddr_bound"] = (
            f"moves {m.ddr_ratio:.2f}x the DDR bound, allowed {DDR_BUDGET}x"
        )
    if m.l1_ratio > L1_BUDGET:
        misses["l1_bound"] = (
            f"moves {m.l1_ratio:.2f}x the L1 bound, allowed {L1_BUDGET}x"
        )
    return misses


@_cases("case")
def test_case(case):
    m = _measured(case.name)
    assert (
        m.modules == 1
    ), f"{m.modules} modules: torch.compile broke the graph, or docc fell back"
    error = m.error / FLOAT18_EPS
    allowed = case.allowed(qwen2.checkpoint() is not None)
    assert (
        error <= allowed
    ), f"errs by {error:.2f} roundings of the largest result, allowed {allowed:.0f}"
    assert m.planned_bytes > 0, f"the scheduler planned nothing: {m.planned}"
    if m.bound_ddr is None:
        pytest.skip("the scheduler recorded no bounds: the program has no SCoP")
    if RECORDED:
        assert_traffic(m.traffic, case.traffic)


@_cases("quality")
def test_schedule_quality(case):
    m = _measured(case.name)
    if m.modules != 1:
        pytest.skip("compiles into more than one module, which test_case reports")
    if m.bound_ddr is None:
        pytest.skip("the scheduler recorded no bounds: the program has no SCoP")
    if not RECORDED:
        pytest.skip(
            "the gaps are recorded for Metis with 64 tokens, 2 cores and a cache of 255"
        )
    misses = _misses(m)
    new = [f"{check}: {misses[check]}" for check in misses if check not in case.gaps]
    closed = [
        f"{check} passes now; remove its gap ({case.gaps[check]})"
        for check in case.gaps
        if check not in misses
    ]
    assert not new and not closed, "\n".join(new + closed)


def test_reference_matches_transformers():
    """The decomposition the suite compiles computes what Hugging Face's Qwen2 computes."""
    transformers = pytest.importorskip("transformers")
    model = _model()
    config = transformers.Qwen2Config(
        hidden_size=qwen2.HIDDEN,
        intermediate_size=qwen2.INTERMEDIATE,
        num_attention_heads=qwen2.HEADS,
        num_key_value_heads=qwen2.KV_HEADS,
        num_hidden_layers=1,
        rms_norm_eps=qwen2.EPS,
        rope_theta=qwen2.ROPE_THETA,
        vocab_size=qwen2.VOCAB,
        attn_implementation="eager",
    )
    reference = transformers.Qwen2Model(config).eval()
    ours = model.layer.state_dict()
    renamed = {
        name.replace("attention.", "self_attn.", 1)
        .replace("self_attn.input_layernorm", "input_layernorm")
        .replace("mlp.post_attention_layernorm", "post_attention_layernorm")
        .replace("mlp.mlp.", "mlp."): value
        for name, value in ours.items()
    }
    reference.layers[0].load_state_dict(renamed)
    torch.nn.init.ones_(reference.norm.weight)
    with torch.no_grad():
        expected = reference(inputs_embeds=model.x[None]).last_hidden_state[0]
        actual = reference.norm(model.layer(model.x, model.cos, model.sin, model.mask))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


_TRANSFORMERS = [
    pytest.param("eager", False, id="eager"),
    pytest.param(
        "sdpa",
        False,
        id="sdpa",
        marks=not_yet(
            "PyTorch's decomposition of scaled_dot_product_attention builds the causal mask inside the attention, "
            "with logical_and, after the host evaluation; load with attn_implementation='eager'"
        ),
    ),
    pytest.param(
        "eager",
        True,
        id="kv_cache",
        marks=not_yet(
            "the KV cache a prefill returns compiles into a loop that does not count from zero"
        ),
    ),
]


@pytest.mark.skipif(not SLOW, reason="compiles for a minute; QWEN_SLOW=1 runs it")
@pytest.mark.parametrize(("attention", "cache"), _TRANSFORMERS)
def test_transformers_model_runs_on_axelera(attention, cache):
    """Hugging Face's Qwen2Model with one decoder layer, unmodified, on token ids: the host looks up their embeddings
    and computes the mask and the rotary tables, the AI cores the layer (see docc.axelera.host_evaluation). It
    computes what the model does in float32."""
    pytest.importorskip("transformers")
    model = qwen2.transformers_model(attn_implementation=attention, use_cache=cache)
    ids = torch.randint(
        0, qwen2.VOCAB, (1, TOKENS), generator=torch.Generator().manual_seed(0)
    )
    with torch.no_grad():
        actual = compiled(model, CORES)(input_ids=ids).last_hidden_state.float()
        expected = model.float()(input_ids=ids).last_hidden_state
    error = (
        (actual - expected).abs().max() / expected.abs().max()
    ).item() / FLOAT18_EPS
    allowed = LAYER + (LOGITS if qwen2.checkpoint() else 0)
    assert (
        error <= allowed
    ), f"errs by {error:.2f} roundings of the largest result, allowed {allowed:.0f}"
