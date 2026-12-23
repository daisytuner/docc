"""Qwen2.5-0.5B's decoder layer in PyTorch, as Hugging Face's Qwen2 computes it for a prefill without cache and for
decoding one token against a KV cache, split into the components the inductive suite compiles one by one.

The weights are Qwen2.5-0.5B's own if the model is in the Hugging Face cache, else a seeded random initialization. The
inputs of each component are the activations the float layer computes from real token embeddings, so every component
sees the value ranges it sees in the model.
"""

import glob
import os
from dataclasses import dataclass

import torch

HIDDEN = 896
INTERMEDIATE = 4864
HEADS = 14
KV_HEADS = 2
HEAD_DIM = 64
EPS = 1e-6
ROPE_THETA = 1e6
VOCAB = 151936


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def split_heads(x, heads):
    """(tokens, heads * HEAD_DIM) to (heads, tokens, HEAD_DIM)."""
    return x.view(x.shape[0], heads, HEAD_DIM).transpose(0, 1)


def merge_heads(x):
    """(heads, tokens, HEAD_DIM) to (tokens, heads * HEAD_DIM)."""
    return x.transpose(0, 1).reshape(x.shape[1], x.shape[0] * HEAD_DIM)


def attend(q, k, v, mask=None):
    """Attention of the query heads (HEADS, Tq, 64) to the grouped KV heads (KV_HEADS, T, 64), causal with ``mask``."""
    k = k.repeat_interleave(HEADS // KV_HEADS, dim=0)
    v = v.repeat_interleave(HEADS // KV_HEADS, dim=0)
    scores = (q @ k.transpose(-1, -2)) * HEAD_DIM**-0.5
    if mask is not None:
        scores = scores + mask
    p = torch.softmax(scores, dim=-1)
    return merge_heads(p @ v)


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.RMSNorm(HIDDEN, eps=EPS)

    def forward(self, x):
        return self.norm(x)


class Projection(torch.nn.Module):
    def __init__(self, n_in, n_out, bias):
        super().__init__()
        self.proj = torch.nn.Linear(n_in, n_out, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Rotary(torch.nn.Module):
    """RoPE on the heads of a projection, (T, heads * 64) to (heads, T, 64)."""

    def __init__(self, heads):
        super().__init__()
        self.heads = heads

    def forward(self, x, cos, sin):
        x = split_heads(x, self.heads)
        return x * cos + rotate_half(x) * sin


class Sdpa(torch.nn.Module):
    """Causal attention with grouped KV heads on projected, rotated q (14, T, 64), k and v (2, T, 64)."""

    def forward(self, q, k, v, mask):
        return attend(q, k, v, mask)


class SwiGlu(torch.nn.Module):
    """The MLP's activation: silu(gate) * up."""

    def forward(self, gate, up):
        return torch.nn.functional.silu(gate) * up


class Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = torch.nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class MlpBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = torch.nn.RMSNorm(HIDDEN, eps=EPS)
        self.mlp = Mlp()

    def forward(self, x):
        return x + self.mlp(self.post_attention_layernorm(x))


class AttentionBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = torch.nn.RMSNorm(HIDDEN, eps=EPS)
        self.q_proj = torch.nn.Linear(HIDDEN, HEADS * HEAD_DIM)
        self.k_proj = torch.nn.Linear(HIDDEN, KV_HEADS * HEAD_DIM)
        self.v_proj = torch.nn.Linear(HIDDEN, KV_HEADS * HEAD_DIM)
        self.o_proj = torch.nn.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)

    def forward(self, x, cos, sin, mask):
        h = self.input_layernorm(x)
        q = split_heads(self.q_proj(h), HEADS)
        k = split_heads(self.k_proj(h), KV_HEADS)
        v = split_heads(self.v_proj(h), KV_HEADS)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        return x + self.o_proj(attend(q, k, v, mask))


class Layer(torch.nn.Module):
    """A Qwen2 decoder layer: attention block, then MLP block, each around a residual."""

    def __init__(self):
        super().__init__()
        self.attention = AttentionBlock()
        self.mlp = MlpBlock()

    def forward(self, x, cos, sin, mask):
        return self.mlp(self.attention(x, cos, sin, mask))


class DecodeAttention(torch.nn.Module):
    """``block`` for one new token, which attends to the KV cache of the tokens before it, (KV_HEADS, cached, 64) of
    rotated keys and of values, and to itself."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, cos, sin, k_cache, v_cache):
        b = self.block
        h = b.input_layernorm(x)
        q = split_heads(b.q_proj(h), HEADS)
        k = split_heads(b.k_proj(h), KV_HEADS)
        v = split_heads(b.v_proj(h), KV_HEADS)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k = torch.cat((k_cache, k), dim=1)
        v = torch.cat((v_cache, v), dim=1)
        return x + b.o_proj(attend(q, k, v))


class DecodeLayer(torch.nn.Module):
    """``layer`` for one new token against a KV cache, see :class:`DecodeAttention`."""

    def __init__(self, layer):
        super().__init__()
        self.attention = DecodeAttention(layer.attention)
        self.mlp = layer.mlp

    def forward(self, x, cos, sin, k_cache, v_cache):
        return self.mlp(self.attention(x, cos, sin, k_cache, v_cache))


class Layers(torch.nn.Module):
    def __init__(self, count):
        super().__init__()
        self.layers = torch.nn.ModuleList(Layer() for _ in range(count))

    def forward(self, x, cos, sin, mask):
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return x


def rope(tokens):
    """cos and sin of the rotary angles of positions 0..tokens-1, (tokens, 64) each."""
    inverse = 1.0 / ROPE_THETA ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM
    )
    angles = torch.outer(torch.arange(tokens, dtype=torch.float32), inverse)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def causal_mask(tokens):
    """Additive mask hiding later tokens; finite, so that masked scores stay finite on the DPU."""
    return torch.triu(torch.full((tokens, tokens), -1e9), diagonal=1)


def checkpoint():
    """The cached safetensors of Qwen2.5-0.5B, if any; QWEN_WEIGHTS=random ignores them."""
    if os.environ.get("QWEN_WEIGHTS") == "random":
        return None
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
    )
    found = glob.glob(
        os.path.join(
            hub, "models--Qwen--Qwen2.5-0.5B", "snapshots", "*", "model.safetensors"
        )
    )
    return found[0] if found else None


def layer_weights(path, index):
    """The weights of decoder layer ``index`` in the parameter names of :class:`Layer`."""
    from safetensors import safe_open

    names = {
        "attention.input_layernorm.weight": "input_layernorm.weight",
        "mlp.post_attention_layernorm.weight": "post_attention_layernorm.weight",
    }
    for proj in ("q", "k", "v", "o"):
        names[f"attention.{proj}_proj.weight"] = f"self_attn.{proj}_proj.weight"
        if proj != "o":
            names[f"attention.{proj}_proj.bias"] = f"self_attn.{proj}_proj.bias"
    for proj in ("gate", "up", "down"):
        names[f"mlp.mlp.{proj}_proj.weight"] = f"mlp.{proj}_proj.weight"
    with safe_open(path, "pt") as weights:
        return {
            ours: weights.get_tensor(f"model.layers.{index}.{theirs}").float()
            for ours, theirs in names.items()
        }


def transformers_model(**config):
    """Hugging Face's Qwen2Model with one decoder layer, as ``config`` overrides it: Qwen2.5-0.5B's own, loaded as its
    checkpoint is (bfloat16), if the model is in the Hugging Face cache, else seeded random weights in float32.
    """
    import transformers

    path = checkpoint()
    if path:
        return transformers.AutoModel.from_pretrained(
            os.path.dirname(path), num_hidden_layers=1, **config
        ).eval()
    torch.manual_seed(0)
    return transformers.Qwen2Model(
        transformers.Qwen2Config(
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            num_attention_heads=HEADS,
            num_key_value_heads=KV_HEADS,
            num_hidden_layers=1,
            rms_norm_eps=EPS,
            rope_theta=ROPE_THETA,
            vocab_size=VOCAB,
            **config,
        )
    ).eval()


def lm_head(seed=0):
    """lm_head, (tokens, HIDDEN) to the logits (tokens, VOCAB): Qwen2.5-0.5B ties it to the embedding table, which is
    used if the model is in the Hugging Face cache, else a seeded random one of the embeddings' scale.
    """
    module = Projection(HIDDEN, VOCAB, False).eval()
    path = checkpoint()
    with torch.no_grad():
        if path:
            from safetensors import safe_open

            with safe_open(path, "pt") as weights:
                module.proj.weight.copy_(
                    weights.get_tensor("model.embed_tokens.weight").float()
                )
        else:
            generator = torch.Generator().manual_seed(seed)
            module.proj.weight.copy_(
                torch.randn(VOCAB, HIDDEN, generator=generator) * 0.02
            )
    return module


def final_norm(path):
    """The norm after the last decoder layer, before lm_head."""
    norm = torch.nn.RMSNorm(HIDDEN, eps=EPS).eval()
    if path:
        from safetensors import safe_open

        with safe_open(path, "pt") as weights:
            norm.load_state_dict(
                {"weight": weights.get_tensor("model.norm.weight").float()}
            )
    return norm


def embeddings(path, tokens, seed=0):
    """Embeddings of ``tokens`` random token ids, (tokens, HIDDEN)."""
    from safetensors import safe_open

    ids = torch.randint(
        0, VOCAB, (tokens,), generator=torch.Generator().manual_seed(seed)
    )
    with safe_open(path, "pt") as weights:
        table = weights.get_slice("model.embed_tokens.weight")
        return torch.stack([table[int(i) : int(i) + 1][0] for i in ids]).float()


@dataclass
class Model:
    """Decoder layers, the inputs of the first, and the activations each component of the first sees."""

    layers: Layers
    real: bool
    x: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    mask: torch.Tensor
    activations: dict

    @property
    def layer(self):
        return self.layers.layers[0]


def build(tokens, layers=2, seed=0):
    """Qwen2.5-0.5B's first ``layers`` decoder layers on ``tokens`` tokens."""
    torch.manual_seed(seed)
    model = Layers(layers).eval()
    path = checkpoint()
    if path:
        for index, layer in enumerate(model.layers):
            layer.load_state_dict(layer_weights(path, index))
        x = embeddings(path, tokens, seed)
    else:
        x = torch.randn(tokens, HIDDEN) * 0.02
    cos, sin = rope(tokens)
    mask = causal_mask(tokens)

    layer = model.layers[0]
    attention, mlp = layer.attention, layer.mlp
    with torch.no_grad():
        h = attention.input_layernorm(x)
        q, k, v = attention.q_proj(h), attention.k_proj(h), attention.v_proj(h)
        q_heads, k_heads = Rotary(HEADS)(q, cos, sin), Rotary(KV_HEADS)(k, cos, sin)
        v_heads = split_heads(v, KV_HEADS)
        attended = attend(q_heads, k_heads, v_heads, mask)
        x2 = x + attention.o_proj(attended)
        h2 = mlp.post_attention_layernorm(x2)
        gate, up = mlp.mlp.gate_proj(h2), mlp.mlp.up_proj(h2)
        activated = torch.nn.functional.silu(gate) * up
        # What lm_head sees after the first layer, as if it were the last.
        final = final_norm(path)(x2 + mlp.mlp.down_proj(activated))
    activations = {
        "x": x,
        "h": h,
        "q": q,
        "k": k,
        "v": v,
        "q_heads": q_heads,
        "k_heads": k_heads,
        "v_heads": v_heads,
        "attended": attended,
        "x2": x2,
        "h2": h2,
        "gate": gate,
        "up": up,
        "activated": activated,
        "final": final,
    }
    activations = {name: value.contiguous() for name, value in activations.items()}
    return Model(model, path is not None, x, cos, sin, mask, activations)


def build_decode(cached, seed=0):
    """Qwen2.5-0.5B's first decoder layer decoding the token after a prompt of ``cached`` tokens: the activations are
    the new token's, except that ``k_heads`` and ``v_heads`` hold all ``cached`` + 1 tokens' and ``k_cache`` and
    ``v_cache`` the prompt's, and the mask hides nothing."""
    model = build(cached + 1, layers=1, seed=seed)
    activations = {
        name: (value[:, -1:] if name.endswith("_heads") else value[-1:]).clone()
        for name, value in model.activations.items()
    }
    # Copies of their own, as a slice of the prompt's tensors would hand the compiled module the prompt's storage.
    for name in ("k_heads", "v_heads"):
        activations[name] = model.activations[name]
        activations[name[0] + "_cache"] = model.activations[name][:, :-1].clone()
    return Model(
        model.layers,
        model.real,
        activations["x"],
        model.cos[-1:].clone(),
        model.sin[-1:].clone(),
        torch.zeros(1, cached + 1),
        activations,
    )
