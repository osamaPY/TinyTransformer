"""GPT-style transformer forward pass, manual backward pass, and sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .tokenizer import CharTokenizer


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context_length: int = 32
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 64

    def __post_init__(self):
        for name in (
            "vocab_size",
            "context_length",
            "d_model",
            "n_heads",
            "n_layers",
            "d_ff",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")


def param_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return the expected array shape for every parameter name."""
    d = config.d_model
    shapes = {
        "tok_emb": (config.vocab_size, d),
        "pos_emb": (config.context_length, d),
        "ln_f_g": (d,),
        "ln_f_b": (d,),
        "head_w": (d, config.vocab_size),
    }
    for layer in range(config.n_layers):
        prefix = f"l{layer}."
        shapes.update(
            {
                prefix + "ln1_g": (d,),
                prefix + "ln1_b": (d,),
                prefix + "wq": (d, d),
                prefix + "wk": (d, d),
                prefix + "wv": (d, d),
                prefix + "wo": (d, d),
                prefix + "ln2_g": (d,),
                prefix + "ln2_b": (d,),
                prefix + "w1": (d, config.d_ff),
                prefix + "w2": (config.d_ff, d),
            }
        )
    return shapes


def init_params(config: ModelConfig, seed: int = 0) -> dict[str, np.ndarray]:
    """Return randomly initialized parameter arrays for the config."""
    rng = np.random.default_rng(seed)
    gain_names = ("ln_f_g", "ln1_g", "ln2_g")
    bias_names = ("ln_f_b", "ln1_b", "ln2_b")
    params = {}
    for name, shape in param_shapes(config).items():
        if name.endswith(gain_names):
            params[name] = np.ones(shape)
        elif name.endswith(bias_names):
            params[name] = np.zeros(shape)
        else:
            params[name] = rng.normal(0.0, 0.02, size=shape)
    return params


def _check_tokens(tokens, config: ModelConfig) -> np.ndarray:
    tokens = np.asarray(tokens)
    if tokens.ndim != 2:
        raise ValueError("tokens must be a 2-D array (batch, length)")
    if tokens.shape[0] == 0 or tokens.shape[1] == 0:
        raise ValueError("tokens must not be empty")
    if not np.issubdtype(tokens.dtype, np.integer):
        raise TypeError("tokens must be integers")
    if tokens.shape[1] > config.context_length:
        raise ValueError(
            f"sequence length {tokens.shape[1]} exceeds context_length "
            f"{config.context_length}"
        )
    if tokens.min() < 0 or tokens.max() >= config.vocab_size:
        raise ValueError("token id out of range")
    return tokens


def _softmax(x, axis=-1):
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def _layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered**2).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = centered * inv_std
    return x_hat * gamma + beta, x_hat, inv_std


def _layer_norm_backward(dout, x_hat, inv_std, gamma):
    axes = tuple(range(dout.ndim - 1))
    dgamma = (dout * x_hat).sum(axis=axes)
    dbeta = dout.sum(axis=axes)
    dx_hat = dout * gamma
    mean_dx_hat = dx_hat.mean(axis=-1, keepdims=True)
    mean_dx_hat_x_hat = (dx_hat * x_hat).mean(axis=-1, keepdims=True)
    dx = inv_std * (
        dx_hat - mean_dx_hat - x_hat * mean_dx_hat_x_hat
    )
    return dx, dgamma, dbeta


def _attention(h, params, prefix, config, mask):
    b, t, d = h.shape
    head_dim = d // config.n_heads
    q = (h @ params[prefix + "wq"]).reshape(b, t, config.n_heads, head_dim)
    q = q.transpose(0, 2, 1, 3)
    k = (h @ params[prefix + "wk"]).reshape(b, t, config.n_heads, head_dim)
    k = k.transpose(0, 2, 1, 3)
    v = (h @ params[prefix + "wv"]).reshape(b, t, config.n_heads, head_dim)
    v = v.transpose(0, 2, 1, 3)
    scale = 1.0 / np.sqrt(head_dim)
    scores = (q @ k.swapaxes(-1, -2)) * scale
    scores = np.where(mask, -1e9, scores)
    probs = _softmax(scores, axis=-1)
    context = probs @ v
    context_flat = context.transpose(0, 2, 1, 3).reshape(b, t, d)
    out = context_flat @ params[prefix + "wo"]
    cache = (h, q, k, v, probs, context_flat, scale, head_dim)
    return out, cache


def _attention_backward(dout, cache, params, prefix, config):
    h, q, k, v, probs, context_flat, scale, head_dim = cache
    b, t, d = h.shape
    dwo = context_flat.reshape(-1, d).T @ dout.reshape(-1, d)
    dcontext_flat = dout @ params[prefix + "wo"].T
    dcontext = dcontext_flat.reshape(
        b, t, config.n_heads, head_dim
    ).transpose(0, 2, 1, 3)
    dprobs = dcontext @ v.swapaxes(-1, -2)
    dv = probs.swapaxes(-1, -2) @ dcontext
    dscores = probs * (
        dprobs - (dprobs * probs).sum(axis=-1, keepdims=True)
    )
    dq = (dscores @ k) * scale
    dk = (dscores.swapaxes(-1, -2) @ q) * scale
    dq = dq.transpose(0, 2, 1, 3).reshape(b, t, d)
    dk = dk.transpose(0, 2, 1, 3).reshape(b, t, d)
    dv = dv.transpose(0, 2, 1, 3).reshape(b, t, d)
    h_flat = h.reshape(-1, d)
    dh = (
        dq @ params[prefix + "wq"].T
        + dk @ params[prefix + "wk"].T
        + dv @ params[prefix + "wv"].T
    )
    grads = {
        prefix + "wq": h_flat.T @ dq.reshape(-1, d),
        prefix + "wk": h_flat.T @ dk.reshape(-1, d),
        prefix + "wv": h_flat.T @ dv.reshape(-1, d),
        prefix + "wo": dwo,
    }
    return dh, grads


def _forward_with_cache(params, config, tokens):
    tokens = _check_tokens(tokens, config)
    b, t = tokens.shape
    x = params["tok_emb"][tokens] + params["pos_emb"][:t]
    mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    layers = []
    for layer in range(config.n_layers):
        prefix = f"l{layer}."
        h, x_hat1, inv_std1 = _layer_norm(
            x, params[prefix + "ln1_g"], params[prefix + "ln1_b"]
        )
        attn_out, attn_cache = _attention(h, params, prefix, config, mask)
        x = x + attn_out
        m, x_hat2, inv_std2 = _layer_norm(
            x, params[prefix + "ln2_g"], params[prefix + "ln2_b"]
        )
        hidden = np.maximum(m @ params[prefix + "w1"], 0.0)
        x = x + hidden @ params[prefix + "w2"]
        layers.append(
            {
                "x_hat1": x_hat1,
                "inv_std1": inv_std1,
                "attn_cache": attn_cache,
                "x_hat2": x_hat2,
                "inv_std2": inv_std2,
                "m": m,
                "hidden": hidden,
            }
        )
    normed, x_hat_f, inv_std_f = _layer_norm(
        x, params["ln_f_g"], params["ln_f_b"]
    )
    logits = normed @ params["head_w"]
    cache = {
        "tokens": tokens,
        "layers": layers,
        "normed": normed,
        "x_hat_f": x_hat_f,
        "inv_std_f": inv_std_f,
    }
    return logits, cache


def forward(params, config: ModelConfig, tokens) -> np.ndarray:
    """Return logits with shape (batch, length, vocab_size)."""
    logits, _ = _forward_with_cache(params, config, tokens)
    return logits


def _cross_entropy(logits, targets, vocab_size):
    targets = np.asarray(targets)
    if targets.shape != logits.shape[:2]:
        raise ValueError("targets must match the first two logits dimensions")
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("targets must be integers")
    if targets.size == 0:
        raise ValueError("targets must not be empty")
    if targets.min() < 0 or targets.max() >= vocab_size:
        raise ValueError("target id out of range")
    max_logits = logits.max(axis=-1, keepdims=True)
    shifted = logits - max_logits
    log_denom = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    log_probs = shifted - log_denom
    b, t = targets.shape
    rows = np.arange(b)[:, None]
    cols = np.arange(t)[None, :]
    loss = -log_probs[rows, cols, targets].mean()
    dlogits = np.exp(log_probs)
    dlogits[rows, cols, targets] -= 1.0
    dlogits /= b * t
    return float(loss), dlogits


def _backward(params, config, cache, dlogits):
    grads = {}
    d = config.d_model
    normed = cache["normed"]
    grads["head_w"] = (
        normed.reshape(-1, d).T @ dlogits.reshape(-1, config.vocab_size)
    )
    dx = dlogits @ params["head_w"].T
    dx, dgamma, dbeta = _layer_norm_backward(
        dx, cache["x_hat_f"], cache["inv_std_f"], params["ln_f_g"]
    )
    grads["ln_f_g"] = dgamma
    grads["ln_f_b"] = dbeta
    for layer in reversed(range(config.n_layers)):
        prefix = f"l{layer}."
        info = cache["layers"][layer]
        hidden = info["hidden"]
        grads[prefix + "w2"] = (
            hidden.reshape(-1, config.d_ff).T @ dx.reshape(-1, d)
        )
        dhidden = dx @ params[prefix + "w2"].T
        dpre = dhidden * (hidden > 0)
        grads[prefix + "w1"] = (
            info["m"].reshape(-1, d).T @ dpre.reshape(-1, config.d_ff)
        )
        dm = dpre @ params[prefix + "w1"].T
        dln2, dg2, db2 = _layer_norm_backward(
            dm, info["x_hat2"], info["inv_std2"], params[prefix + "ln2_g"]
        )
        grads[prefix + "ln2_g"] = dg2
        grads[prefix + "ln2_b"] = db2
        dx = dx + dln2
        dh, attn_grads = _attention_backward(
            dx, info["attn_cache"], params, prefix, config
        )
        grads.update(attn_grads)
        dln1, dg1, db1 = _layer_norm_backward(
            dh, info["x_hat1"], info["inv_std1"], params[prefix + "ln1_g"]
        )
        grads[prefix + "ln1_g"] = dg1
        grads[prefix + "ln1_b"] = db1
        dx = dx + dln1
    tokens = cache["tokens"]
    grads["tok_emb"] = np.zeros_like(params["tok_emb"])
    np.add.at(grads["tok_emb"], tokens, dx)
    grads["pos_emb"] = np.zeros_like(params["pos_emb"])
    grads["pos_emb"][: tokens.shape[1]] = dx.sum(axis=0)
    return grads


def loss_and_grad(params, config: ModelConfig, inputs, targets):
    """Return mean cross-entropy loss and gradients for next-token prediction."""
    logits, cache = _forward_with_cache(params, config, inputs)
    loss, dlogits = _cross_entropy(logits, targets, config.vocab_size)
    grads = _backward(params, config, cache, dlogits)
    return loss, grads


def generate(
    params,
    config: ModelConfig,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.0,
    seed: int = 0,
):
    """Sample a continuation after prompt and return prompt plus new characters."""
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("config.vocab_size must match tokenizer.vocab_size")
    if not prompt:
        raise ValueError("prompt must not be empty")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        raise TypeError("max_new_tokens must be an integer")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must not be negative")
    if isinstance(temperature, bool):
        raise TypeError("temperature must be a number")
    if not math.isfinite(temperature):
        raise ValueError("temperature must be finite")
    if temperature < 0:
        raise ValueError("temperature must not be negative")
    ids = tokenizer.encode(prompt)
    rng = np.random.default_rng(seed)
    for _ in range(max_new_tokens):
        context = np.array(
            [ids[-config.context_length :]], dtype=np.int64
        )
        logits = forward(params, config, context)[0, -1]
        if temperature == 0.0:
            next_id = int(np.argmax(logits))
        else:
            # Shift first so a tiny positive temperature does not turn
            # negative differences into -inf without a finite maximum.
            shifted = logits - logits.max()
            with np.errstate(over="ignore"):
                probs = _softmax(shifted / temperature)
            next_id = int(rng.choice(len(probs), p=probs))
        ids.append(next_id)
    return tokenizer.decode(ids)
